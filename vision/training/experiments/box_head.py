"""Validation-only original BBox MLP calibration; all Mask parameters frozen."""
from __future__ import annotations
from collections import defaultdict
import copy
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F
from stage1.common import ROOT,configure,read,sha,write
from stage1.data import Data,Sampler,collate
from stage1 import native
from stage1.train import lock,awake,save_checkpoint
from stage1.evaluation import evaluate,metrics

LEARNING_RATES=(1e-5,1e-4)
UPDATES=1000
BATCH=32
SEED=4242


def non_bbox_digest(model):
    digest=hashlib.sha256()
    for name,value in model.state_dict().items():
        if name.startswith("bbox_embed."):continue
        digest.update(name.encode());digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def binary_mask_hash(output,size):
    logits=output["pred_masks"][0].reshape(-1,*output["pred_masks"].shape[-2:])[0]
    mask=(F.interpolate(logits[None,None].float(),size=size,mode="bilinear",align_corners=False)[0,0].sigmoid()>.5).cpu().numpy()
    return hashlib.sha256(mask.tobytes()).hexdigest()


@torch.inference_mode()
def cache(model,data,device,cfg):
    features=[];targets=[];rows=[];hashes=[];reference_boxes=[];sizes=[]
    captured=[]
    def capture_input(module,args):captured.append(args[0].detach().float().cpu().numpy().copy())
    hook=model.bbox_embed.register_forward_pre_hook(capture_input)
    try:
        for i in range(len(data)):
            value=data[i];samples,_=collate([value],device)
            captured.clear()
            with torch.autocast("cuda",enabled=cfg["amp"]):output=model(samples)
            if len(captured)!=1 or captured[0].shape!=(1,1,1,256):raise RuntimeError("BBOX_QUERY_FEATURE_CONTRACT")
            features.append(captured[0].reshape(256));targets.append(value[1]["boxes"].numpy().reshape(4).copy())
            rows.append(value[2]);size=tuple(value[1]["masks"].shape[-2:]);sizes.append(size)
            hashes.append(binary_mask_hash(output,size))
            reference_boxes.append(output["pred_boxes"][0].reshape(-1,4)[0].float().cpu().numpy().copy())
    finally:hook.remove()
    return dict(features=np.stack(features),targets=np.stack(targets),rows=rows,mask_hashes=hashes,
                sizes=sizes,reference_boxes=np.stack(reference_boxes))


def box_summary(predictions,data):
    rows=[]
    dummy=np.zeros((1,1),bool)
    for i,(box,row) in enumerate(zip(predictions,data["rows"])):
        h,w=data["sizes"][i];cx,cy,bw,bh=box
        xyxy=np.array([cx-bw/2,cy-bh/2,cx+bw/2,cy+bh/2])*[w,h,w,h]
        xyxy[0::2]=np.clip(xyxy[0::2],0,w-1);xyxy[1::2]=np.clip(xyxy[1::2],0,h-1)
        score=metrics(dummy,dummy,xyxy,row["bbox_xyxy"])
        rows.append(dict(layout_id=row["layout_id"],target_id=row["target_id"],sample_id=row["sample_id"],
                         box_iou=score["box_iou"],box_accuracy_50=score["box_accuracy_50"]))
    grouped=defaultdict(list)
    for row in rows:grouped[(row["layout_id"],row["target_id"])].append(row)
    targets=defaultdict(list)
    for (_,target),items in grouped.items():targets[target].append({k:float(np.mean([r[k] for r in items])) for k in ("box_iou","box_accuracy_50")})
    per_target={t:{k:float(np.mean([r[k] for r in items])) for k in ("box_iou","box_accuracy_50")} for t,items in targets.items()}
    return dict(macro={k:float(np.mean([v[k] for v in per_target.values()])) for k in ("box_iou","box_accuracy_50")},per_target=per_target,rows=rows)


@torch.inference_mode()
def predict_head(head,features,amp):
    predictions=[]
    # Batch1 matches the original full-model path during selection/readback.
    for i in range(len(features)):
        with torch.autocast("cuda",enabled=amp):pred=head(features[i:i+1,None,None,:]).sigmoid()
        predictions.append(pred.reshape(4).float().cpu().numpy())
    return np.stack(predictions)


def train_head(initial,criterion,training,validation,device,cfg,lr):
    configure(SEED,cfg["threads"])
    head=copy.deepcopy(initial).to(device).requires_grad_(True);head.eval()
    opt=torch.optim.AdamW(head.parameters(),lr=lr,weight_decay=1e-4)
    scaler=torch.amp.GradScaler("cuda",enabled=cfg["amp"],init_scale=256)
    # Build ordinary tensors outside inference_mode; the cached vectors are
    # detached original model features, not targets or object coordinates.
    x=torch.from_numpy(training["features"]).to(device);y=torch.from_numpy(training["targets"]).to(device)
    vx=torch.from_numpy(validation["features"]).to(device)
    sampler=Sampler(len(x),SEED)
    initial_predictions=predict_head(head,vx,cfg["amp"])
    cache_error=float(np.max(np.abs(initial_predictions-validation["reference_boxes"])))
    if cache_error>1e-5:raise RuntimeError("BBOX_CACHE_REPRODUCTION_ERROR "+str(cache_error))
    score=box_summary(initial_predictions,validation)
    best=dict(update=0,score=score);best_weights={k:v.detach().cpu().clone() for k,v in head.state_dict().items()}
    history=[dict(update=0,macro=score["macro"])];started=time.monotonic()
    for update in range(1,UPDATES+1):
        indices=[sampler.next() for _ in range(BATCH)]
        inputs=x[indices,None,None,:]
        targets=[{"boxes":y[i:i+1]} for i in indices]
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",enabled=cfg["amp"]):boxes=head(inputs).sigmoid()
        with torch.autocast("cuda",enabled=False):
            losses=criterion.loss_boxes({"pred_boxes":boxes.float(),"phrase_mask":torch.ones((BATCH,1),device=device,dtype=torch.bool)},targets,BATCH)
            loss=losses["loss_bbox"]+losses["loss_giou"]
        if not torch.isfinite(loss):raise RuntimeError("BBOX_CALIBRATION_NONFINITE_LOSS")
        scaler.scale(loss).backward();scaler.unscale_(opt)
        norm=torch.nn.utils.clip_grad_norm_(head.parameters(),.1)
        if not torch.isfinite(norm):raise RuntimeError("BBOX_CALIBRATION_NONFINITE_GRADIENT")
        old_scale=scaler.get_scale();scaler.step(opt);scaler.update()
        if scaler.get_scale()<old_scale:raise RuntimeError("BBOX_CALIBRATION_AMP_SKIP")
        if update%50==0:
            current=box_summary(predict_head(head,vx,cfg["amp"]),validation)
            history.append(dict(update=update,macro=current["macro"],loss=float(loss.detach())))
            if current["macro"]["box_iou"]>best["score"]["macro"]["box_iou"]:
                best=dict(update=update,score=current)
                best_weights={k:v.detach().cpu().clone() for k,v in head.state_dict().items()}
    return dict(lr=lr,best=best,history=history,seconds=time.monotonic()-started,cache_max_abs_error=cache_error),best_weights


def main():
    cfg=read(ROOT/"config/stage1.json");primary=Path(cfg["output"])
    sup=read(ROOT/"config/supplementary.json");output=Path(sup["output"])/"bbox_calibration"
    if (output/"result.json").is_file():print("BBOX_CALIBRATION_ALREADY_RECORDED");return
    # Do not steal or bypass an active main/supplementary GPU owner.
    with lock(primary/"queue"),awake():
        output.mkdir(parents=True,exist_ok=True)
        write(output/"status.json",dict(status="running",pid=__import__("os").getpid(),updated_unix=time.time()))
        write(primary/"queue/child.json",dict(scope="bbox_calibration",name="bbox_calibration",pid=__import__("os").getpid(),started_unix=time.time()))
        selection=read(primary/"selection.json");base=selection["selected_checkpoint"]
        configure(SEED,cfg["threads"])
        train=Data(cfg,"train");val=Data(cfg,"val")
        model,criterion,device=native.build(cfg,base)
        model.requires_grad_(False);model.eval()
        before=non_bbox_digest(model)
        protocol=dict(base=base,base_sha256=sha(base),learning_rates=LEARNING_RATES,updates=UPDATES,batch=BATCH,seed=SEED,
                      trainable="original bbox_embed MLP only",feature_source="frozen original RGB+text model; no GT inputs",loss="original L1+GIoU, equal weights; Mask terms constant",selection="validation macro BBox IoU; no primary test access")
        write(output/"protocol.json",protocol)
        training=cache(model,train,device,cfg);validation=cache(model,val,device,cfg)
        results=[];weights=[]
        for lr in LEARNING_RATES:
            result,state=train_head(model.bbox_embed,criterion,training,validation,device,cfg,lr)
            results.append(result);weights.append(state)
            write(output/("lr_"+str(lr)+".json"),result)
        chosen=max(range(len(results)),key=lambda i:results[i]["best"]["score"]["macro"]["box_iou"])
        model.bbox_embed.load_state_dict(weights[chosen],strict=True);model.eval()
        after=non_bbox_digest(model)
        if before!=after:raise RuntimeError("NON_BBOX_WEIGHTS_CHANGED")
        final_cache=cache(model,val,device,cfg)
        mask_equal=final_cache["mask_hashes"]==validation["mask_hashes"]
        if not mask_equal:raise RuntimeError("MASK_CHANGED_DURING_BBOX_ONLY_CALIBRATION")
        final=evaluate(model,val,device,cfg,gallery=output/"preview")
        write(output/"validation.json",final)
        candidate=base
        if results[chosen]["best"]["update"]>0:
            candidate=str(output/"candidate.pth")
            save_checkpoint(candidate,model,metadata=protocol,calibration=results[chosen]["best"])
        report=dict(status="completed",protocol=protocol,arms=results,selected_lr=LEARNING_RATES[chosen],
                    non_bbox_before=before,non_bbox_after=after,mask_exact_on_all_val_rows=mask_equal,
                    final_validation={k:final[k] for k in ("macro","per_target","rows","layouts")},
                    candidate_checkpoint=candidate,candidate_sha256=sha(candidate),
                    scope="Validation-only engineering candidate. Not re-tested on primary test, not deployed, not a grasp success claim.")
        write(output/"result.json",report)
        write(output/"status.json",dict(status="completed",pid=__import__("os").getpid(),updated_unix=time.time()))
        print(json.dumps(dict(status="BBOX_CALIBRATION_COMPLETE",candidate=candidate,validation=final["macro"])),flush=True)


if __name__=="__main__":main()
