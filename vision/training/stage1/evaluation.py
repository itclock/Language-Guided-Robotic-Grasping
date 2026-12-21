from __future__ import annotations
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from .data import collate

def metrics(prediction, target, box, gt_box):
    intersect = int(np.logical_and(prediction,target).sum())
    p, t = int(prediction.sum()), int(target.sum())
    a, b = np.asarray(box), np.asarray(gt_box)
    overlap = np.maximum(0, np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]))
    intersection = float(np.prod(overlap))
    union = float(np.prod(np.maximum(0,a[2:]-a[:2])) + np.prod(np.maximum(0,b[2:]-b[:2]))-intersection)
    biou = intersection/union if union else 0.0
    return dict(iou=intersect/max(1,p+t-intersect), dice=2*intersect/max(1,p+t), precision=intersect/max(1,p), recall=intersect/max(1,t), empty=float(p==0), box_iou=biou, box_accuracy_50=float(biou>=.5))

def aggregate(rows):
    # Language/view rows are averaged within a physical layout and target first.
    grouped = defaultdict(list)
    keys = ("iou","dice","precision","recall","empty","box_iou","box_accuracy_50","target_accuracy","wrong_target","background_only")
    for row in rows: grouped[(row["layout_id"], row["target_id"])].append(row)
    per_target = defaultdict(list)
    for (_,target), group in grouped.items():
        per_target[target].append({k:float(np.mean([v[k] for v in group])) for k in keys})
    by_target = {target:{k:float(np.mean([v[k] for v in group])) for k in keys} for target,group in per_target.items()}
    return dict(rows=len(rows), layouts=len({r["layout_id"] for r in rows}), states=len({r["scene_state_id"] for r in rows}), per_target=by_target, macro={k:float(np.mean([v[k] for v in by_target.values()])) for k in keys}, aggregation="mean expressions/views within (layout,target), then layouts per target, then five-target macro")

@torch.inference_mode()
def evaluate(model, data, device, cfg, gallery=None):
    model.eval()
    rows = []
    mask_paths = defaultdict(dict)
    for row in data.rows:
        mask_paths[row["scene_state_id"]][row["target_id"]] = row["mask"]
    all_masks = {}
    for index in range(len(data)):
        value = data[index]; sample, target, row = value
        samples,_ = collate([value], device)
        with torch.autocast(device.type, enabled=cfg["amp"] and device.type=="cuda"):
            output = model(samples)
        mask = target["masks"][0].cpu().numpy()!=0
        h,w = mask.shape
        logits = output["pred_masks"][0].reshape(-1,*output["pred_masks"].shape[-2:])[0]
        prediction = (F.interpolate(logits[None,None].float(),size=(h,w),mode="bilinear",align_corners=False)[0,0].sigmoid()>cfg["mask_threshold"]).cpu().numpy()
        cx,cy,bw,bh = output["pred_boxes"][0].reshape(-1,4)[0].float().cpu().numpy()
        box = np.asarray([cx-bw/2,cy-bh/2,cx+bw/2,cy+bh/2])*[w,h,w,h]
        box[0::2]=np.clip(box[0::2],0,w-1);box[1::2]=np.clip(box[1::2],0,h-1)
        record = {k:row[k] for k in ("sample_id","layout_id","scene_state_id","target_id","language")}
        record.update(metrics(prediction, mask, box, row["bbox_xyxy"]))
        state = row["scene_state_id"]
        if state not in all_masks:
            all_masks[state] = {k:np.array(Image.open(data.dataset.export.root/p))!=0 for k,p in mask_paths[state].items()}
        overlaps = {}
        for target_id, other_mask in all_masks[state].items():
            inter = int(np.logical_and(prediction, other_mask).sum())
            union = int(np.logical_or(prediction, other_mask).sum())
            overlaps[target_id] = inter/max(1,union)
        matched = max(overlaps,key=overlaps.get) if prediction.any() and max(overlaps.values())>0 else None
        record.update(matched_target=matched, target_accuracy=float(matched==row["target_id"]),
                      wrong_target=float(matched is not None and matched!=row["target_id"]),
                      background_only=float(prediction.any() and matched is None))
        record["predicted_bbox_xyxy"] = box.tolist()
        rows.append(record)
        if gallery and row["template_id"]=="attribute_object":
            folder = Path(gallery);folder.mkdir(parents=True,exist_ok=True)
            rgb = np.array(Image.open(data.dataset.export.root/row["rgb"])).astype(float)
            rgb[prediction] = .6*rgb[prediction]+.4*np.array([0,220,255])
            image=Image.fromarray(np.clip(rgb,0,255).astype(np.uint8));draw=ImageDraw.Draw(image)
            draw.rectangle(row["bbox_xyxy"],outline=(40,255,40),width=2)
            draw.rectangle(box.tolist(),outline=(255,140,30),width=2)
            draw.text((5,5),row["language"]+" IoU %.3f"%record["iou"],fill="white")
            image.save(folder/(row["sample_id"]+".png"))
    result = aggregate(rows)
    result["target_matching"] = "Offline only: highest mask IoU among five GT masks, if any intersection. Empty/background-only is incorrect; no GT is a model input."
    result["predictions"] = rows
    return result
