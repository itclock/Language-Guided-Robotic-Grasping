"""Single-run original RefTR training/evaluation, with explicit frozen weights."""
from __future__ import annotations
import argparse
import contextlib
import ctypes
import json
import os
from pathlib import Path
import random
import time
import traceback
import numpy as np
import torch
from .common import ROOT, configure, emit, read, sha, write
from .data import Data, Sampler, check_groups, collate
from .evaluation import evaluate
from . import native
from training_integrity import completed_run, validate_identity, owner_conflict


@contextlib.contextmanager
def awake():
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        yield
    finally:
        if os.name == "nt":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


@contextlib.contextmanager
def lock(folder):
    """OS releases the exclusive lock on crash; PID is diagnostic, not ownership."""
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    stream = (folder / "owner.lock").open("a+b")
    if stream.tell() == 0:
        stream.write(b"0"); stream.flush()
    stream.seek(0)
    if os.name == "nt":
        import msvcrt
        try:
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            stream.close(); raise RuntimeError("EXPERIMENT_ALREADY_RUNNING " + str(folder))
    else:
        import fcntl
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            stream.close(); raise RuntimeError("EXPERIMENT_ALREADY_RUNNING " + str(folder))
    try:
        write(folder / "owner.json", dict(pid=os.getpid(), started_unix=time.time()))
        yield
    finally:
        if os.name == "nt":
            stream.seek(0); msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        stream.close()


def save_checkpoint(path, model, **state):
    path = Path(path)
    temporary = path.with_name(path.name + ".pending")
    torch.save(dict(model=model.state_dict(), **state), temporary)
    temporary.replace(path)


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all())


def restore_rng(state):
    random.setstate(state["python"]); np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"]); torch.cuda.set_rng_state_all(state["cuda"])


def gradient_report(model):
    report = {}
    for name, p in model.named_parameters():
        role = "bert" if name.startswith("lang_backbone.") else "vision" if name.startswith("img_backbone.") else "task"
        item = report.setdefault(role, dict(trainable=0, with_gradient=0, nonzero=0, no_gradient=[], nonfinite=[]))
        if not p.requires_grad:
            if p.grad is not None: raise RuntimeError("FROZEN_PARAMETER_HAS_GRAD " + name)
            continue
        item["trainable"] += p.numel()
        if p.grad is None:
            item["no_gradient"].append(name); continue
        item["with_gradient"] += p.numel()
        if not torch.isfinite(p.grad).all(): item["nonfinite"].append(name)
        elif torch.count_nonzero(p.grad): item["nonzero"] += p.numel()
    return report


def probes(model):
    return {n:p.detach().flatten()[:64].float().cpu().clone() for n,p in model.named_parameters() if p.requires_grad}


def changed_probes(model, before):
    changed = []
    for n,p in model.named_parameters():
        if n in before and not torch.equal(before[n], p.detach().flatten()[:64].float().cpu()): changed.append(n)
    return changed


def run_identity(args, cfg):
    identity = dict(mode=args.mode, arm=args.arm, vision=args.vision, seed=args.seed, updates=args.updates,
                    config=cfg, dataset_sha256=sha(Path(cfg["dataset"])/"MANIFEST.sha256"),
                    checkpoint=args.checkpoint or cfg["checkpoint"], split=args.split, paraphrases=args.paraphrases)
    identity["code_sha256"] = {p.name:sha(p) for p in sorted((ROOT/"stage1").glob("*.py"))}
    identity["code_sha256"]["training_integrity.py"] = sha(ROOT/"training_integrity.py")
    return identity


def execute(args):
    cfg = read(args.config)
    folder = Path(cfg["output"]) / args.name
    with lock(folder), awake(), (folder/"events.jsonl").open("a", encoding="utf-8", buffering=1) as log:
        def event(event_name, **items):
            record = dict(event=event_name, unix=time.time(), **items)
            log.write(json.dumps(record, ensure_ascii=False, allow_nan=False)+"\n")
            emit(event_name, **items)
        identity = run_identity(args, cfg)
        existing = completed_run(folder, identity)
        if existing is not None:
            event("already_completed", name=args.name,
                  recorded_source_changed=existing["recorded_source_changed"],
                  recorded_source_sha256=existing["recorded_source_sha256"])
            return existing["result"]
        if (folder/"run.json").exists() and not args.resume:
            raise RuntimeError("RUN_ALREADY_PREPARED_USE_RESUME")
        if args.resume and (folder/"run.json").is_file():
            validate_identity(read(folder/"run.json"), identity)
        configure(args.seed, cfg["threads"])
        deterministic = cfg.get("deterministic_algorithms", False)
        if not isinstance(deterministic, bool): raise ValueError("DETERMINISM_MUST_BE_BOOLEAN")
        torch.use_deterministic_algorithms(deterministic)
        write(folder/"run.json", identity)
        write(folder/"status.json", dict(status="initializing", pid=os.getpid(), updated_unix=time.time()))
        event("data_groups", **check_groups(cfg))
        tiny_states = 2 if args.mode == "tiny" else 0
        train = Data(cfg, "train", tiny_states=tiny_states) if args.mode != "evaluate" else None
        val = Data(cfg, "train" if tiny_states else args.split, tiny_states=tiny_states, paraphrases=args.paraphrases)
        event("data_ready", train=train.summary if train else None, validation=val.summary)
        model, criterion, device = native.build(cfg, args.checkpoint)
        if device.type != "cuda": raise RuntimeError("CUDA_REQUIRED_FOR_SCHEDULED_EXPERIMENT")
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        if args.mode == "evaluate":
            report = evaluate(model, val, device, cfg, gallery=folder/"preview")
            torch.cuda.synchronize()
            report.update(status="completed", seconds=time.monotonic()-started,
                          gpu_peak_allocated=torch.cuda.max_memory_allocated(),
                          checkpoint_sha256=sha(identity["checkpoint"]), data=val.summary)
            write(folder/"result.json", report)
            write(folder/"status.json", dict(status="completed", pid=os.getpid(), updated_unix=time.time()))
            event("evaluation_complete", macro=report["macro"], seconds=report["seconds"])
            return
        groups = native.apply_strategy(model, args.arm, args.vision)
        opt, manifest = native.optimizer(model, groups, cfg)
        write(folder/"parameters.json", dict(groups=manifest, total=sum(p.numel() for p in model.parameters()),
                                            bert_dropout="eval in every arm; not no_grad", vision=args.vision,
                                            criterion_weights=criterion.weight_dict))
        frozen_before = native.frozen_digest(model)
        before = probes(model)
        sampler = Sampler(len(train), args.seed)
        scaler = torch.amp.GradScaler("cuda", enabled=cfg["amp"], init_scale=256)
        update, best, history, skipped, active_seconds = 0, -1.0, [], 0, 0.0
        persisted_update = None
        if args.resume and (folder/"last.pth").is_file():
            saved = torch.load(folder/"last.pth", map_location="cpu", weights_only=False)
            model.load_state_dict(saved["model"], strict=True)
            opt.load_state_dict(saved["optimizer"]); scaler.load_state_dict(saved["scaler"])
            sampler.restore(saved["sampler"]); restore_rng(saved["rng"])
            update, best, history, skipped = saved["update"], saved["best"], saved["history"], saved["skipped"]
            active_seconds = saved["active_seconds"]
            frozen_before = saved["frozen_before"]
            persisted_update = update
            del saved
            event("resumed", update=update, best=best)
        else:
            initial = evaluate(model, val, device, cfg)
            write(folder/"initial.json", initial)
            event("initial_validation", macro=initial["macro"])
        native.train_mode(model)
        opt.zero_grad(set_to_none=True)
        losses, step_seconds = [], []
        first_gradient = (folder/"gradients.json").exists()
        def validate_and_persist():
            nonlocal best, persisted_update
            report = read(folder/"initial.json") if update == 0 and (folder/"initial.json").is_file() else evaluate(model, val, device, cfg)
            score = report["macro"]["iou"]
            item = dict(update=update, macro=report["macro"], per_target=report["per_target"])
            history.append(item); write(folder/"validation.json", history)
            write(folder/"latest_validation.json", report)
            if score > best:
                best = score
                save_checkpoint(folder/"best.pth", model, metadata=identity, update=update, validation=item)
                write(folder/"best.json", item)
            native.train_mode(model)
            save_checkpoint(folder/"last.pth", model, metadata=identity, optimizer=opt.state_dict(), scaler=scaler.state_dict(),
                            sampler=sampler.state(), rng=rng_state(), update=update, best=best, history=history,
                            skipped=skipped, active_seconds=active_seconds+time.monotonic()-started, frozen_before=frozen_before)
            persisted_update = update
            event("validation", **item)
        while update < args.updates:
            if active_seconds + time.monotonic()-started > cfg["max_seconds_per_run"]:
                event("time_limit", update=update); break
            tick = time.monotonic(); terms_sum = {}; total_sum = 0.0
            for _ in range(cfg["accumulation"]):
                values = [train[sampler.next()] for _ in range(cfg["batch_size"])]
                samples, targets = collate(values, device)
                with torch.autocast("cuda", enabled=cfg["amp"]):
                    outputs = model(samples)
                total, terms = native.loss(criterion, outputs, targets)
                total_sum += float(total.detach()) / cfg["accumulation"]
                for key, value in terms.items():
                    terms_sum[key] = terms_sum.get(key,0.0)+float(value.detach())/cfg["accumulation"]
                scaler.scale(total/cfg["accumulation"]).backward()
                del outputs, total, terms, samples, targets
            scaler.unscale_(opt)
            norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], cfg["clip_norm"])
            if not first_gradient and torch.isfinite(norm):
                gradient = gradient_report(model)
                if any(v["nonfinite"] for v in gradient.values()): raise RuntimeError("NONFINITE_GRADIENT")
                if not gradient["task"]["nonzero"]: raise RuntimeError("NO_TASK_GRADIENT")
                if args.arm != "frozen" and not gradient["bert"]["nonzero"]: raise RuntimeError("NO_BERT_GRADIENT")
                write(folder/"gradients.json", gradient); first_gradient = True
            old_scale = scaler.get_scale()
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            if scaler.get_scale() < old_scale:
                skipped += 1
                if skipped > 20: raise RuntimeError("TOO_MANY_AMP_SKIPS")
                event("amp_skip", skipped=skipped, scale=scaler.get_scale()); continue
            update += 1
            step_seconds.append(time.monotonic()-tick); losses.append(total_sum)
            if update == 1 or update % 10 == 0:
                event("train", update=update, loss=total_sum, terms=terms_sum, grad_norm=float(norm),
                      seconds_per_update=float(np.mean(step_seconds[-10:])), scale=scaler.get_scale(),
                      allocated=torch.cuda.memory_allocated(), peak=torch.cuda.max_memory_allocated())
                write(folder/"status.json", dict(status="training", update=update, target=args.updates, pid=os.getpid(), updated_unix=time.time()))
            if update % cfg["val_interval"] == 0 or update == args.updates:
                validate_and_persist()
        if persisted_update != update:
            # A soft time limit may fall between validation nodes, including
            # before update1. Persist the current safe boundary, not stale last.
            validate_and_persist()
        frozen_after = native.frozen_digest(model)
        if frozen_before != frozen_after: raise RuntimeError("FROZEN_WEIGHTS_CHANGED")
        changed = changed_probes(model, before)
        role_changes = {role:sum(n.startswith("lang_backbone.") if role=="bert" else n.startswith("img_backbone.") if role=="vision" else not n.startswith(("lang_backbone.","img_backbone.")) for n in changed) for role in ("bert","vision","task")}
        if update > 0 and (not role_changes["task"] or (args.arm!="frozen" and not role_changes["bert"])): raise RuntimeError("NO_EFFECTIVE_WEIGHT_UPDATE")
        if not (folder/"last.pth").is_file(): raise RuntimeError("NO_RECOVERY_CHECKPOINT")
        result = dict(status="completed" if update==args.updates else "time_limited", mode=args.mode, arm=args.arm, seed=args.seed,
                      updates=update, persisted_update=persisted_update, best_validation=read(folder/"best.json"), validation_history=history,
                      frozen_before=frozen_before, frozen_after=frozen_after, changed_parameter_probes=role_changes,
                      trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                      trainable_by_role={g["role"]:g["elements"] for g in manifest},
                      seconds=active_seconds+time.monotonic()-started,
                      seconds_per_update=float(np.mean(step_seconds)) if step_seconds else None,
                      warmed_seconds_per_update=float(np.mean(step_seconds[5:])) if len(step_seconds)>5 else None,
                      peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved(),
                      skipped_updates=skipped, loss_first10=float(np.mean(losses[:10])) if losses else None,
                      loss_last10=float(np.mean(losses[-10:])) if losses else None,
                      best_checkpoint=str(folder/"best.pth"), best_sha256=sha(folder/"best.pth"),
                      last_checkpoint=str(folder/"last.pth"), dataset_sha256=identity["dataset_sha256"])
        write(folder/"result.json",result)
        write(folder/"status.json",dict(status=result["status"], update=update, pid=os.getpid(), updated_unix=time.time()))
        event("run_complete", **{k:v for k,v in result.items() if k not in ("validation_history","best_validation")})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",default=str(ROOT/"config/stage1.json"))
    p.add_argument("--mode",choices=("tiny","profile","train","evaluate"),required=True)
    p.add_argument("--arm",choices=("frozen","top4","full"),default="frozen")
    p.add_argument("--vision",choices=("frozen","layer4"),default="frozen")
    p.add_argument("--name",required=True);p.add_argument("--seed",type=int,default=42)
    p.add_argument("--updates",type=int,default=30);p.add_argument("--resume",action="store_true")
    p.add_argument("--checkpoint");p.add_argument("--split",choices=("train","val","test"),default="val")
    p.add_argument("--paraphrases",action="store_true")
    args=p.parse_args()
    if not args.name or any(c in args.name for c in "/\\:") or args.name in (".",".."):
        raise ValueError("INVALID_RUN_NAME")
    try:
        execute(args)
    except BaseException as e:
        if owner_conflict(e):
            emit("owner_conflict", message=str(e)); raise
        cfg=read(args.config);folder=Path(cfg["output"])/args.name
        write(folder/"error.json",dict(error=type(e).__name__,message=str(e),traceback=traceback.format_exc(),unix=time.time()))
        emit("error",error=type(e).__name__,message=str(e));raise


if __name__ == "__main__": main()
