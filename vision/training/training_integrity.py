"""Pure reliability guards integrated after the original GPU cohort finished.

The cohort source is preserved separately. These functions do not change
the network, gradients, data order, learning rate, losses or model selection.
"""
from pathlib import Path
from stage1.common import read,sha


def validate_identity(recorded,requested,completed=False):
    a={k:v for k,v in recorded.items() if k!="code_sha256"}
    b={k:v for k,v in requested.items() if k!="code_sha256"}
    different=sorted(k for k in set(a)|set(b) if a.get(k)!=b.get(k))
    if different:raise RuntimeError("RUN_IDENTITY_MISMATCH "+",".join(different))
    changed=recorded.get("code_sha256")!=requested.get("code_sha256")
    if changed and not completed:raise RuntimeError("RESUME_IDENTITY_SOURCE_CHANGED")
    if not recorded.get("code_sha256"):raise RuntimeError("RECORDED_SOURCE_IDENTITY_MISSING")
    return dict(recorded_source_changed=changed,recorded_source_sha256=recorded["code_sha256"])


def completed_run(folder,requested):
    folder=Path(folder)
    if not (folder/"result.json").is_file():return None
    result=read(folder/"result.json")
    if result.get("status")!="completed":return None
    if not (folder/"run.json").is_file():raise RuntimeError("COMPLETED_RUN_IDENTITY_MISSING")
    provenance=validate_identity(read(folder/"run.json"),requested,completed=True)
    if requested["mode"]=="evaluate":
        if sha(requested["checkpoint"])!=result.get("checkpoint_sha256"):
            raise RuntimeError("COMPLETED_EVALUATION_CHECKPOINT_CHANGED")
    else:
        if result.get("updates")!=requested["updates"]:raise RuntimeError("COMPLETED_UPDATE_IDENTITY_MISMATCH")
        best=folder/"best.pth"
        if Path(result.get("best_checkpoint","")).resolve()!=best.resolve() or not best.is_file():
            raise RuntimeError("COMPLETED_BEST_CHECKPOINT_PATH")
        if sha(best)!=result.get("best_sha256"):raise RuntimeError("COMPLETED_BEST_CHECKPOINT_CHANGED")
        if not (folder/"last.pth").is_file():raise RuntimeError("COMPLETED_RECOVERY_CHECKPOINT_MISSING")
        if result.get("dataset_sha256")!=requested["dataset_sha256"]:raise RuntimeError("COMPLETED_DATA_IDENTITY_MISMATCH")
    return dict(result=result,**provenance)


def progress_without_regression(state,phase,next_item,**extra):
    order={"T"+str(i):i for i in range(1,8)}
    if phase not in order:raise ValueError("UNKNOWN_PRIMARY_PHASE")
    value=dict(state)
    if value.get("status") in ("completed","report_ready"):return value
    value.update(extra,status="running")
    if order[phase]>=order.get(value.get("phase"),0):value.update(phase=phase,next=next_item)
    return value


def owner_conflict(error):
    return isinstance(error,RuntimeError) and str(error).startswith("EXPERIMENT_ALREADY_RUNNING ")
