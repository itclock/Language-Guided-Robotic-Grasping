"""不改变 ROS 接口的稳定 Prepare 失败分类。"""

from __future__ import annotations


def classify_prepare_failure(exc: BaseException) -> str:
    """只用已有异常和文本分类，不触发额外感知、规划或统计计算。"""
    name = type(exc).__name__
    message = str(exc)
    lowered = message.lower()
    if "scene lease" in lowered and "expired" in lowered:
        return "SCENE_LEASE_EXPIRED"
    if name == "OperationCanceled":
        return "OPERATION_CANCELED"
    if name in ("CandidatePlanInfeasible", "VlgCandidateRejected"):
        return "CANDIDATE_INFEASIBLE"
    if name == "PlanningContractError":
        return "PLANNING_CONTRACT_FAILED"
    if isinstance(exc, TimeoutError) or "timed out" in lowered or "timeout" in lowered:
        return "TIMEOUT"
    if message.startswith("NO_CANDIDATES|") or "no grasp candidate" in lowered:
        return "NO_CANDIDATES"
    if message.startswith("INVALID_ARGUMENT|"):
        return "PERCEPTION_INVALID_ARGUMENT"
    if message.startswith("INTERNAL_ERROR|"):
        return "PERCEPTION_INTERNAL_ERROR"
    return "PREPARE_FAILED"


def format_prepare_failure(stage: str, exc: BaseException) -> str:
    safe_stage = str(stage or "UNKNOWN").strip() or "UNKNOWN"
    return f"code={classify_prepare_failure(exc)} stage={safe_stage}: {exc}"
