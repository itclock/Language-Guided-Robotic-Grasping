"""在线候选选择与匿名对象一致性策略。

这个模块故意不依赖 ROS、Unity 或场景数据。CROG 候选在进入 Unity 投影前由
``select_primary_model_candidate`` 冻结 rank-1；VLG 则只按模型声明的 rank 顺序检查
通用几何与 MoveIt 可行性。两条路径都禁止让对象状态或实验 Ground Truth 重排候选。
"""

import math
from typing import Mapping, Sequence, Union


SUPPORTED_BACKENDS = ('crog', 'vlg')
VLG_EXECUTION_BLOCK_REASON = (
    'VLG is plan-only; missing execution-grade full-scene collision synchronization '
    'and execution-scene trajectory coverage and runtime multi-pose tool0 calibration'
)


REQUIRED_CANDIDATE_FIELDS = (
    'center_u', 'center_v', 'width_px', 'angle_rad', 'quality',
)


def resolve_perception_backend(requested: str, default_backend: str = 'crog') -> str:
    '''解析 Action 后端；旧客户端的空字符串按配置默认值处理。'''
    default_value = str(default_backend).strip().lower()
    if default_value not in SUPPORTED_BACKENDS:
        raise ValueError(f'Unsupported configured default_backend: {default_backend!r}')
    value = str(requested or '').strip().lower() or default_value
    if value not in SUPPORTED_BACKENDS:
        raise ValueError(f'Unsupported perception backend: {requested!r}')
    return value


def execution_policy(
    backend: str,
    *,
    scene_collision_sync_ok: bool = False,
    execution_scene_coverage_ok: bool = False,
    tool0_calibration_ok: bool = False,
    controlled_unity_execution_enabled: bool = False,
):
    '''Return readiness and an exact fail-closed reason for the chosen backend.'''
    resolved = resolve_perception_backend(backend)
    if resolved == 'vlg':
        missing = []
        if not scene_collision_sync_ok:
            missing.append('execution-grade full-scene collision synchronization')
        if not execution_scene_coverage_ok:
            missing.append('execution-scene trajectory coverage')
        if not tool0_calibration_ok:
            missing.append('runtime multi-pose tool0 calibration')
        if missing:
            return False, 'VLG is plan-only; missing ' + ' and '.join(missing)
        # Evidence alone never opens motion.  The release configuration must
        # opt into the controlled path; Execute then independently requires an
        # exact Unity runtime, contract IDs and interactive confirmation.
        if not controlled_unity_execution_enabled:
            return False, 'VLG controlled Unity execution is disabled by configuration'
        return True, ''
    return True, ''


def ordered_vlg_candidates(candidates: Sequence[Mapping[str, object]]) -> list:
    '''只按 VLG 声明的 rank 排序，不读取 Unity/场景/物体信息。'''
    if not isinstance(candidates, Sequence) or isinstance(candidates, (str, bytes)):
        raise ValueError('VLG candidates must be a sequence')
    ranked = []
    seen_ranks = set()
    seen_ids = set()
    for raw in candidates:
        if not isinstance(raw, Mapping):
            raise ValueError('VLG candidate must be an object')
        try:
            rank = int(raw['rank'])
            candidate_id = str(raw['candidate_id'])
            score = float(raw['model_score'])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError('VLG candidate identity/rank/score is invalid') from exc
        if rank <= 0 or rank in seen_ranks:
            raise ValueError('VLG candidate ranks must be unique and positive')
        if not candidate_id or candidate_id in seen_ids or not math.isfinite(score):
            raise ValueError('VLG candidate id/score is invalid')
        seen_ranks.add(rank)
        seen_ids.add(candidate_id)
        ranked.append((rank, dict(raw)))
    ranked.sort(key=lambda item: item[0])
    if ranked and [item[0] for item in ranked] != list(range(1, len(ranked) + 1)):
        raise ValueError('VLG candidate ranks must be consecutive from one')
    return [item[1] for item in ranked]


def select_primary_model_candidate(candidates: Sequence[Mapping[str, object]]) -> dict:
    """只返回模型声明的 rank-1 候选，并严格验证数值。

    ``top_k`` 仍可用于调试图和离线指标，但在线控制不得根据 Unity 命中对象、
    可达性或人工目标标签改选较低排名候选。rank-1 不可执行时本次准备直接失败。
    """
    if not candidates:
        raise ValueError('CROG returned no grasp candidates')
    ranked = []
    for candidate in candidates:
        try:
            rank = int(candidate.get('rank', 0))
        except (TypeError, ValueError) as exc:
            raise ValueError('CROG candidate rank is invalid') from exc
        if rank <= 0:
            raise ValueError('CROG candidate rank must be positive')
        ranked.append((rank, candidate))
    ranked.sort(key=lambda item: item[0])
    if ranked[0][0] != 1:
        raise ValueError('CROG did not return a rank-1 candidate')
    if len(ranked) > 1 and ranked[1][0] == 1:
        raise ValueError('CROG returned multiple rank-1 candidates')

    selected = dict(ranked[0][1])
    for field in REQUIRED_CANDIDATE_FIELDS:
        try:
            value = float(selected[field])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f'CROG rank-1 candidate field {field} is invalid') from exc
        if not math.isfinite(value):
            raise ValueError(f'CROG rank-1 candidate field {field} is non-finite')
    return selected


def require_anonymous_handle(
    payload_or_value: Union[Mapping[str, object], str],
    field: str = 'object_handle',
) -> str:
    """验证匿名句柄；可接收协议字典或已取出的字符串，绝不按名称回退。"""
    value = (
        payload_or_value.get(field)
        if isinstance(payload_or_value, Mapping)
        else payload_or_value
    )
    if not isinstance(value, str) or not value.startswith('obj-') or len(value) < 12:
        raise ValueError(f'Unity returned an invalid {field}')
    return value


def handles_match(expected: str, actual: str) -> bool:
    """恒等比较会话句柄，不做名称、大小写或类别推断。"""
    return bool(expected) and expected == actual
