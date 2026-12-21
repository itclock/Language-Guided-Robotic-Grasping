'''MoveIt JointTrajectory 到固定频率 Unity 目标的纯函数工具。'''

from bisect import bisect_right
from typing import List, Sequence, Tuple


def validate_and_reorder(joint_names: Sequence[str], points, expected_joints: Sequence[str]) -> Tuple[List[float], List[List[float]]]:
    '''严格验证轨迹并按 Unity 期望的六关节顺序重排。

    关节集合必须完全相等，时间必须非递减，位置不能含 NaN/Inf；任何问题在开始
    运动前拒绝，而不是执行到半途才暴露。
    '''
    if not points:
        raise ValueError("trajectory has no points")
    if len(joint_names) != len(expected_joints) or set(joint_names) != set(expected_joints):
        raise ValueError(f"trajectory joints mismatch: got={list(joint_names)}, expected={list(expected_joints)}")
    source_index = {name: i for i, name in enumerate(joint_names)}
    order = [source_index[name] for name in expected_joints]
    times: List[float] = []
    positions: List[List[float]] = []
    last_time = -1.0
    for index, point in enumerate(points):
        if len(point.positions) != len(joint_names):
            raise ValueError(f"point {index}: positions length mismatch")
        t = float(point.time_from_start.sec) + float(point.time_from_start.nanosec) * 1e-9
        if t < 0.0:
            raise ValueError(f"point {index}: negative time_from_start")
        if t < last_time:
            raise ValueError("time_from_start must be nondecreasing")
        q = [float(point.positions[i]) for i in order]
        if any(value != value or abs(value) == float("inf") for value in q):
            raise ValueError(f"point {index}: NaN/Inf position")
        times.append(t)
        positions.append(q)
        last_time = t
    if times[-1] <= 0.0:
        raise ValueError("trajectory duration must be > 0")
    return times, positions


def interpolate_linear(elapsed: float, times: Sequence[float], positions: Sequence[Sequence[float]]) -> List[float]:
    '''在包围 elapsed 的两个 MoveIt 轨迹点之间做逐关节线性插值。'''
    if elapsed <= times[0]:
        return list(positions[0])
    if elapsed >= times[-1]:
        return list(positions[-1])
    hi = bisect_right(times, elapsed)
    lo = max(0, hi - 1)
    hi = min(hi, len(times) - 1)
    t0, t1 = times[lo], times[hi]
    p0, p1 = positions[lo], positions[hi]
    if t1 <= t0:
        return list(p1)
    alpha = (elapsed - t0) / (t1 - t0)
    return [a + (b - a) * alpha for a, b in zip(p0, p1)]
