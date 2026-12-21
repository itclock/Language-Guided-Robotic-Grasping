'''ROS 认为“可安全作为下一次规划起点”的 CommandedState 存储。

它不同于任意一帧 /joint_states：只有从 Unity 同步成功或轨迹实际验收成功后才 valid。
执行失败/停止后必须 invalidate，阻止 MoveIt 从一个未经确认的位置继续规划。
'''

import math
import threading
from dataclasses import dataclass
from typing import Dict, List, Sequence


def planning_joint_state_fields(
    commanded_names: Sequence[str],
    commanded_positions: Sequence[float],
    planning_only_joint_name: str,
    planning_only_position: float,
):
    '''Build /joint_states fields without expanding the commanded joint set.

    The additional joint represents the known open gripper configuration in
    the MoveIt collision model.  It is deliberately not written into
    ``CommandedStateStore`` and must never share a name with a commandable UR
    joint.
    '''
    names = [str(name) for name in commanded_names]
    positions = [float(value) for value in commanded_positions]
    auxiliary_name = str(planning_only_joint_name).strip()
    auxiliary_position = float(planning_only_position)
    if len(names) != len(positions):
        raise ValueError('commanded joint_names/positions length mismatch')
    if not auxiliary_name:
        raise ValueError('planning-only joint name is empty')
    if auxiliary_name in names:
        raise ValueError('planning-only joint overlaps the commanded joint set')
    if not math.isfinite(auxiliary_position):
        raise ValueError('planning-only joint position must be finite')
    return names + [auxiliary_name], positions + [auxiliary_position]


def require_commanded_trajectory_joints(
    trajectory_names: Sequence[str], commanded_names: Sequence[str]
) -> None:
    '''Reject any trajectory that could route a planning-only joint to execution.'''
    trajectory = [str(name) for name in trajectory_names]
    commanded = [str(name) for name in commanded_names]
    if (
        len(trajectory) != len(commanded)
        or len(set(trajectory)) != len(trajectory)
        or set(trajectory) != set(commanded)
    ):
        raise ValueError(
            f'trajectory joints are not the commanded UR set: '
            f'got={trajectory}, expected={commanded}'
        )


@dataclass
class StateSnapshot:
    # 锁内状态的不可共享副本；列表复制后调用方不能修改 Store 内部值。
    valid: bool
    joint_names: List[str]
    positions: List[float]
    source: str


class CommandedStateStore:
    # 按固定关节顺序保存状态，并用锁保护多线程 ROS 回调。
    def __init__(self, joint_names: Sequence[str], positions: Sequence[float], valid: bool, source: str):
        if len(joint_names) != len(positions):
            raise ValueError('initial joint_names/positions length mismatch')
        self._expected = list(joint_names)
        self._lock = threading.Lock()
        self._positions = [float(x) for x in positions]
        self._valid = bool(valid)
        self._source = str(source)

    def snapshot(self) -> StateSnapshot:
        with self._lock:
            return StateSnapshot(self._valid, list(self._expected), list(self._positions), self._source)

    def set_named(self, joint_names: Sequence[str], positions: Sequence[float], source: str) -> None:
        # 接受任意输入顺序，但关节集合必须完全相同；写入时重排为固定顺序。
        if len(joint_names) != len(positions):
            raise ValueError('joint_names/positions length mismatch')
        if len(joint_names) != len(self._expected) or set(joint_names) != set(self._expected):
            raise ValueError(f'joint-name mismatch: got={list(joint_names)}, expected={self._expected}')
        values: Dict[str, float] = {name: float(value) for name, value in zip(joint_names, positions)}
        ordered = [values[name] for name in self._expected]
        with self._lock:
            self._positions = ordered
            self._valid = True
            self._source = source or 'manual_reset'

    def invalidate(self, source: str) -> None:
        # 失效时保留最后数值仅供诊断，valid=false 会阻止它成为新规划起点。
        with self._lock:
            self._valid = False
            self._source = source
