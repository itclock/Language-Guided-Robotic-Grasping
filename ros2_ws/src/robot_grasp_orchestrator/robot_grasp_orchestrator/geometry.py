'''抓取编排器使用的纯数学工具。

这里集中处理四元数、抓取方向和 tool0 标定偏移，便于独立单元测试。
所有向量均处于 ROS ``base_link`` 的 FLU 坐标系，四元数顺序为 xyzw。
'''

import math
from typing import Iterable, List, Sequence, Tuple


# Derived from the accepted WSG flat inner-face collision box.
from .wsg_tool_geometry import PAD_HALF_APPROACH_M as FINGER_PAD_HALF_APPROACH_LENGTH_M
from .wsg_tool_geometry import pad_center_for_grasp


def normalize_quaternion(value: Sequence[float]) -> Tuple[float, float, float, float]:
    '''归一化四元数，并拒绝零长度、NaN 或无穷值。'''
    if len(value) != 4:
        raise ValueError('quaternion must contain four values')
    norm = math.sqrt(sum(float(item) ** 2 for item in value))
    if not math.isfinite(norm) or norm < 1e-9:
        raise ValueError('quaternion norm is zero or non-finite')
    return tuple(float(item) / norm for item in value)


def quaternion_rotate(q_xyzw: Sequence[float], vector: Sequence[float]) -> List[float]:
    '''用四元数旋转三维向量；展开公式可避免额外依赖 NumPy。'''
    qx, qy, qz, qw = normalize_quaternion(q_xyzw)
    vx, vy, vz = (float(item) for item in vector)
    # 等价于 q * [v, 0] * q^-1：
    # v' = v + 2*w*(q_xyz × v) + 2*(q_xyz × (q_xyz × v))。
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    return [
        vx + qw * tx + (qy * tz - qz * ty),
        vy + qw * ty + (qz * tx - qx * tz),
        vz + qw * tz + (qx * ty - qy * tx),
    ]


def _quaternion_from_rotation_columns(
    x_axis: Sequence[float],
    y_axis: Sequence[float],
    z_axis: Sequence[float],
) -> Tuple[float, float, float, float]:
    """Convert an orthonormal right-handed basis (matrix columns) to xyzw."""
    # 输入的三个轴就是旋转矩阵的三列。按 trace 分支计算，可避免接近
    # 180° 旋转时除以很小的数造成数值不稳定。
    matrix = (
        (float(x_axis[0]), float(y_axis[0]), float(z_axis[0])),
        (float(x_axis[1]), float(y_axis[1]), float(z_axis[1])),
        (float(x_axis[2]), float(y_axis[2]), float(z_axis[2])),
    )
    trace = matrix[0][0] + matrix[1][1] + matrix[2][2]
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * scale
        qx = (matrix[2][1] - matrix[1][2]) / scale
        qy = (matrix[0][2] - matrix[2][0]) / scale
        qz = (matrix[1][0] - matrix[0][1]) / scale
    elif matrix[0][0] > matrix[1][1] and matrix[0][0] > matrix[2][2]:
        scale = math.sqrt(1.0 + matrix[0][0] - matrix[1][1] - matrix[2][2]) * 2.0
        qw = (matrix[2][1] - matrix[1][2]) / scale
        qx = 0.25 * scale
        qy = (matrix[0][1] + matrix[1][0]) / scale
        qz = (matrix[0][2] + matrix[2][0]) / scale
    elif matrix[1][1] > matrix[2][2]:
        scale = math.sqrt(1.0 + matrix[1][1] - matrix[0][0] - matrix[2][2]) * 2.0
        qw = (matrix[0][2] - matrix[2][0]) / scale
        qx = (matrix[0][1] + matrix[1][0]) / scale
        qy = 0.25 * scale
        qz = (matrix[1][2] + matrix[2][1]) / scale
    else:
        scale = math.sqrt(1.0 + matrix[2][2] - matrix[0][0] - matrix[1][1]) * 2.0
        qw = (matrix[1][0] - matrix[0][1]) / scale
        qx = (matrix[0][2] + matrix[2][0]) / scale
        qy = (matrix[1][2] + matrix[2][1]) / scale
        qz = 0.25 * scale
    return normalize_quaternion((qx, qy, qz, qw))


def quaternion_from_rotation_columns(
    x_axis: Sequence[float],
    y_axis: Sequence[float],
    z_axis: Sequence[float],
) -> Tuple[float, float, float, float]:
    '''把三个右手正交基列转换为 ROS xyzw 四元数。'''
    return _quaternion_from_rotation_columns(x_axis, y_axis, z_axis)


def multiply_rotation_row_major(
    left: Sequence[float], right: Sequence[float]
) -> Tuple[float, ...]:
    '''计算两个按行展开的 3×3 旋转矩阵 ``left * right``。'''
    if len(left) != 9 or len(right) != 9:
        raise ValueError('rotation matrices must each contain nine values')
    left_values = [float(value) for value in left]
    right_values = [float(value) for value in right]
    if not all(math.isfinite(value) for value in left_values + right_values):
        raise ValueError('rotation matrix contains a non-finite value')
    return tuple(
        sum(left_values[row * 3 + k] * right_values[k * 3 + column] for k in range(3))
        for row in range(3)
        for column in range(3)
    )


def transform_point_row_major_4x4(
    transform: Sequence[float], point: Sequence[float]
) -> Tuple[float, float, float]:
    '''使用行优先 ``T_base_from_optical`` 变换一个三维列向量点。'''
    if len(transform) != 16 or len(point) != 3:
        raise ValueError('transform and point must contain 16 and 3 values')
    matrix = [float(value) for value in transform]
    xyz = [float(value) for value in point]
    if not all(math.isfinite(value) for value in matrix + xyz):
        raise ValueError('transform or point contains a non-finite value')
    return tuple(
        sum(matrix[row * 4 + column] * xyz[column] for column in range(3))
        + matrix[row * 4 + 3]
        for row in range(3)
    )


def vlg_grasp_in_base(
    base_from_optical: Sequence[float],
    center_optical_m: Sequence[float],
    rotation_optical_from_grasp: Sequence[float],
    *,
    symmetric: bool = False,
):
    '''把 VLG 6-DoF 候选转换为 base_link 抓取中心、approach 和 tool0 姿态。

    VLG 旋转三列为 approach/closing/binormal。WSG 直接安装到 tool0；
    已核对的平指垫固定映射为 ``+X=closing``、
    ``+Y=binormal``、``+Z=approach``；对称分支同时反转 closing/binormal，
    保持 approach 不变，相当于绕工具 Z 轴旋转 180°。
    '''
    if len(base_from_optical) != 16 or len(rotation_optical_from_grasp) != 9:
        raise ValueError('VLG transform/rotation sizes are invalid')
    base_rotation = (
        float(base_from_optical[0]), float(base_from_optical[1]), float(base_from_optical[2]),
        float(base_from_optical[4]), float(base_from_optical[5]), float(base_from_optical[6]),
        float(base_from_optical[8]), float(base_from_optical[9]), float(base_from_optical[10]),
    )
    base_from_grasp = multiply_rotation_row_major(
        base_rotation, rotation_optical_from_grasp
    )
    approach = (base_from_grasp[0], base_from_grasp[3], base_from_grasp[6])
    sign = -1.0 if symmetric else 1.0
    closing = tuple(sign * value for value in (
        base_from_grasp[1], base_from_grasp[4], base_from_grasp[7]
    ))
    binormal = tuple(sign * value for value in (
        base_from_grasp[2], base_from_grasp[5], base_from_grasp[8]
    ))
    # WSG visible inner faces map closing/binormal/approach to tool0 X/Y/Z.
    quaternion = quaternion_from_rotation_columns(closing, binormal, approach)
    center_base = transform_point_row_major_4x4(base_from_optical, center_optical_m)
    return center_base, approach, closing, binormal, quaternion


def require_point_in_workspace(
    point: Sequence[float],
    minimum_xyz: Sequence[float],
    maximum_xyz: Sequence[float],
    field: str = 'point',
) -> Tuple[float, float, float]:
    '''验证有限三维点位于配置的通用 base_link 轴对齐工作区。'''
    if len(point) != 3 or len(minimum_xyz) != 3 or len(maximum_xyz) != 3:
        raise ValueError('workspace point and bounds must contain three values')
    xyz = tuple(float(value) for value in point)
    lower = tuple(float(value) for value in minimum_xyz)
    upper = tuple(float(value) for value in maximum_xyz)
    if not all(math.isfinite(value) for value in xyz + lower + upper):
        raise ValueError('workspace point or bounds contain a non-finite value')
    if any(lower[index] >= upper[index] for index in range(3)):
        raise ValueError('workspace minimum must be below maximum on every axis')
    if any(not lower[index] <= xyz[index] <= upper[index] for index in range(3)):
        raise ValueError(f'{field} is outside the configured base_link workspace')
    return xyz


def top_down_quaternion_from_grasp_axis(axis_base: Sequence[float]) -> Tuple[float, float, float, float]:
    """Point tool +Z down and align tool +X with the projected grasp axis.

    Unity measures the grasp center along tool0 local +Z.  A top-down grasp
    must therefore map local +Z to base_link -Z; the previous Euler shortcut
    rotated this calibrated offset into the table plane and produced an
    unreachable tool origin.
    """
    # tool0 局部 +Z 指向接触中心，因此俯抓时令它朝 base_link -Z；
    # CROG/Unity 投影出的水平抓取轴则对齐 WSG 的物理闭合轴 tool0 局部 +X。
    if len(axis_base) != 3:
        raise ValueError('grasp axis must contain three values')
    ax, ay = float(axis_base[0]), float(axis_base[1])
    length = math.hypot(ax, ay)
    if not math.isfinite(length) or length < 1e-6:
        raise ValueError('horizontal grasp axis is degenerate')
    x_axis = (ax / length, ay / length, 0.0)
    z_axis = (0.0, 0.0, -1.0)
    # y = z cross x keeps [x y z] right handed.
    y_axis = (x_axis[1], -x_axis[0], 0.0)
    return _quaternion_from_rotation_columns(x_axis, y_axis, z_axis)


def tool_origin_for_contact(
    contact_base: Sequence[float],
    tool_orientation_xyzw: Sequence[float],
    grasp_center_from_tool0_flu: Sequence[float],
) -> List[float]:
    '''由期望接触中心反算 tool0 原点，必须使用 Unity 实测标定偏移。'''
    if len(contact_base) != 3 or len(grasp_center_from_tool0_flu) != 3:
        raise ValueError('contact and calibrated offset must contain three values')
    rotated_offset = quaternion_rotate(tool_orientation_xyzw, grasp_center_from_tool0_flu)
    return [float(contact_base[i]) - rotated_offset[i] for i in range(3)]


def vlg_pad_center_for_grasp(
    grasp_point_base: Sequence[float], approach_base: Sequence[float], model_depth_m: float,
) -> List[float]:
    """Preserve FGC point/depth, align the WSG physical pad front."""
    return pad_center_for_grasp(grasp_point_base, approach_base, model_depth_m)


def shifted(values: Sequence[float], direction: Sequence[float], distance: float) -> List[float]:
    '''沿给定方向移动指定距离；方向不要求预先归一化。'''
    if len(values) != 3 or len(direction) != 3:
        raise ValueError('position and direction must contain three values')
    norm = math.sqrt(sum(float(item) ** 2 for item in direction))
    if norm < 1e-9:
        raise ValueError('shift direction is degenerate')
    return [
        float(values[i]) + float(direction[i]) * float(distance) / norm
        for i in range(3)
    ]


def max_joint_delta(start: Sequence[float], point_sets: Iterable[Sequence[float]]) -> float:
    '''计算轨迹相邻点之间最大的单关节跳变量，用于执行前安全检查。'''
    previous = [float(value) for value in start]
    maximum = 0.0
    for point in point_sets:
        current = [float(value) for value in point]
        if len(current) != len(previous):
            raise ValueError('trajectory point size mismatch')
        maximum = max(maximum, *(abs(a - b) for a, b in zip(current, previous)))
        previous = current
    return maximum
