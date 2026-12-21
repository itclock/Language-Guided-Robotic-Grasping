'''Stable, complete MoveIt OctoMap geometry digest (wire format unchanged).'''

from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass
from typing import Iterable, Sequence


_DOMAIN = b'robotplatform-octomap-snapshot-v1\0'


@dataclass(frozen=True)
class OctomapSnapshot:
    sha256: str
    serialized_tree_bytes: int
    nonempty: bool


def _append_text(hasher, value: str) -> None:
    encoded = str(value).encode('utf-8')
    hasher.update(struct.pack('>I', len(encoded)))
    hasher.update(encoded)


def _tree_bytes(data: Iterable[int]) -> bytes:
    # ROS int8[] is array('b'). Read its complete byte buffer in C instead of
    # running int(value) & 0xff millions of times in Python on every readback.
    # Signed/unsigned one-byte elements have exactly the old masked encoding.
    # Other iterables retain the original conversion and error behaviour.
    try:
        view = memoryview(data)
    except TypeError:
        view = None
    if view is not None and view.itemsize == 1 and view.ndim == 1 and view.format in ('b', 'B'):
        return view.tobytes()
    try:
        return bytes(int(value) & 0xFF for value in data)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('OctoMap tree data must contain byte-sized integers') from exc


def octomap_snapshot(
    *,
    frame_id: str,
    origin_position_xyz: Sequence[float],
    origin_orientation_xyzw: Sequence[float],
    tree_id: str,
    binary: bool,
    resolution: float,
    data: Iterable[int],
) -> OctomapSnapshot:
    position = tuple(float(value) for value in origin_position_xyz)
    orientation = tuple(float(value) for value in origin_orientation_xyzw)
    resolution_value = float(resolution)
    if len(position) != 3 or len(orientation) != 4:
        raise ValueError('OctoMap origin must contain xyz and xyzw values')
    if not all(math.isfinite(value) for value in position + orientation):
        raise ValueError('OctoMap origin contains a non-finite value')
    tree_data = _tree_bytes(data)
    if not math.isfinite(resolution_value) or resolution_value < 0.0:
        raise ValueError('OctoMap resolution must be finite and non-negative')
    if tree_data and resolution_value <= 0.0:
        raise ValueError('A non-empty OctoMap must have a positive resolution')
    hasher = hashlib.sha256()
    hasher.update(_DOMAIN)
    _append_text(hasher, frame_id)
    _append_text(hasher, tree_id)
    hasher.update(struct.pack('>?d', bool(binary), resolution_value))
    hasher.update(struct.pack('>3d', *position))
    hasher.update(struct.pack('>4d', *orientation))
    hasher.update(struct.pack('>Q', len(tree_data)))
    hasher.update(tree_data)
    return OctomapSnapshot(
        sha256=hasher.hexdigest(), serialized_tree_bytes=len(tree_data), nonempty=bool(tree_data),
    )
