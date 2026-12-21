'''VLG 原始云 -> 机器人自过滤云 -> OctoMap 的确定性回执。

The MoveIt point-cloud updater is asynchronous. Merely observing a non-empty
OctoMap does not prove which published cloud produced it. This module builds a
small, immutable audit chain:

MoveIt 点云更新器是异步组件。仅看到非空 OctoMap，不能证明它来自当前 VLG
请求。本模块把三个阶段压缩成一个不可变、可重算的审计链：

1. hash the exact filtered PointCloud2 payload and structural metadata;
2. require its ROS timestamp to equal the one-shot source cloud timestamp;
3. bind that acknowledgement to the VLG ``environment_id`` and the resulting
   OctoMap snapshot hash.

The receipt contains geometry hashes only. It never receives object names,
Unity handles, semantic labels, collider IDs, or Ground Truth transforms.
回执只处理几何摘要；它不接收对象名称、Unity 句柄、语义标签、Collider ID 或
Ground Truth Transform，因此不能成为隐藏的目标选择器。
'''

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Iterable, Sequence


_SHA256_RE = re.compile(r'^[0-9a-f]{64}$')


@dataclass(frozen=True)
class FilteredCloudAck:
    '''一次 MoveIt 自过滤 PointCloud2 消息的可审计摘要。'''

    stamp_ns: int
    frame_id: str
    point_count: int
    serialized_data_bytes: int
    data_sha256: str
    # ``cloud_sha256`` binds the transport timestamp to one exact updater
    # acknowledgement. ``content_sha256`` deliberately omits that timestamp so
    # the same anonymous geometry can be replayed later and compared byte for
    # byte without pretending it is the original ROS message.
    content_sha256: str
    cloud_sha256: str


@dataclass(frozen=True)
class EnvironmentReceipt:
    '''把源观测、自过滤结果和 OctoMap 连接起来的哈希链。'''

    sha256: str
    environment_id: str
    source_cloud_sha256: str
    source_stamp_ns: int
    filtered_cloud: FilteredCloudAck
    octomap_sha256: str
    octomap_serialized_tree_bytes: int


def _require_sha256(value: str, field: str) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise ValueError(f'{field} must be a lowercase SHA-256 hex digest')
    return value


def _canonical_sha256(metadata: dict, data: bytes = b'') -> str:
    '''对规范 JSON 元数据及无歧义原始字节序列计算 SHA-256。'''

    encoded = json.dumps(
        metadata,
        sort_keys=True,
        separators=(',', ':'),
        ensure_ascii=True,
        allow_nan=False,
    ).encode('ascii')
    digest = hashlib.sha256()
    digest.update(encoded)
    digest.update(b'\x00')
    digest.update(data)
    return digest.hexdigest()


def filtered_cloud_ack(
    *,
    stamp_sec: int,
    stamp_nanosec: int,
    frame_id: str,
    fields: Iterable[Sequence[object]],
    height: int,
    width: int,
    is_bigendian: bool,
    point_step: int,
    row_step: int,
    is_dense: bool,
    data: bytes,
) -> FilteredCloudAck:
    '''校验并哈希 PointCloud2 的精确结构与原始 data。

    ``fields`` items are ``(name, offset, datatype, count)``. Keeping this
    function ROS-message independent makes malformed-length and determinism
    behavior easy to test without spinning a ROS graph.

    fields 每项固定为 ``(name, offset, datatype, count)``。这里刻意不依赖 ROS
    消息类，使长度错误、字段布局和确定性可以在不启动 ROS graph 时单元测试。
    '''

    stamp_sec = int(stamp_sec)
    stamp_nanosec = int(stamp_nanosec)
    if stamp_sec < 0 or not 0 <= stamp_nanosec < 1_000_000_000:
        raise ValueError('filtered cloud has an invalid ROS timestamp')
    if not isinstance(frame_id, str) or not frame_id:
        raise ValueError('filtered cloud frame_id must be non-empty')

    height = int(height)
    width = int(width)
    point_step = int(point_step)
    row_step = int(row_step)
    if height <= 0 or width <= 0 or point_step <= 0 or row_step <= 0:
        raise ValueError('filtered cloud dimensions and strides must be positive')
    if row_step < width * point_step:
        raise ValueError('filtered cloud row_step is shorter than one point row')

    raw = bytes(data)
    expected_bytes = row_step * height
    if len(raw) != expected_bytes:
        raise ValueError(
            'filtered cloud data length mismatch: '
            f'expected {expected_bytes}, got {len(raw)}'
        )

    normalized_fields = []
    for field in fields:
        if len(field) != 4:
            raise ValueError('each PointCloud2 field must have four attributes')
        name, offset, datatype, count = field
        if not isinstance(name, str) or not name:
            raise ValueError('PointCloud2 field name must be non-empty')
        offset = int(offset)
        datatype = int(datatype)
        count = int(count)
        if offset < 0 or datatype <= 0 or count <= 0:
            raise ValueError('PointCloud2 field layout contains an invalid value')
        normalized_fields.append([name, offset, datatype, count])
    if not normalized_fields:
        raise ValueError('filtered cloud must declare at least one field')

    stamp_ns = stamp_sec * 1_000_000_000 + stamp_nanosec
    content_metadata = {
        'schema_version': 1,
        'frame_id': frame_id,
        'fields': normalized_fields,
        'height': height,
        'width': width,
        'is_bigendian': bool(is_bigendian),
        'point_step': point_step,
        'row_step': row_step,
        'is_dense': bool(is_dense),
    }
    stamped_metadata = dict(content_metadata, stamp_ns=stamp_ns)
    return FilteredCloudAck(
        stamp_ns=stamp_ns,
        frame_id=frame_id,
        point_count=height * width,
        serialized_data_bytes=len(raw),
        data_sha256=hashlib.sha256(raw).hexdigest(),
        content_sha256=_canonical_sha256(content_metadata, raw),
        cloud_sha256=_canonical_sha256(stamped_metadata, raw),
    )


def aggregate_filtered_cloud_acks(
    acknowledgements: Sequence[FilteredCloudAck],
) -> FilteredCloudAck:
    '''Bind an ordered, chunked PointCloud2 transfer into one audit value.

    Large fixed-grid collider clouds can exceed the practical processing size
    of one MoveIt PointCloudOctomapUpdater callback. Each transport chunk is
    individually acknowledged by exact timestamp; this function then binds
    their stable content hashes, sizes and order.  The aggregate content hash
    deliberately ignores timestamps so an identical replay can be compared.
    '''

    items = tuple(acknowledgements)
    if not items:
        raise ValueError('at least one filtered cloud acknowledgement is required')
    if len(items) == 1:
        return items[0]
    frame_id = items[0].frame_id
    if not frame_id or any(item.frame_id != frame_id for item in items):
        raise ValueError('filtered cloud chunks must use one common frame_id')
    if any(
        item.point_count <= 0 or item.serialized_data_bytes <= 0
        for item in items
    ):
        raise ValueError('filtered cloud chunks must be non-empty')
    stable_batches = [
        {
            'point_count': item.point_count,
            'serialized_data_bytes': item.serialized_data_bytes,
            'data_sha256': _require_sha256(item.data_sha256, 'chunk data_sha256'),
            'content_sha256': _require_sha256(
                item.content_sha256, 'chunk content_sha256'
            ),
        }
        for item in items
    ]
    stamped_batches = [
        dict(
            stable,
            stamp_ns=item.stamp_ns,
            cloud_sha256=_require_sha256(
                item.cloud_sha256, 'chunk cloud_sha256'
            ),
        )
        for stable, item in zip(stable_batches, items)
    ]
    stable_metadata = {
        'schema_version': 1,
        'aggregation': 'ordered_pointcloud2_batches',
        'frame_id': frame_id,
        'batches': stable_batches,
    }
    stamped_metadata = dict(stable_metadata, batches=stamped_batches)
    return FilteredCloudAck(
        # The final chunk is the completion fence for the whole transfer.
        stamp_ns=items[-1].stamp_ns,
        frame_id=frame_id,
        point_count=sum(item.point_count for item in items),
        serialized_data_bytes=sum(
            item.serialized_data_bytes for item in items
        ),
        data_sha256=_canonical_sha256(
            {
                'schema_version': 1,
                'ordered_chunk_data_sha256': [
                    item.data_sha256 for item in items
                ],
            }
        ),
        content_sha256=_canonical_sha256(stable_metadata),
        cloud_sha256=_canonical_sha256(stamped_metadata),
    )


def environment_receipt(
    *,
    environment_id: str,
    source_cloud_sha256: str,
    source_stamp_ns: int,
    filtered_cloud: FilteredCloudAck,
    octomap_sha256: str,
    octomap_serialized_tree_bytes: int,
) -> EnvironmentReceipt:
    '''把同时间戳过滤云确认与一个非空 OctoMap tree 绑定。'''

    environment_id = _require_sha256(environment_id, 'environment_id')
    source_cloud_sha256 = _require_sha256(
        source_cloud_sha256, 'source_cloud_sha256'
    )
    octomap_sha256 = _require_sha256(octomap_sha256, 'octomap_sha256')
    source_stamp_ns = int(source_stamp_ns)
    if source_stamp_ns < 0:
        raise ValueError('source_stamp_ns must be non-negative')
    if filtered_cloud.stamp_ns != source_stamp_ns:
        raise ValueError(
            'filtered cloud timestamp does not match the one-shot source cloud'
        )
    octomap_serialized_tree_bytes = int(octomap_serialized_tree_bytes)
    if octomap_serialized_tree_bytes <= 0:
        raise ValueError('OctoMap snapshot must contain serialized tree bytes')

    metadata = {
        'schema_version': 2,
        'environment_id': environment_id,
        'source_cloud_sha256': source_cloud_sha256,
        'source_stamp_ns': source_stamp_ns,
        'filtered_cloud': {
            'stamp_ns': filtered_cloud.stamp_ns,
            'frame_id': filtered_cloud.frame_id,
            'point_count': filtered_cloud.point_count,
            'serialized_data_bytes': filtered_cloud.serialized_data_bytes,
            'data_sha256': filtered_cloud.data_sha256,
            'content_sha256': filtered_cloud.content_sha256,
            'cloud_sha256': filtered_cloud.cloud_sha256,
        },
        'octomap_sha256': octomap_sha256,
        'octomap_serialized_tree_bytes': octomap_serialized_tree_bytes,
    }
    return EnvironmentReceipt(
        sha256=_canonical_sha256(metadata),
        environment_id=environment_id,
        source_cloud_sha256=source_cloud_sha256,
        source_stamp_ns=source_stamp_ns,
        filtered_cloud=filtered_cloud,
        octomap_sha256=octomap_sha256,
        octomap_serialized_tree_bytes=octomap_serialized_tree_bytes,
    )
