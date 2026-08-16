#!/usr/bin/env python3
"""Upload associated offline-ADAS bags as Segments.ai multisensor sequences.

AssociationGroup source indices are the synchronization contract.  Each bag
directory becomes one sample containing four point-cloud sequences, six JPEG
sequences, map-frame tracking cuboids, and a complete semantic JSONL export of
every /tf and /tf_static TransformStamped record.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import re
import shutil
import statistics
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, BinaryIO, Iterable

import numpy as np
import rosbag2_py
import yaml
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
from visualization_msgs.msg import Marker

from upload_segments_ros2_mcap import (
    TfBuffer,
    normalize_frame_id,
    normalize_yaw,
    q_normalize,
    yaw_from_quaternion,
)
from lidar_deskew import (
    LIDAR_DESKEW_METHOD,
    PoseTrajectory,
    RigidTransform,
    deskew_pointcloud_to_reference,
)


EXPECTED_LIDAR_TYPE = "sensor_msgs/msg/PointCloud2"
EXPECTED_CAMERA_TYPE = "sensor_msgs/msg/CompressedImage"
EXPECTED_TRACK_TYPE = "visualization_msgs/msg/MarkerArray"
EXPECTED_GROUP_TYPE = "multi_lidar_cam_association/msg/AssociationGroup"
EXPECTED_TF_TYPE = "tf2_msgs/msg/TFMessage"
ASSET_LIMIT_BYTES = 100 * 1024 * 1024
TRACK_NAMESPACE = re.compile(r"^bevfusion_tracking/([^/]+)/fill$")


@dataclass(frozen=True)
class Sensor:
    name: str
    topic: str
    association_source_topic: str | None = None


@dataclass(frozen=True)
class GroupFrame:
    group_id: int
    timestamp_ns: int
    lidar_source_indices: dict[str, int]
    lidar_timestamps_ns: dict[str, int]
    camera_timestamps_ns: dict[str, int]


@dataclass
class AssetFrame:
    group_index: int
    timestamp_ns: int
    frame_id: str
    asset_key: str
    file_path: Path | None
    bounds: dict[str, float] = field(default_factory=dict)
    ego_pose: dict[str, Any] | None = None
    url: str | None = None


@dataclass
class BagExport:
    sample_name: str
    bag_dir: Path
    mcap: Path
    groups: list[GroupFrame]
    lidar_frames: dict[str, list[AssetFrame]]
    camera_frames: dict[str, list[AssetFrame]]
    tracking_frames: list[list[dict[str, Any]]]
    tf_sidecar: Path | None
    tf_message_counts: dict[str, int]
    tf_transform_count: int
    tf_edges: list[str]
    class_counts: dict[str, int]
    unique_track_count: int
    tracking_group_offset_ns: int
    lidar_input_point_counts: dict[str, int]
    lidar_output_point_counts: dict[str, int]
    lidar_nonfinite_point_counts: dict[str, int]
    lidar_extrapolated_point_counts: dict[str, int]
    lidar_scan_span_ns: dict[str, dict[str, int]]


@dataclass(frozen=True)
class Settings:
    config_path: Path
    api_key_file: Path
    organization: str
    dataset: str
    dataset_id: str
    labelset: str
    create_dataset: bool
    dataset_description: str
    task_type: str
    format_version: str
    enable_3d_cuboid_rotation: bool
    bag_root: Path
    bag_glob: str
    association_topic: str
    tracking_topic: str
    tracking_group_offset_tolerance_ns: int
    tf_topics: tuple[str, ...]
    world_frame: str
    body_frame: str
    lidars: tuple[Sensor, ...]
    cameras: tuple[Sensor, ...]
    categories: tuple[dict[str, Any], ...]
    class_map: dict[str, int]
    include_bounds: bool
    upload_labels: bool
    label_status: str
    upload_tf_sidecar: bool
    max_tf_delta_ns: int
    max_pose_extrapolation_ns: int
    upload_workers: int
    asset_requests_per_second: float
    retries: int
    state_dir: Path
    work_dir: Path
    keep_staging: bool


class Manifest:
    """Thread-safe, atomic upload checkpoint for one sample."""

    def __init__(self, path: Path, sample_name: str, mcap: Path) -> None:
        self.path = path
        self.lock = threading.Lock()
        fingerprint = {
            "path": str(mcap),
            "size": mcap.stat().st_size,
            "mtime_ns": mcap.stat().st_mtime_ns,
        }
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("sample_name") != sample_name:
                raise RuntimeError(f"state file belongs to another sample: {path}")
            if data.get("source") != fingerprint:
                raise RuntimeError(
                    f"source MCAP changed since upload state was created: {path}; "
                    "move the state file aside before uploading the replacement bag"
                )
            self.data = data
        else:
            self.data = {
                "version": 1,
                "sample_name": sample_name,
                "source": fingerprint,
                "assets": {},
            }
            self._write()

    def _write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(f".{self.path.name}.tmp.{os.getpid()}")
        temporary.write_text(
            json.dumps(self.data, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, self.path)

    def asset_url(self, key: str) -> str | None:
        with self.lock:
            value = self.data.get("assets", {}).get(key)
            return str(value) if value else None

    def save_asset(self, key: str, url: str) -> None:
        with self.lock:
            self.data.setdefault("assets", {})[key] = url
            self._write()

    def save_sample(self, uuid: str) -> None:
        with self.lock:
            self.data["sample_uuid"] = uuid
            self._write()

    def save_complete(self) -> None:
        with self.lock:
            self.data["prelabel_verified"] = True
            self._write()


class UploadPacer:
    """Global start-rate limit and shared server-directed cooldown."""

    def __init__(self, requests_per_second: float) -> None:
        self.interval = 1.0 / requests_per_second
        self.lock = threading.Lock()
        self.next_start = 0.0
        self.cooldown_until = 0.0

    def acquire(self) -> None:
        while True:
            with self.lock:
                now = time.monotonic()
                allowed_at = max(self.next_start, self.cooldown_until)
                if now >= allowed_at:
                    self.next_start = now + self.interval
                    return
                delay = allowed_at - now
            time.sleep(delay)

    def cooldown(self, seconds: float) -> None:
        with self.lock:
            until = time.monotonic() + max(0.0, seconds)
            if until > self.cooldown_until:
                self.cooldown_until = until


def _mapping(value: Any, path: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{path} must be a mapping")
    return value


def _list(value: Any, path: str) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError(f"{path} must be a list")
    return value


def _text(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{path} must be a non-empty string")
    return value.strip()


def _resolve_project_path(value: Any, path: str) -> Path:
    raw = _text(value, path)
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        candidate = Path(__file__).resolve().parent / candidate
    return candidate.resolve()


def _parse_sensors(
    value: Any,
    path: str,
    expected_count: int,
    require_association_source: bool = False,
) -> tuple[Sensor, ...]:
    result: list[Sensor] = []
    for index, item in enumerate(_list(value, path)):
        sensor = _mapping(item, f"{path}[{index}]")
        association_source = sensor.get("association_source_topic")
        if require_association_source:
            association_source = _text(
                association_source,
                f"{path}[{index}].association_source_topic",
            )
        elif association_source is not None:
            association_source = _text(
                association_source,
                f"{path}[{index}].association_source_topic",
            )
        result.append(Sensor(
            name=_text(sensor.get("name"), f"{path}[{index}].name"),
            topic=_text(sensor.get("topic"), f"{path}[{index}].topic"),
            association_source_topic=association_source,
        ))
    if len(result) != expected_count:
        raise ValueError(f"{path} must define exactly {expected_count} sensors")
    if len({item.name for item in result}) != len(result):
        raise ValueError(f"{path} contains duplicate sensor names")
    if len({item.topic for item in result}) != len(result):
        raise ValueError(f"{path} contains duplicate topics")
    association_sources = [item.association_source_topic for item in result if item.association_source_topic]
    if len(set(association_sources)) != len(association_sources):
        raise ValueError(f"{path} contains duplicate association source topics")
    return tuple(result)


def load_settings(path: Path) -> Settings:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    root = _mapping(raw, "config")
    segments_ai = _mapping(root.get("segments_ai"), "segments_ai")
    if "api_key" in segments_ai:
        raise ValueError("segments_ai.api_key is forbidden; use api_key_file")
    rosbag = _mapping(root.get("rosbag"), "rosbag")
    sensors = _mapping(root.get("sensors"), "sensors")
    taxonomy = _mapping(root.get("taxonomy"), "taxonomy")
    upload = _mapping(root.get("upload"), "upload")

    organization = _text(segments_ai.get("organization"), "segments_ai.organization")
    dataset = _text(segments_ai.get("dataset"), "segments_ai.dataset")
    if "/" in dataset:
        raise ValueError("segments_ai.dataset must be the dataset name, not owner/name")
    task_type = _text(segments_ai.get("task_type"), "segments_ai.task_type")
    if task_type != "multisensor-sequence":
        raise ValueError("segments_ai.task_type must be multisensor-sequence")
    format_version = _text(segments_ai.get("format_version"), "segments_ai.format_version")
    if format_version != "0.2":
        raise ValueError("segments_ai.format_version must be 0.2")
    if segments_ai.get("enable_3d_cuboid_rotation") is not True:
        raise ValueError("segments_ai.enable_3d_cuboid_rotation must be true")

    lidars = _parse_sensors(sensors.get("lidars"), "sensors.lidars", 4)
    cameras = _parse_sensors(
        sensors.get("cameras"),
        "sensors.cameras",
        6,
        require_association_source=True,
    )
    if {item.name for item in lidars} & {item.name for item in cameras}:
        raise ValueError("LiDAR and camera sensor names must be globally unique")

    raw_categories = _list(taxonomy.get("categories"), "taxonomy.categories")
    if len(raw_categories) != 10:
        raise ValueError("taxonomy.categories must define exactly the ten detector classes")
    categories: list[dict[str, Any]] = []
    for index, item in enumerate(raw_categories):
        category = dict(_mapping(item, f"taxonomy.categories[{index}]"))
        category["name"] = _text(category.get("name"), f"taxonomy.categories[{index}].name")
        category["id"] = int(category.get("id"))
        if category.get("has_instances") is not True:
            raise ValueError(f"category {category['name']} must have has_instances: true")
        color = category.get("color")
        if not isinstance(color, list) or len(color) not in (3, 4):
            raise ValueError(f"category {category['name']} needs an RGB or RGBA color")
        if any(not isinstance(part, int) or part < 0 or part > 255 for part in color):
            raise ValueError(f"category {category['name']} color channels must be integers 0..255")
        categories.append(category)
    if len({item["id"] for item in categories}) != 10:
        raise ValueError("taxonomy category IDs must be unique")
    if len({item["name"] for item in categories}) != 10:
        raise ValueError("taxonomy category names must be unique")

    raw_class_map = _mapping(taxonomy.get("class_map"), "taxonomy.class_map")
    class_map = {_text(name, "taxonomy.class_map key"): int(value) for name, value in raw_class_map.items()}
    category_pairs = {item["name"]: item["id"] for item in categories}
    if class_map != category_pairs:
        raise ValueError("taxonomy.class_map must map every category name to its exact ID")

    tf_topics = tuple(_text(item, "rosbag.tf_topics[]") for item in _list(rosbag.get("tf_topics"), "rosbag.tf_topics"))
    if tf_topics != ("/tf", "/tf_static"):
        raise ValueError("rosbag.tf_topics must contain /tf then /tf_static")
    if upload.get("upload_tf_sidecar") is not True:
        raise ValueError("upload.upload_tf_sidecar must be true so no TF records are omitted")
    if upload.get("upload_labels") is not True:
        raise ValueError("upload.upload_labels must be true for prelabelled tracking cuboids")
    label_status = _text(upload.get("label_status", "prelabeled"), "upload.label_status").lower()
    if label_status != "prelabeled":
        raise ValueError("upload.label_status must be prelabeled")

    workers = int(upload.get("upload_workers", 8))
    asset_requests_per_second = float(upload.get("asset_requests_per_second", 12.0))
    retries = int(upload.get("retries", 8))
    max_tf_delta_ms = float(upload.get("max_tf_delta_ms", 250.0))
    max_pose_extrapolation_ms = float(
        upload.get("max_pose_extrapolation_ms", 110.0)
    )
    tracking_group_offset_tolerance_ms = float(
        rosbag.get("tracking_group_offset_tolerance_ms", 1.0)
    )
    if workers < 1 or workers > 32:
        raise ValueError("upload.upload_workers must be between 1 and 32")
    if asset_requests_per_second <= 0.0 or asset_requests_per_second > 20.0:
        raise ValueError("upload.asset_requests_per_second must be > 0 and <= 20")
    if retries < 1:
        raise ValueError("upload.retries must be >= 1")
    if max_tf_delta_ms < 0:
        raise ValueError("upload.max_tf_delta_ms must be >= 0")
    if upload.get("deskew_lidar") is not True:
        raise ValueError(
            "upload.deskew_lidar must be true so LiDAR points align with world cuboids"
        )
    if max_pose_extrapolation_ms < 0.0 or max_pose_extrapolation_ms > 200.0:
        raise ValueError(
            "upload.max_pose_extrapolation_ms must be between 0 and 200"
        )
    if tracking_group_offset_tolerance_ms <= 0:
        raise ValueError("rosbag.tracking_group_offset_tolerance_ms must be > 0")

    return Settings(
        config_path=path,
        api_key_file=_resolve_project_path(segments_ai.get("api_key_file"), "segments_ai.api_key_file"),
        organization=organization,
        dataset=dataset,
        dataset_id=f"{organization}/{dataset}",
        labelset=_text(segments_ai.get("labelset", "ground-truth"), "segments_ai.labelset"),
        create_dataset=bool(segments_ai.get("create_dataset", True)),
        dataset_description=str(segments_ai.get("dataset_description", "")),
        task_type=task_type,
        format_version=format_version,
        enable_3d_cuboid_rotation=True,
        bag_root=_resolve_project_path(rosbag.get("root"), "rosbag.root"),
        bag_glob=_text(rosbag.get("bag_glob"), "rosbag.bag_glob"),
        association_topic=_text(rosbag.get("association_topic"), "rosbag.association_topic"),
        tracking_topic=_text(rosbag.get("tracking_boxes_topic"), "rosbag.tracking_boxes_topic"),
        tracking_group_offset_tolerance_ns=int(tracking_group_offset_tolerance_ms * 1_000_000),
        tf_topics=tf_topics,
        world_frame=normalize_frame_id(_text(rosbag.get("world_frame"), "rosbag.world_frame")),
        body_frame=normalize_frame_id(_text(rosbag.get("body_frame"), "rosbag.body_frame")),
        lidars=lidars,
        cameras=cameras,
        categories=tuple(categories),
        class_map=class_map,
        include_bounds=bool(upload.get("include_bounds", True)),
        upload_labels=bool(upload.get("upload_labels", True)),
        label_status=label_status,
        upload_tf_sidecar=True,
        max_tf_delta_ns=int(max_tf_delta_ms * 1_000_000),
        max_pose_extrapolation_ns=int(max_pose_extrapolation_ms * 1_000_000),
        upload_workers=workers,
        asset_requests_per_second=asset_requests_per_second,
        retries=retries,
        state_dir=_resolve_project_path(upload.get("state_dir"), "upload.state_dir"),
        work_dir=_resolve_project_path(upload.get("work_dir"), "upload.work_dir"),
        keep_staging=bool(upload.get("keep_staging", False)),
    )


def read_api_key(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Segments.ai API-key file does not exist: {path}")
    if path.stat().st_mode & 0o077:
        raise PermissionError(f"Segments.ai API-key file must not be group/world accessible: {path}")
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) != 1 or not lines[0].strip() or lines[0] != lines[0].strip():
        raise ValueError(f"Segments.ai API-key file must contain exactly one non-empty, unquoted line: {path}")
    return lines[0]


def discover_bags(settings: Settings) -> list[tuple[str, Path, Path]]:
    if not settings.bag_root.is_dir():
        raise FileNotFoundError(f"bag root does not exist: {settings.bag_root}")
    bag_dirs = sorted(item.resolve() for item in settings.bag_root.glob(settings.bag_glob) if item.is_dir())
    if not bag_dirs:
        raise RuntimeError(f"no bag directories match {settings.bag_root / settings.bag_glob}")
    discovered: list[tuple[str, Path, Path]] = []
    for bag_dir in bag_dirs:
        mcaps = sorted(bag_dir.glob("*.mcap"))
        if len(mcaps) != 1:
            raise RuntimeError(f"expected exactly one MCAP in {bag_dir}, found {len(mcaps)}")
        discovered.append((bag_dir.name, bag_dir, mcaps[0].resolve()))
    if len({item[0] for item in discovered}) != len(discovered):
        raise RuntimeError("bag directory names are not unique")
    return discovered


def _reader(path: Path) -> rosbag2_py.SequentialReader:
    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(path), storage_id="mcap"),
        rosbag2_py.ConverterOptions(input_serialization_format="cdr", output_serialization_format="cdr"),
    )
    return reader


def topic_types(path: Path) -> dict[str, str]:
    reader = _reader(path)
    result = {item.name: item.type for item in reader.get_all_topics_and_types()}
    del reader
    return result


def validate_topics(settings: Settings, mcap: Path) -> dict[str, str]:
    actual = topic_types(mcap)
    expected = {
        settings.association_topic: EXPECTED_GROUP_TYPE,
        settings.tracking_topic: EXPECTED_TRACK_TYPE,
        **{item.topic: EXPECTED_LIDAR_TYPE for item in settings.lidars},
        **{item.topic: EXPECTED_CAMERA_TYPE for item in settings.cameras},
        **{item: EXPECTED_TF_TYPE for item in settings.tf_topics},
    }
    missing = sorted(set(expected) - set(actual))
    if missing:
        raise RuntimeError(f"required topics are missing from {mcap}: {missing}")
    wrong = [(topic, expected[topic], actual[topic]) for topic in expected if expected[topic] != actual[topic]]
    if wrong:
        details = ", ".join(f"{topic}: expected {wanted}, got {got}" for topic, wanted, got in wrong)
        raise RuntimeError(f"topic type mismatch in {mcap}: {details}")
    return actual


def stamp_ns(value: Any, fallback: int = 0) -> int:
    if value is None:
        return int(fallback)
    sec = int(getattr(value, "sec", 0))
    nanosec = int(getattr(value, "nanosec", 0))
    result = sec * 1_000_000_000 + nanosec
    return result if result else int(fallback)


def message_stamp_ns(message: Any, fallback: int) -> int:
    return stamp_ns(getattr(getattr(message, "header", None), "stamp", None), fallback)


def read_association_groups(settings: Settings, mcap: Path, types: dict[str, str]) -> list[GroupFrame]:
    reader = _reader(mcap)
    group_type = get_message(types[settings.association_topic])
    lidar_topics = {item.topic for item in settings.lidars}
    camera_topics = {
        item.association_source_topic for item in settings.cameras
        if item.association_source_topic is not None
    }
    groups: list[GroupFrame] = []
    while reader.has_next():
        topic, data, record_ns = reader.read_next()
        if topic != settings.association_topic:
            continue
        message = deserialize_message(data, group_type)
        entries = [message.reference_lidar, *message.associated_lidars]
        by_topic = {str(entry.topic): entry for entry in entries}
        missing = sorted(lidar_topics - set(by_topic))
        if missing:
            raise RuntimeError(f"association group {message.id} omits LiDAR topics: {missing}")
        cameras_by_topic = {str(entry.topic): entry for entry in message.cameras}
        missing_cameras = sorted(camera_topics - set(cameras_by_topic))
        if missing_cameras:
            raise RuntimeError(
                f"association group {message.id} omits camera topics: {missing_cameras}"
            )
        groups.append(
            GroupFrame(
                group_id=int(message.id),
                timestamp_ns=message_stamp_ns(message, int(record_ns)),
                lidar_source_indices={topic: int(by_topic[topic].source_topic_index) for topic in lidar_topics},
                lidar_timestamps_ns={topic: stamp_ns(by_topic[topic].stamp) for topic in lidar_topics},
                camera_timestamps_ns={
                    topic: stamp_ns(cameras_by_topic[topic].stamp)
                    for topic in camera_topics
                },
            )
        )
    del reader
    if not groups:
        raise RuntimeError(f"no association groups found on {settings.association_topic}")
    expected_ids = list(range(len(groups)))
    actual_ids = [item.group_id for item in groups]
    if actual_ids != expected_ids:
        raise RuntimeError(
            "association groups must be in physical order with contiguous IDs starting at zero; "
            f"got first/last IDs {actual_ids[0]}/{actual_ids[-1]}"
        )
    return groups


POINT_FIELD_DTYPES = {
    1: "i1",
    2: "u1",
    3: "i2",
    4: "u2",
    5: "i4",
    6: "u4",
    7: "f4",
    8: "f8",
}


def pointcloud2_to_xyzi(message: Any) -> np.ndarray:
    fields = {str(item.name): item for item in message.fields}
    missing = sorted({"x", "y", "z"} - set(fields))
    if missing:
        raise ValueError(f"PointCloud2 is missing fields {missing}")
    height = int(message.height)
    width = int(message.width)
    point_step = int(message.point_step)
    row_step = int(message.row_step)
    if height < 1 or width < 0 or point_step < 1 or row_step < width * point_step:
        raise ValueError("PointCloud2 has invalid dimensions/strides")
    buffer = memoryview(message.data)
    required_bytes = (height - 1) * row_step + width * point_step
    if len(buffer) < required_bytes:
        raise ValueError("PointCloud2 data is shorter than its dimensions require")
    endian = ">" if bool(message.is_bigendian) else "<"

    def values(name: str) -> np.ndarray:
        field = fields[name]
        datatype = POINT_FIELD_DTYPES.get(int(field.datatype))
        if datatype is None or int(field.count) != 1:
            raise ValueError(f"unsupported PointCloud2 field {name} datatype/count")
        return np.ndarray(
            shape=(height, width),
            dtype=np.dtype(endian + datatype),
            buffer=buffer,
            offset=int(field.offset),
            strides=(row_step, point_step),
        ).reshape(-1)

    x = values("x")
    y = values("y")
    z = values("z")
    intensity = values("intensity") if "intensity" in fields else np.zeros(x.shape, dtype=np.float32)
    finite = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    result = np.empty((int(np.count_nonzero(finite)), 4), dtype="<f4")
    result[:, 0] = x[finite]
    result[:, 1] = y[finite]
    result[:, 2] = z[finite]
    result[:, 3] = intensity[finite]
    return result


def cloud_bounds(points: np.ndarray) -> dict[str, float]:
    if not len(points):
        return {}
    minimum = np.min(points[:, :3], axis=0)
    maximum = np.max(points[:, :3], axis=0)
    return {
        "min_x": float(minimum[0]),
        "max_x": float(maximum[0]),
        "min_y": float(minimum[1]),
        "max_y": float(maximum[1]),
        "min_z": float(minimum[2]),
        "max_z": float(maximum[2]),
    }


def rigid_ego_pose(transform: RigidTransform) -> dict[str, Any]:
    """Serialize the exact reference transform used by LiDAR deskewing."""
    qx, qy, qz, qw = transform.quaternion_xyzw
    x, y, z = transform.translation
    return {
        "position": {"x": float(x), "y": float(y), "z": float(z)},
        "heading": {
            "qx": float(qx),
            "qy": float(qy),
            "qz": float(qz),
            "qw": float(qw),
        },
    }


def marker_annotations(
    message: Any,
    frame_index: int,
    world_frame: str,
    class_map: dict[str, int],
) -> list[dict[str, Any]]:
    annotations: list[dict[str, Any]] = []
    seen_tracks: set[int] = set()
    for marker in message.markers:
        if int(marker.action) in (int(Marker.DELETE), int(Marker.DELETEALL)):
            continue
        if int(marker.type) != int(Marker.CUBE):
            continue
        match = TRACK_NAMESPACE.fullmatch(str(marker.ns))
        if match is None:
            continue
        class_name = match.group(1)
        if class_name not in class_map:
            raise RuntimeError(f"unconfigured tracking class {class_name!r} in frame {frame_index}")
        marker_frame = normalize_frame_id(str(marker.header.frame_id))
        if marker_frame != world_frame:
            raise RuntimeError(
                f"tracking cuboid frame {marker_frame!r} is not configured world frame {world_frame!r}"
            )
        marker_id = int(marker.id)
        if marker_id < 0 or marker_id % 3 != 0:
            raise RuntimeError(f"unexpected fill-marker ID {marker_id} in frame {frame_index}")
        track_id = marker_id // 3 + 1
        if track_id in seen_tracks:
            raise RuntimeError(f"duplicate tracking cuboid for track {track_id} in frame {frame_index}")
        seen_tracks.add(track_id)
        dimensions = (float(marker.scale.x), float(marker.scale.y), float(marker.scale.z))
        if not all(math.isfinite(item) and item > 0.0 for item in dimensions):
            raise RuntimeError(f"invalid dimensions for track {track_id} in frame {frame_index}")
        position = (float(marker.pose.position.x), float(marker.pose.position.y), float(marker.pose.position.z))
        if not all(math.isfinite(item) for item in position):
            raise RuntimeError(f"invalid position for track {track_id} in frame {frame_index}")
        qx, qy, qz, qw = q_normalize((
            float(marker.pose.orientation.x),
            float(marker.pose.orientation.y),
            float(marker.pose.orientation.z),
            float(marker.pose.orientation.w),
        ))
        annotations.append(
            {
                "id": track_id,
                "track_id": track_id,
                "category_id": class_map[class_name],
                "type": "cuboid",
                "position": {"x": position[0], "y": position[1], "z": position[2]},
                "dimensions": {"x": dimensions[0], "y": dimensions[1], "z": dimensions[2]},
                "yaw": float(normalize_yaw(yaw_from_quaternion(qx, qy, qz, qw))),
                "rotation": {"qx": qx, "qy": qy, "qz": qz, "qw": qw},
                "is_keyframe": True,
                "index": frame_index,
            }
        )
    return annotations


def tf_records(message: Any, topic: str, bag_timestamp_ns: int) -> Iterable[dict[str, Any]]:
    is_static = topic == "/tf_static"
    for transform in message.transforms:
        translation = transform.transform.translation
        rotation = transform.transform.rotation
        yield {
            "topic": topic,
            "static": is_static,
            "bag_timestamp_ns": int(bag_timestamp_ns),
            "header_timestamp_ns": stamp_ns(transform.header.stamp, bag_timestamp_ns),
            "parent_frame": normalize_frame_id(str(transform.header.frame_id)),
            "child_frame": normalize_frame_id(str(transform.child_frame_id)),
            "translation": {
                "x": float(translation.x),
                "y": float(translation.y),
                "z": float(translation.z),
            },
            "rotation": {
                "qx": float(rotation.x),
                "qy": float(rotation.y),
                "qz": float(rotation.z),
                "qw": float(rotation.w),
            },
        }


def read_deskew_geometry(
    settings: Settings,
    mcap: Path,
    types: dict[str, str],
) -> tuple[PoseTrajectory, TfBuffer]:
    """Load the complete FastLIO trajectory and static LiDAR extrinsics."""
    tf_buffer = TfBuffer()
    tf_types = {topic: get_message(types[topic]) for topic in settings.tf_topics}
    poses: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    reader = _reader(mcap)
    try:
        while reader.has_next():
            topic, data, record_ns = reader.read_next()
            if topic not in tf_types:
                continue
            message = deserialize_message(data, tf_types[topic])
            tf_buffer.add_message(topic, message, int(record_ns))
            if topic != "/tf":
                continue
            for stamped in message.transforms:
                if (
                    normalize_frame_id(str(stamped.header.frame_id))
                    != settings.world_frame
                    or normalize_frame_id(str(stamped.child_frame_id))
                    != settings.body_frame
                ):
                    continue
                timestamp_ns = stamp_ns(stamped.header.stamp, int(record_ns))
                translation = stamped.transform.translation
                rotation = stamped.transform.rotation
                position = np.asarray(
                    (translation.x, translation.y, translation.z), dtype=np.float64
                )
                quaternion = np.asarray(
                    q_normalize(
                        (
                            float(rotation.x),
                            float(rotation.y),
                            float(rotation.z),
                            float(rotation.w),
                        )
                    ),
                    dtype=np.float64,
                )
                if not np.isfinite(position).all() or not np.isfinite(quaternion).all():
                    raise RuntimeError(
                        f"non-finite FastLIO pose at {timestamp_ns}"
                    )
                existing = poses.get(timestamp_ns)
                if existing is not None and (
                    not np.allclose(existing[0], position, atol=1e-9, rtol=0.0)
                    or not np.allclose(
                        abs(float(existing[1] @ quaternion)),
                        1.0,
                        atol=1e-9,
                        rtol=0.0,
                    )
                ):
                    raise RuntimeError(
                        f"inconsistent FastLIO pose at {timestamp_ns}"
                    )
                poses.setdefault(timestamp_ns, (position, quaternion))
    finally:
        del reader

    ordered = sorted(poses.items())
    if len(ordered) < 2:
        raise RuntimeError(
            f"fewer than two {settings.world_frame}->{settings.body_frame} "
            f"FastLIO poses were found in {mcap}"
        )
    timestamps = np.asarray([timestamp for timestamp, _pose in ordered], dtype=np.int64)
    translations = np.asarray([pose[0] for _timestamp, pose in ordered])
    quaternions = np.asarray([pose[1] for _timestamp, pose in ordered])
    for index in range(1, len(quaternions)):
        if float(quaternions[index - 1] @ quaternions[index]) < 0.0:
            quaternions[index] *= -1.0
    tf_buffer.sort()
    return PoseTrajectory(timestamps, translations, quaternions), tf_buffer


def export_bag(
    settings: Settings,
    sample_name: str,
    bag_dir: Path,
    mcap: Path,
    staging: Path,
    write_assets: bool,
) -> BagExport:
    types = validate_topics(settings, mcap)
    print("  Reading association groups...", flush=True)
    groups = read_association_groups(settings, mcap, types)
    group_count = len(groups)
    print("  Loading FastLIO trajectory for per-point LiDAR deskew...", flush=True)
    trajectory, geometry_tf_buffer = read_deskew_geometry(settings, mcap, types)

    selected: dict[str, dict[int, list[int]]] = {}
    for sensor in settings.lidars:
        by_index: dict[int, list[int]] = defaultdict(list)
        for group_index, group in enumerate(groups):
            by_index[group.lidar_source_indices[sensor.topic]].append(group_index)
        selected[sensor.topic] = dict(by_index)

    lidar_frames: dict[str, list[AssetFrame | None]] = {
        sensor.name: [None] * group_count for sensor in settings.lidars
    }
    camera_frames: dict[str, list[AssetFrame | None]] = {
        sensor.name: [None] * group_count for sensor in settings.cameras
    }
    tracking_frames: list[list[dict[str, Any]] | None] = [None] * group_count
    tracking_timestamps_ns: list[int | None] = [None] * group_count
    lidar_by_topic = {item.topic: item for item in settings.lidars}
    camera_by_topic = {item.topic: item for item in settings.cameras}
    relevant_topics = (
        set(lidar_by_topic)
        | set(camera_by_topic)
        | {settings.tracking_topic}
        | set(settings.tf_topics)
    )
    message_types = {topic: get_message(types[topic]) for topic in relevant_topics}
    lidar_occurrence: Counter[str] = Counter()
    camera_occurrence: Counter[str] = Counter()
    track_occurrence = 0
    body_from_sensor_by_frame: dict[str, RigidTransform] = {}
    lidar_input_point_counts: Counter[str] = Counter()
    lidar_output_point_counts: Counter[str] = Counter()
    lidar_nonfinite_point_counts: Counter[str] = Counter()
    lidar_extrapolated_point_counts: Counter[str] = Counter()
    lidar_scan_spans: dict[str, list[int]] = {}
    tf_buffer = TfBuffer()
    tf_message_counts: Counter[str] = Counter()
    tf_transform_count = 0
    tf_edges: set[str] = set()
    class_counts: Counter[str] = Counter()
    track_classes: dict[int, str] = {}
    record_count = 0

    if write_assets:
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True)
        tf_sidecar = staging / "all_tf_transforms.jsonl.gz"
        tf_stream: BinaryIO | None = gzip.open(tf_sidecar, "wb", compresslevel=6)
    else:
        tf_sidecar = None
        tf_stream = None

    print("  Exporting selected sensors, tracks, and TF records...", flush=True)
    reader = _reader(mcap)
    try:
        while reader.has_next():
            topic, data, record_ns = reader.read_next()
            record_count += 1
            if record_count % 5000 == 0:
                print(f"    Scanned {record_count} source messages", flush=True)
            if topic not in relevant_topics:
                continue

            if topic in lidar_by_topic:
                source_index = lidar_occurrence[topic]
                lidar_occurrence[topic] += 1
                group_indices = selected[topic].get(source_index)
                if not group_indices:
                    continue
                message = deserialize_message(data, message_types[topic])
                sensor = lidar_by_topic[topic]
                frame_id = normalize_frame_id(str(message.header.frame_id))
                if not frame_id:
                    raise RuntimeError(f"empty PointCloud2 frame_id on {topic} source index {source_index}")
                actual_stamp = message_stamp_ns(message, int(record_ns))
                asset_key = (
                    f"lidar/{sensor.name}/{LIDAR_DESKEW_METHOD}/"
                    f"source_{source_index:06d}.pcd"
                )
                path = staging / asset_key if write_assets else None
                body_from_sensor = body_from_sensor_by_frame.get(frame_id)
                if body_from_sensor is None:
                    static_pose = geometry_tf_buffer.lookup_pose(
                        settings.body_frame,
                        frame_id,
                        actual_stamp,
                        settings.max_tf_delta_ns,
                    )
                    if static_pose is None or not static_pose.is_static:
                        raise RuntimeError(
                            f"cannot resolve a static {settings.body_frame}->{frame_id} "
                            f"extrinsic for {sensor.name}"
                        )
                    body_from_sensor = RigidTransform(
                        translation=np.asarray(static_pose.translation, dtype=np.float64),
                        quaternion_xyzw=np.asarray(static_pose.rotation, dtype=np.float64),
                    )
                    body_from_sensor_by_frame[frame_id] = body_from_sensor
                deskewed = deskew_pointcloud_to_reference(
                    message,
                    body_from_sensor,
                    trajectory,
                    reference_stamp_ns=actual_stamp,
                    max_extrapolation_ns=settings.max_pose_extrapolation_ns,
                )
                points = deskewed.points_xyzi
                if not len(points):
                    raise RuntimeError(
                        f"empty deskewed PointCloud2 on {topic} source index {source_index}"
                    )
                bounds = cloud_bounds(points)
                lidar_input_point_counts[sensor.name] += deskewed.input_point_count
                lidar_output_point_counts[sensor.name] += len(points)
                lidar_nonfinite_point_counts[sensor.name] += deskewed.nonfinite_point_count
                lidar_extrapolated_point_counts[sensor.name] += (
                    deskewed.extrapolated_point_count
                )
                span_limits = lidar_scan_spans.setdefault(
                    sensor.name, [deskewed.scan_span_ns, deskewed.scan_span_ns]
                )
                span_limits[0] = min(span_limits[0], deskewed.scan_span_ns)
                span_limits[1] = max(span_limits[1], deskewed.scan_span_ns)
                if write_assets:
                    assert path is not None
                    path.parent.mkdir(parents=True, exist_ok=True)
                    points.astype("<f4", copy=False).tofile(path)
                ego_pose = rigid_ego_pose(deskewed.world_from_reference)
                for group_index in group_indices:
                    expected_stamp = groups[group_index].lidar_timestamps_ns[topic]
                    if expected_stamp and actual_stamp != expected_stamp:
                        raise RuntimeError(
                            f"association stamp mismatch for {topic} group {group_index}: "
                            f"entry={expected_stamp}, message={actual_stamp}"
                        )
                    lidar_frames[sensor.name][group_index] = AssetFrame(
                        group_index=group_index,
                        timestamp_ns=actual_stamp,
                        frame_id=frame_id,
                        asset_key=asset_key,
                        file_path=path,
                        bounds=bounds,
                        ego_pose=ego_pose,
                    )
                continue

            if topic in camera_by_topic:
                frame_index = camera_occurrence[topic]
                camera_occurrence[topic] += 1
                if frame_index >= group_count:
                    raise RuntimeError(f"extra camera frame on {topic}: index {frame_index}")
                message = deserialize_message(data, message_types[topic])
                image_format = str(message.format).lower()
                if "jpeg" not in image_format and "jpg" not in image_format:
                    raise RuntimeError(f"camera topic {topic} is not JPEG: format={message.format!r}")
                sensor = camera_by_topic[topic]
                source_topic = sensor.association_source_topic
                assert source_topic is not None
                actual_stamp = message_stamp_ns(message, int(record_ns))
                expected_stamp = groups[frame_index].camera_timestamps_ns[source_topic]
                if expected_stamp and actual_stamp != expected_stamp:
                    raise RuntimeError(
                        f"association stamp mismatch for camera {topic} group {frame_index}: "
                        f"source {source_topic} entry={expected_stamp}, rendered image={actual_stamp}"
                    )
                asset_key = f"camera/{sensor.name}/frame_{frame_index:06d}.jpg"
                path = staging / asset_key if write_assets else None
                if write_assets:
                    assert path is not None
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(bytes(message.data))
                camera_frames[sensor.name][frame_index] = AssetFrame(
                    group_index=frame_index,
                    timestamp_ns=actual_stamp,
                    frame_id=normalize_frame_id(str(message.header.frame_id)),
                    asset_key=asset_key,
                    file_path=path,
                )
                continue

            if topic == settings.tracking_topic:
                frame_index = track_occurrence
                track_occurrence += 1
                if frame_index >= group_count:
                    raise RuntimeError(f"extra tracking MarkerArray frame: index {frame_index}")
                message = deserialize_message(data, message_types[topic])
                marker_stamps = {
                    stamp_ns(marker.header.stamp)
                    for marker in message.markers
                    if stamp_ns(marker.header.stamp)
                }
                if len(marker_stamps) != 1:
                    raise RuntimeError(
                        f"tracking MarkerArray frame {frame_index} must contain exactly one "
                        f"nonzero marker timestamp; found {sorted(marker_stamps)}"
                    )
                tracking_timestamps_ns[frame_index] = marker_stamps.pop()
                annotations = marker_annotations(message, frame_index, settings.world_frame, settings.class_map)
                for annotation in annotations:
                    track_id = int(annotation["track_id"])
                    category_id = int(annotation["category_id"])
                    class_name = next(name for name, value in settings.class_map.items() if value == category_id)
                    previous = track_classes.setdefault(track_id, class_name)
                    if previous != class_name:
                        raise RuntimeError(
                            f"track {track_id} changes class from {previous} to {class_name} at frame {frame_index}"
                        )
                    class_counts[class_name] += 1
                tracking_frames[frame_index] = annotations
                continue

            if topic in settings.tf_topics:
                message = deserialize_message(data, message_types[topic])
                tf_buffer.add_message(topic, message, int(record_ns))
                tf_message_counts[topic] += 1
                for record in tf_records(message, topic, int(record_ns)):
                    tf_transform_count += 1
                    tf_edges.add(f"{record['parent_frame']}->{record['child_frame']}")
                    if tf_stream is not None:
                        tf_stream.write((json.dumps(record, separators=(",", ":")) + "\n").encode("utf-8"))
    finally:
        del reader
        if tf_stream is not None:
            tf_stream.close()

    for sensor in settings.lidars:
        if lidar_occurrence[sensor.topic] <= max(selected[sensor.topic]):
            raise RuntimeError(
                f"association selects missing source index {max(selected[sensor.topic])} on {sensor.topic}; "
                f"topic has {lidar_occurrence[sensor.topic]} records"
            )
        if any(item is None for item in lidar_frames[sensor.name]):
            raise RuntimeError(f"failed to resolve every association group for LiDAR {sensor.name}")
    for sensor in settings.cameras:
        if camera_occurrence[sensor.topic] != group_count:
            raise RuntimeError(
                f"camera {sensor.name} has {camera_occurrence[sensor.topic]} frames, expected {group_count}"
            )
        if any(item is None for item in camera_frames[sensor.name]):
            raise RuntimeError(f"camera {sensor.name} has unresolved frames")
    if track_occurrence != group_count or any(item is None for item in tracking_frames):
        raise RuntimeError(f"tracking topic has {track_occurrence} frames, expected {group_count}")
    if any(item is None for item in tracking_timestamps_ns):
        raise RuntimeError("one or more tracking frames have no validated timestamp")
    resolved_tracking_timestamps = [int(item) for item in tracking_timestamps_ns if item is not None]
    if any(
        current <= previous
        for previous, current in zip(resolved_tracking_timestamps, resolved_tracking_timestamps[1:])
    ):
        raise RuntimeError("tracking frame timestamps are not strictly increasing")
    tracking_offsets = [
        tracking_stamp - group.timestamp_ns
        for tracking_stamp, group in zip(resolved_tracking_timestamps, groups)
    ]
    tracking_group_offset_ns = int(statistics.median(tracking_offsets))
    maximum_offset_deviation_ns = max(
        abs(offset - tracking_group_offset_ns) for offset in tracking_offsets
    )
    if maximum_offset_deviation_ns > settings.tracking_group_offset_tolerance_ns:
        raise RuntimeError(
            "tracking frames are not aligned with association-group order: "
            f"median offset={tracking_group_offset_ns} ns, "
            f"maximum deviation={maximum_offset_deviation_ns} ns, "
            f"tolerance={settings.tracking_group_offset_tolerance_ns} ns"
        )
    if any(tf_message_counts[topic] == 0 for topic in settings.tf_topics):
        raise RuntimeError(f"one or more TF topics contain no records: {dict(tf_message_counts)}")

    for sensor in settings.lidars:
        for frame in lidar_frames[sensor.name]:
            assert frame is not None
            if frame.ego_pose is None:
                raise RuntimeError(
                    f"deskewed {sensor.name} group {frame.group_index} has no ego pose"
                )
            frame.url = None

    print(f"    Scanned {record_count} source messages", flush=True)
    return BagExport(
        sample_name=sample_name,
        bag_dir=bag_dir,
        mcap=mcap,
        groups=groups,
        lidar_frames={name: [item for item in frames if item is not None] for name, frames in lidar_frames.items()},
        camera_frames={name: [item for item in frames if item is not None] for name, frames in camera_frames.items()},
        tracking_frames=[item for item in tracking_frames if item is not None],
        tf_sidecar=tf_sidecar,
        tf_message_counts=dict(tf_message_counts),
        tf_transform_count=tf_transform_count,
        tf_edges=sorted(tf_edges),
        class_counts=dict(sorted(class_counts.items())),
        unique_track_count=len(track_classes),
        tracking_group_offset_ns=tracking_group_offset_ns,
        lidar_input_point_counts=dict(lidar_input_point_counts),
        lidar_output_point_counts=dict(lidar_output_point_counts),
        lidar_nonfinite_point_counts=dict(lidar_nonfinite_point_counts),
        lidar_extrapolated_point_counts=dict(lidar_extrapolated_point_counts),
        lidar_scan_span_ns={
            name: {"minimum": limits[0], "maximum": limits[1]}
            for name, limits in sorted(lidar_scan_spans.items())
        },
    )


def summarize_export(settings: Settings, result: BagExport) -> None:
    print(f"  Association groups: {len(result.groups)}")
    for sensor in settings.lidars:
        unique_sources = len({item.asset_key for item in result.lidar_frames[sensor.name]})
        span = result.lidar_scan_span_ns[sensor.name]
        print(
            f"  LiDAR {sensor.name}: {len(result.lidar_frames[sensor.name])} "
            f"group frames ({unique_sources} source records), "
            f"{result.lidar_output_point_counts[sensor.name]} deskewed points, "
            f"scan span {span['minimum'] / 1_000_000:.3f}.."
            f"{span['maximum'] / 1_000_000:.3f} ms, "
            f"{result.lidar_extrapolated_point_counts[sensor.name]} extrapolated"
        )
    for sensor in settings.cameras:
        print(f"  Camera {sensor.name}: {len(result.camera_frames[sensor.name])} JPEG frames")
    annotation_count = sum(len(frame) for frame in result.tracking_frames)
    print(f"  Tracking: {len(result.tracking_frames)} frames, {annotation_count} cuboids, {result.unique_track_count} tracks")
    print(f"  Tracking/group timestamp offset: {result.tracking_group_offset_ns / 1_000_000:.3f} ms")
    print(f"  Tracking classes: {result.class_counts}")
    print(f"  TF: {result.tf_message_counts} messages, {result.tf_transform_count} transforms, {len(result.tf_edges)} edges")


def apply_asset_urls(result: BagExport, urls: dict[str, str]) -> None:
    for frames in [*result.lidar_frames.values(), *result.camera_frames.values()]:
        for frame in frames:
            if frame.asset_key not in urls:
                raise RuntimeError(f"no uploaded URL for {frame.asset_key}")
            frame.url = urls[frame.asset_key]


def sample_attributes(settings: Settings, result: BagExport, placeholders: bool = False) -> dict[str, Any]:
    sensors: list[dict[str, Any]] = []
    for sensor in settings.lidars:
        frames = []
        for item in result.lidar_frames[sensor.name]:
            url = item.url or (f"https://example.invalid/{item.asset_key}" if placeholders else None)
            if not url:
                raise RuntimeError(f"LiDAR frame has no URL: {item.asset_key}")
            frame: dict[str, Any] = {
                "pcd": {"url": url, "type": "binary-xyzi"},
                "name": f"group_{item.group_index:06d}",
                "timestamp": str(item.timestamp_ns),
                "ego_pose": item.ego_pose,
            }
            if settings.include_bounds and item.bounds:
                frame["bounds"] = item.bounds
            frames.append(frame)
        sensors.append(
            {
                "name": sensor.name,
                "task_type": "pointcloud-cuboid-sequence",
                "attributes": {"frames": frames},
            }
        )
    for sensor in settings.cameras:
        frames = []
        for item in result.camera_frames[sensor.name]:
            url = item.url or (f"https://example.invalid/{item.asset_key}" if placeholders else None)
            if not url:
                raise RuntimeError(f"camera frame has no URL: {item.asset_key}")
            frames.append(
                {
                    "image": {"url": url},
                    "name": f"group_{item.group_index:06d}",
                    "timestamp": str(item.timestamp_ns),
                }
            )
        sensors.append(
            {
                "name": sensor.name,
                "task_type": "image-vector-sequence",
                "attributes": {"frames": frames},
            }
        )
    return {"sensors": sensors}


def label_attributes(settings: Settings, result: BagExport) -> dict[str, Any]:
    sensors: list[dict[str, Any]] = []
    cuboid_frames = [
        {"annotations": annotations, "timestamp": str(result.groups[index].timestamp_ns)}
        for index, annotations in enumerate(result.tracking_frames)
    ]
    for sensor in settings.lidars:
        sensors.append(
            {
                "name": sensor.name,
                "task_type": "pointcloud-cuboid-sequence",
                "attributes": {"format_version": settings.format_version, "frames": cuboid_frames},
            }
        )
    for sensor in settings.cameras:
        frames = [
            {"annotations": [], "timestamp": str(item.timestamp_ns)}
            for item in result.camera_frames[sensor.name]
        ]
        sensors.append(
            {
                "name": sensor.name,
                "task_type": "image-vector-sequence",
                "attributes": {"format_version": settings.format_version, "frames": frames},
            }
        )
    return {"sensors": sensors}


def validate_sdk_payloads(sample: dict[str, Any], label: dict[str, Any]) -> None:
    from pydantic import TypeAdapter
    from segments.typing import LabelAttributes, SampleAttributes

    TypeAdapter(SampleAttributes).validate_python(sample)
    TypeAdapter(LabelAttributes).validate_python(label)


def plain(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if hasattr(value, "value"):
        return value.value
    return value


def status_text(value: Any) -> str:
    return str(plain(value)).replace("LabelStatus.", "").lower()


def make_client(api_key: str) -> Any:
    from segments import SegmentsClient

    return SegmentsClient(api_key)


def dataset_categories(dataset: Any) -> dict[str, int]:
    task_attributes = plain(getattr(dataset, "task_attributes", None)) or {}
    return {str(item["name"]): int(item["id"]) for item in task_attributes.get("categories", [])}


def dataset_category_contract(dataset: Any) -> dict[str, dict[str, Any]]:
    task_attributes = plain(getattr(dataset, "task_attributes", None)) or {}
    return {
        str(item["name"]): {
            "id": int(item["id"]),
            "color": list(item.get("color") or []),
            "has_instances": bool(item.get("has_instances")),
        }
        for item in task_attributes.get("categories", [])
    }


def ensure_dataset(settings: Settings, client: Any, allow_create: bool = True) -> Any:
    from segments.exceptions import AlreadyExistsError, NotFoundError

    try:
        dataset = client.get_dataset(settings.dataset_id)
        print(f"Using existing Segments.ai dataset: {settings.dataset_id}")
    except NotFoundError:
        if not allow_create or not settings.create_dataset:
            raise RuntimeError(f"Segments.ai dataset does not exist: {settings.dataset_id}")
        print(f"Creating Segments.ai dataset: {settings.dataset_id}")
        try:
            dataset = client.add_dataset(
                name=settings.dataset,
                description=settings.dataset_description,
                task_type=settings.task_type,
                task_attributes={
                    "format_version": settings.format_version,
                    "categories": list(settings.categories),
                },
                organization=settings.organization,
                enable_interpolation=True,
                enable_same_dimensions_track_constraint=False,
                enable_3d_cuboid_rotation=True,
            )
        except AlreadyExistsError:
            dataset = client.get_dataset(settings.dataset_id)

    task_type = str(plain(getattr(dataset, "task_type", "")))
    if task_type != settings.task_type:
        raise RuntimeError(f"dataset task type is {task_type!r}, expected {settings.task_type!r}")
    if dataset_categories(dataset) != settings.class_map:
        raise RuntimeError(
            f"dataset taxonomy differs from config: remote={dataset_categories(dataset)}, local={settings.class_map}"
        )
    expected_contract = {
        str(item["name"]): {
            "id": int(item["id"]),
            "color": list(item["color"]),
            "has_instances": True,
        }
        for item in settings.categories
    }
    if dataset_category_contract(dataset) != expected_contract:
        raise RuntimeError("dataset category colors or instance semantics differ from config")
    if getattr(dataset, "enable_3d_cuboid_rotation", None) is not True:
        raise RuntimeError("dataset does not have full 3D cuboid rotation enabled")
    return dataset


def exact_remote_sample(client: Any, dataset_id: str, name: str) -> Any | None:
    exact = [item for item in client.get_samples(dataset_id, name=name) if item.name == name]
    if len(exact) > 1:
        raise RuntimeError(f"Segments.ai contains duplicate exact sample names: {name}")
    return exact[0] if exact else None


def sample_is_verified_prelabel(client: Any, settings: Settings, sample: Any) -> bool:
    from segments.exceptions import NotFoundError

    try:
        label = client.get_label(sample.uuid, settings.labelset)
    except NotFoundError:
        return False
    if status_text(label.label_status) != settings.label_status:
        raise RuntimeError(
            f"sample {sample.name} already has label status {status_text(label.label_status)!r}; "
            "refusing to overwrite it"
        )
    expected_names = [item.name for item in (*settings.lidars, *settings.cameras)]
    expected_tasks = ["pointcloud-cuboid-sequence"] * len(settings.lidars) + ["image-vector-sequence"] * len(settings.cameras)
    sample_attributes_remote = plain(sample.attributes) or {}
    if not sample_attributes_remote.get("sensors"):
        sample = client.get_sample(sample.uuid)
        sample_attributes_remote = plain(sample.attributes) or {}
    sample_sensors = sample_attributes_remote.get("sensors", [])
    if [item.get("name") for item in sample_sensors] != expected_names:
        raise RuntimeError(f"remote sample sensor order mismatch for {sample.name}")
    if [item.get("task_type") for item in sample_sensors] != expected_tasks:
        raise RuntimeError(f"remote sample sensor task types mismatch for {sample.name}")

    metadata = plain(sample.metadata) or {}
    remote_geometry = str(metadata.get("lidar_geometry", ""))
    if remote_geometry != LIDAR_DESKEW_METHOD:
        raise RuntimeError(
            f"remote sample {sample.name} uses LiDAR geometry "
            f"{remote_geometry or 'unversioned/raw'!r}, expected "
            f"{LIDAR_DESKEW_METHOD!r}; delete and recreate that sample"
        )
    group_count = int(metadata.get("association_group_count", 0))
    if group_count < 1:
        raise RuntimeError(f"remote sample lacks a valid association-group count: {sample.name}")
    if any(len(item.get("attributes", {}).get("frames", [])) != group_count for item in sample_sensors):
        raise RuntimeError(f"remote sample frame counts mismatch for {sample.name}")
    expected_lidar_names = {item.name for item in settings.lidars}
    remote_point_counts = {
        str(name): int(count)
        for name, count in (metadata.get("lidar_output_point_counts") or {}).items()
    }
    if set(remote_point_counts) != expected_lidar_names or any(
        count <= 0 for count in remote_point_counts.values()
    ):
        raise RuntimeError(
            f"remote sample lacks valid deskewed LiDAR point counts: {sample.name}"
        )

    attributes = plain(label.attributes) or {}
    label_sensors = attributes.get("sensors", [])
    if [item.get("name") for item in label_sensors] != expected_names:
        raise RuntimeError(f"remote label sensor order mismatch for {sample.name}")
    if [item.get("task_type") for item in label_sensors] != expected_tasks:
        raise RuntimeError(f"remote label sensor task types mismatch for {sample.name}")
    if any(len(item.get("attributes", {}).get("frames", [])) != group_count for item in label_sensors):
        raise RuntimeError(f"remote label frame counts mismatch for {sample.name}")

    reference_frames = label_sensors[0]["attributes"]["frames"]
    for sensor in label_sensors[1 : len(settings.lidars)]:
        if sensor["attributes"]["frames"] != reference_frames:
            raise RuntimeError(f"3D cuboids are not synchronized across LiDAR sensors for {sample.name}")
    for sensor in label_sensors[len(settings.lidars) :]:
        if any(frame.get("annotations", []) for frame in sensor["attributes"]["frames"]):
            raise RuntimeError(f"rendered-camera label frames must be structurally empty for {sample.name}")

    category_counts: Counter[int] = Counter()
    track_ids: set[int] = set()
    for frame in reference_frames:
        for annotation in frame.get("annotations", []):
            track_id = int(annotation.get("track_id", -1))
            if int(annotation.get("id", -2)) != track_id or track_id < 1:
                raise RuntimeError(f"cuboid track ID mismatch in remote label {sample.name}")
            rotation = annotation.get("rotation") or {}
            quaternion = [float(rotation.get(key, math.nan)) for key in ("qx", "qy", "qz", "qw")]
            if not all(math.isfinite(item) for item in quaternion):
                raise RuntimeError(f"cuboid lacks full quaternion rotation in remote label {sample.name}")
            if abs(math.sqrt(sum(item * item for item in quaternion)) - 1.0) > 1e-5:
                raise RuntimeError(f"cuboid quaternion is not normalized in remote label {sample.name}")
            category_counts[int(annotation["category_id"])] += 1
            track_ids.add(track_id)

    expected_class_counts = {
        settings.class_map[name]: int(count)
        for name, count in (metadata.get("tracking_class_counts") or {}).items()
    }
    if dict(category_counts) != expected_class_counts:
        raise RuntimeError(
            f"remote cuboid class counts mismatch for {sample.name}: "
            f"remote={dict(category_counts)}, expected={expected_class_counts}"
        )
    if sum(category_counts.values()) != int(metadata.get("tracking_cuboid_count", -1)):
        raise RuntimeError(f"remote cuboid total mismatch for {sample.name}")
    if len(track_ids) != int(metadata.get("unique_track_count", -1)):
        raise RuntimeError(f"remote unique-track count mismatch for {sample.name}")
    if not metadata.get("tf_sidecar_url") or int(metadata.get("tf_transform_count", 0)) < 1:
        raise RuntimeError(f"remote sample lacks complete TF sidecar metadata: {sample.name}")
    if list(metadata.get("tf_topics", [])) != list(settings.tf_topics):
        raise RuntimeError(f"remote TF-topic metadata mismatch for {sample.name}")
    return True


def upload_assets(
    settings: Settings,
    result: BagExport,
    manifest: Manifest,
    api_key: str,
) -> tuple[dict[str, str], str]:
    paths: dict[str, Path] = {}
    for frames in [*result.lidar_frames.values(), *result.camera_frames.values()]:
        for frame in frames:
            if frame.file_path is None:
                raise RuntimeError(f"asset was not exported: {frame.asset_key}")
            paths[frame.asset_key] = frame.file_path
    if result.tf_sidecar is None:
        raise RuntimeError("TF sidecar was not exported")
    # Segments.ai asset storage accepts .bin but rejects .gz filenames.  The
    # bytes remain gzip-compressed JSONL; sample metadata declares the format.
    tf_key = "tf/all_tf_transforms.jsonl.gz.bin"
    paths[tf_key] = result.tf_sidecar

    urls: dict[str, str] = {}
    missing: list[tuple[str, Path]] = []
    for key, path in sorted(paths.items()):
        existing = manifest.asset_url(key)
        if existing:
            urls[key] = existing
            continue
        size = path.stat().st_size
        if size <= 0:
            raise RuntimeError(f"empty upload asset: {path}")
        if size > ASSET_LIMIT_BYTES:
            raise RuntimeError(f"asset exceeds the Segments.ai 100 MB limit ({size} bytes): {path}")
        missing.append((key, path))

    print(f"  Assets: {len(paths)} total, {len(urls)} resumed, {len(missing)} to upload")
    local = threading.local()
    pacer = UploadPacer(settings.asset_requests_per_second)

    def upload_one(key: str, path: Path) -> tuple[str, str]:
        if not hasattr(local, "client"):
            local.client = make_client(api_key)
        filename = f"{result.sample_name}__{key.replace('/', '__')}"
        last_error: Exception | None = None
        for attempt in range(1, settings.retries + 1):
            try:
                pacer.acquire()
                with path.open("rb") as stream:
                    asset = local.client.upload_asset(stream, filename)
                url = str(asset.url)
                manifest.save_asset(key, url)
                return key, url
            except Exception as exc:  # network/API failures are retried with bounded backoff
                last_error = exc
                if attempt < settings.retries:
                    message = str(exc).lower()
                    throttled = "throttled" in message or "too many requests" in message
                    if throttled:
                        match = re.search(r"available in\s+(\d+(?:\.\d+)?)\s+seconds", message)
                        cooldown = float(match.group(1)) if match else 60.0
                        pacer.cooldown(cooldown + 5.0)
                    else:
                        time.sleep(min(30.0, float(2 ** (attempt - 1))))
        assert last_error is not None
        raise RuntimeError(f"failed to upload {key} after {settings.retries} attempts: {last_error}")

    completed = 0
    with ThreadPoolExecutor(max_workers=settings.upload_workers) as executor:
        futures = {executor.submit(upload_one, key, path): key for key, path in missing}
        for future in as_completed(futures):
            key, url = future.result()
            urls[key] = url
            completed += 1
            if completed == len(missing) or completed % 25 == 0:
                print(f"    Uploaded {completed}/{len(missing)} new assets", flush=True)
    return urls, urls[tf_key]


def sample_metadata(settings: Settings, result: BagExport, tf_url: str) -> dict[str, Any]:
    return {
        "source_bag_directory": str(result.bag_dir),
        "source_mcap": str(result.mcap),
        "source_mcap_size_bytes": result.mcap.stat().st_size,
        "source_mcap_mtime_ns": result.mcap.stat().st_mtime_ns,
        "association_topic": settings.association_topic,
        "association_group_count": len(result.groups),
        "lidar_geometry": LIDAR_DESKEW_METHOD,
        "lidar_motion_frame": settings.body_frame,
        "lidar_point_time_field": "time_stamp",
        "lidar_pose_extrapolation_limit_ns": settings.max_pose_extrapolation_ns,
        "lidar_input_point_counts": result.lidar_input_point_counts,
        "lidar_output_point_counts": result.lidar_output_point_counts,
        "lidar_nonfinite_point_counts": result.lidar_nonfinite_point_counts,
        "lidar_extrapolated_point_counts": result.lidar_extrapolated_point_counts,
        "lidar_scan_span_ns": result.lidar_scan_span_ns,
        "lidar_topics": [item.topic for item in settings.lidars],
        "camera_topics": [item.topic for item in settings.cameras],
        "camera_association_source_topics": {
            item.name: item.association_source_topic for item in settings.cameras
        },
        "camera_annotation_note": "BEV boxes and class/score text are rendered into each JPEG; editable prelabels are the 3D cuboids",
        "tracking_topic": settings.tracking_topic,
        "tracking_frame_count": len(result.tracking_frames),
        "tracking_group_offset_ns": result.tracking_group_offset_ns,
        "tracking_group_offset_tolerance_ns": settings.tracking_group_offset_tolerance_ns,
        "tracking_cuboid_count": sum(len(item) for item in result.tracking_frames),
        "unique_track_count": result.unique_track_count,
        "tracking_class_counts": result.class_counts,
        "world_frame": settings.world_frame,
        "tf_topics": list(settings.tf_topics),
        "tf_sidecar_url": tf_url,
        "tf_sidecar_format": "gzip JSON Lines; one object per TransformStamped record",
        "tf_message_counts": result.tf_message_counts,
        "tf_transform_count": result.tf_transform_count,
        "tf_edges": result.tf_edges,
        "sensor_order": [item.name for item in (*settings.lidars, *settings.cameras)],
    }


def validate_remote_source(sample: Any, mcap: Path) -> None:
    metadata = plain(sample.metadata) or {}
    source = str(metadata.get("source_mcap", ""))
    if source != str(mcap):
        raise RuntimeError(
            f"existing sample {sample.name} belongs to a different or unspecified MCAP: {source!r}"
        )
    expected_values = {
        "source_mcap_size_bytes": mcap.stat().st_size,
        "source_mcap_mtime_ns": mcap.stat().st_mtime_ns,
    }
    for key, expected in expected_values.items():
        if key in metadata and int(metadata[key]) != expected:
            raise RuntimeError(f"existing sample {sample.name} has stale source fingerprint field {key}")


def upload_one_bag(
    settings: Settings,
    client: Any,
    api_key: str,
    sample_name: str,
    bag_dir: Path,
    mcap: Path,
) -> None:
    manifest = Manifest(settings.state_dir / f"{sample_name}.json", sample_name, mcap)
    existing = exact_remote_sample(client, settings.dataset_id, sample_name)
    if existing is not None:
        validate_remote_source(existing, mcap)
        if sample_is_verified_prelabel(client, settings, existing):
            manifest.save_sample(str(existing.uuid))
            manifest.save_complete()
            print(f"  Already uploaded and PRELABELED; skipping sample {sample_name}")
            return

    staging = settings.work_dir / sample_name
    if existing is not None:
        print(f"  Resuming existing unlabeled sample {sample_name}; assets are already attached")
        result = export_bag(settings, sample_name, bag_dir, mcap, staging, write_assets=False)
        summarize_export(settings, result)
        labels = label_attributes(settings, result)
        validate_sdk_payloads(sample_attributes(settings, result, placeholders=True), labels)
        print(f"  Adding {sum(len(item) for item in result.tracking_frames)} cuboids as PRELABELED")
        from segments.typing import LabelStatus

        client.add_label(
            existing.uuid,
            settings.labelset,
            labels,
            label_status=LabelStatus.PRELABELED,
        )
        if not sample_is_verified_prelabel(client, settings, existing):
            raise RuntimeError(f"remote PRELABELED verification failed for {sample_name}")
        manifest.save_sample(str(existing.uuid))
        manifest.save_complete()
        print(f"  Verified PRELABELED sample: {sample_name}")
        if not settings.keep_staging:
            shutil.rmtree(staging, ignore_errors=True)
        return

    result = export_bag(settings, sample_name, bag_dir, mcap, staging, write_assets=True)
    summarize_export(settings, result)
    placeholder_sample = sample_attributes(settings, result, placeholders=True)
    labels = label_attributes(settings, result)
    validate_sdk_payloads(placeholder_sample, labels)

    urls, tf_url = upload_assets(settings, result, manifest, api_key)
    apply_asset_urls(result, urls)
    attributes = sample_attributes(settings, result)
    validate_sdk_payloads(attributes, labels)

    print(f"  Creating sample {sample_name}")
    existing = client.add_sample(
        settings.dataset_id,
        sample_name,
        attributes,
        metadata=sample_metadata(settings, result, tf_url),
    )
    manifest.save_sample(str(existing.uuid))

    print(f"  Adding {sum(len(item) for item in result.tracking_frames)} cuboids as PRELABELED")
    from segments.typing import LabelStatus

    client.add_label(
        existing.uuid,
        settings.labelset,
        labels,
        label_status=LabelStatus.PRELABELED,
    )
    if not sample_is_verified_prelabel(client, settings, existing):
        raise RuntimeError(f"remote PRELABELED verification failed for {sample_name}")
    manifest.save_complete()
    print(f"  Verified PRELABELED sample: {sample_name}")
    if not settings.keep_staging:
        shutil.rmtree(staging)


def preflight(settings: Settings, discovered: list[tuple[str, Path, Path]]) -> None:
    for index, (sample_name, bag_dir, mcap) in enumerate(discovered, start=1):
        print(f"[{index}/{len(discovered)}] Preflight {sample_name}")
        result = export_bag(
            settings,
            sample_name,
            bag_dir,
            mcap,
            settings.work_dir / sample_name,
            write_assets=False,
        )
        summarize_export(settings, result)
        validate_sdk_payloads(
            sample_attributes(settings, result, placeholders=True),
            label_attributes(settings, result),
        )
        print("  Segments.ai sample and label schemas validated")
    print(f"Preflight complete: {len(discovered)} bags; no assets, samples, or labels uploaded")


def verify_remote(settings: Settings, client: Any, expected_names: set[str]) -> None:
    ensure_dataset(settings, client, allow_create=False)
    samples = client.get_samples(settings.dataset_id, per_page=1000)
    by_name = {sample.name: sample for sample in samples}
    missing = sorted(expected_names - set(by_name))
    extra = sorted(set(by_name) - expected_names)
    if missing or extra:
        raise RuntimeError(f"remote sample set mismatch; missing={missing}, extra={extra}")
    for name in sorted(expected_names):
        if not sample_is_verified_prelabel(client, settings, by_name[name]):
            raise RuntimeError(f"sample is not PRELABELED: {name}")
    print(f"Verified {len(expected_names)} PRELABELED samples in {settings.dataset_id}")
    for name in sorted(expected_names):
        print(f"  {name}")


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    result.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parent / "config" / "segments_upload.yaml",
    )
    result.add_argument(
        "--bag-root",
        type=Path,
        default=None,
        help="override rosbag.root from the YAML configuration",
    )
    result.add_argument(
        "--api-key-file",
        type=Path,
        default=None,
        help="override segments_ai.api_key_file (ignored by --preflight-only)",
    )
    mode = result.add_mutually_exclusive_group()
    mode.add_argument("--preflight-only", action="store_true", help="scan and validate bags without network writes")
    mode.add_argument("--verify-only", action="store_true", help="verify the remote dataset and prelabels")
    return result


def main() -> int:
    args = parser().parse_args()
    config_path = args.config.expanduser().resolve()
    settings = load_settings(config_path)
    if args.bag_root is not None:
        settings = replace(settings, bag_root=args.bag_root.expanduser().resolve())
    if args.api_key_file is not None:
        settings = replace(settings, api_key_file=args.api_key_file.expanduser().resolve())
    discovered = discover_bags(settings)
    print(f"Config:  {settings.config_path}")
    print(f"Bags:    {settings.bag_root / settings.bag_glob} ({len(discovered)} found)")
    print(f"Dataset: {settings.dataset_id}")
    print("Sensors: 4 LiDAR + 6 rendered-BEV camera streams")
    print(f"Classes: {settings.class_map}")

    if args.preflight_only:
        preflight(settings, discovered)
        return 0

    api_key = read_api_key(settings.api_key_file)
    client = make_client(api_key)
    expected_names = {item[0] for item in discovered}
    if args.verify_only:
        verify_remote(settings, client, expected_names)
        return 0

    settings.state_dir.mkdir(parents=True, exist_ok=True)
    settings.work_dir.mkdir(parents=True, exist_ok=True)
    ensure_dataset(settings, client)
    for index, (sample_name, bag_dir, mcap) in enumerate(discovered, start=1):
        print("=" * 72)
        print(f"[{index}/{len(discovered)}] Uploading {sample_name}")
        upload_one_bag(settings, client, api_key, sample_name, bag_dir, mcap)
    verify_remote(settings, client, expected_names)
    print(f"Done: https://app.segments.ai/{settings.organization}/{settings.dataset}/samples")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("Interrupted; completed asset URLs remain checkpointed for the next ./upload.sh run", file=sys.stderr)
        sys.exit(130)
