#!/usr/bin/env python3
"""
Upload a ROS 2 MCAP lidar sequence to Segments.ai.

This packaged version supports both:
  1. Running with CLI arguments, as before.
  2. Running with a YAML config file, so team members can use:
       ros2 run segment_ai_wrapper upload_segments_ros2_mcap.py
     or:
       ros2 launch segment_ai_wrapper upload_segments.launch.py

Default config path:
  <package_share>/config/segments_upload.yaml

Per-user API key option:
  Put the key in a private one-line text file and set
  segments_ai.api_key_file in config/segments_upload.yaml.
  The YAML config must not contain the key itself.

Detector class convention used in this project:
  0 = car
  1 = truck
  2 = construction_vehicle
  3 = bus
  4 = trailer
  5 = barrier
  6 = motorcycle
  7 = bicycle
  8 = pedestrian
  9 = traffic_cone

Current Segments category mapping:
  0 -> 2   vehicle_car
  1 -> 6   vehicle_truck
  2 -> 14  unknown, construction_vehicle not in current taxonomy
  3 -> 1   vehicle_bus
  4 -> 14  unknown, trailer not in current taxonomy
  5 -> 14  unknown, barrier not in current taxonomy
  6 -> 13  vehicle_motorbike
  7 -> 9   vru_bicycle
  8 -> 10  vru_pedestrian
  9 -> 14  unknown, traffic_cone not in current taxonomy
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import sys
import tempfile
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import yaml

try:
    from ament_index_python.packages import get_package_share_directory
except Exception:
    get_package_share_directory = None

try:
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    from sensor_msgs_py import point_cloud2
    from visualization_msgs.msg import Marker
except Exception as exc:
    raise SystemExit(
        "Could not import ROS 2 Python packages. Source ROS 2 first, e.g.\n"
        "  source /opt/ros/$ROS_DISTRO/setup.bash\n"
        "Then install required packages if needed:\n"
        "  sudo apt install ros-$ROS_DISTRO-rosbag2-storage-mcap "
        "ros-$ROS_DISTRO-sensor-msgs-py ros-$ROS_DISTRO-visualization-msgs "
        "ros-$ROS_DISTRO-rosidl-runtime-py\n"
        f"Original error: {exc}"
    )

try:
    from segments import SegmentsClient
    from segments.exceptions import AlreadyExistsError, NotFoundError
except Exception as exc:
    raise SystemExit(
        "Could not import the Segments.ai SDK. Install it with:\n"
        "  python3 -m pip install --user --upgrade segments-ai 'numpy<2' PyYAML\n"
        f"Original error: {exc}"
    )

try:
    from segments.types import LabelStatus
except Exception:
    LabelStatus = None


DEFAULT_SEGMENTS_CATEGORIES = [
    {"name": "vehicle_bus", "id": 1, "has_instances": True},
    {"name": "vehicle_car", "id": 2, "has_instances": True},
    {"name": "vehicle_lorry", "id": 3, "has_instances": True},
    {"name": "vehicle_truck", "id": 6, "has_instances": True},
    {"name": "vru_animal", "id": 8, "has_instances": True},
    {"name": "vru_bicycle", "id": 9, "has_instances": True},
    {"name": "vru_pedestrian", "id": 10, "has_instances": True},
    {"name": "vru_pram", "id": 11, "has_instances": True},
    {"name": "vru_wheelchair", "id": 12, "has_instances": True},
    {"name": "vehicle_motorbike", "id": 13, "has_instances": True},
    {"name": "unknown", "id": 14, "has_instances": True},
]

DEFAULT_ROS_CLASS_TO_SEGMENTS_CATEGORY_ID = {
    0: 2,
    1: 6,
    2: 14,
    3: 1,
    4: 14,
    5: 14,
    6: 13,
    7: 9,
    8: 10,
    9: 14,
}

BEVFUSION_CLASS_COLORS = (
    (0, (1.00, 0.62, 0.00)),  # car
    (1, (1.00, 0.39, 0.28)),  # truck
    (2, (0.91, 0.59, 0.27)),  # construction_vehicle
    (3, (1.00, 0.27, 0.00)),  # bus
    (4, (1.00, 0.55, 0.00)),  # trailer
    (5, (0.44, 0.50, 0.56)),  # barrier
    (6, (1.00, 0.24, 0.39)),  # motorcycle
    (7, (0.86, 0.08, 0.24)),  # bicycle
    (8, (0.00, 0.00, 0.90)),  # pedestrian
    (9, (0.18, 0.31, 0.31)),  # traffic_cone
)


@dataclass
class FrameExport:
    index: int
    timestamp_ns: int
    file_path: Path
    name: str
    bounds: dict[str, float]
    frame_id: str | None = None
    ego_pose: dict[str, Any] | None = None
    url: str | None = None


@dataclass
class MarkerFrame:
    timestamp_ns: int
    msg: Any
    frame_id: str | None = None


@dataclass
class DetectionClassEntry:
    ros_class_id: int
    position: dict[str, float]
    dimensions: dict[str, float]
    yaw: float
    marker_id: int


@dataclass
class TransformSample:
    timestamp_ns: int
    parent_frame: str
    child_frame: str
    translation: tuple[float, float, float]
    rotation: tuple[float, float, float, float]
    is_static: bool = False


class TrackIdMapper:
    def __init__(self) -> None:
        self._mapping: dict[tuple[str, int], int] = {}
        self._used: set[int] = set()

    def get(self, namespace: str, raw_id: int) -> int:
        key = (namespace or "", int(raw_id))
        if key in self._mapping:
            return self._mapping[key]

        if raw_id > 0 and raw_id not in self._used:
            mapped = int(raw_id)
        else:
            mapped = max(self._used, default=0) + 1

        self._mapping[key] = mapped
        self._used.add(mapped)
        return mapped


def default_config_path() -> Path | None:
    if get_package_share_directory is None:
        return None
    try:
        return Path(get_package_share_directory("segment_ai_wrapper")) / "config" / "segments_upload.yaml"
    except Exception:
        return None


def load_config_file(path: Path | None) -> dict[str, Any]:
    if path is None:
        path = default_config_path()
    if path is None:
        return {}

    path = Path(path).expanduser()
    if not path.exists():
        return {}

    with path.open("r") as f:
        return yaml.safe_load(f) or {}


def read_api_key_file(path: str | Path | None) -> str | None:
    if not path:
        return None

    key_path = Path(path).expanduser()
    if not key_path.exists():
        raise FileNotFoundError(f"Segments.ai API key file does not exist: {key_path}")
    if not key_path.is_file():
        raise ValueError(f"Segments.ai API key path is not a file: {key_path}")

    content = key_path.read_text(encoding="utf-8").strip()
    non_empty_lines = [line.strip() for line in content.splitlines() if line.strip()]
    if len(non_empty_lines) != 1:
        raise ValueError(
            "Segments.ai API key file must contain exactly one non-empty line: "
            f"{key_path}"
        )
    return non_empty_lines[0]


def resolve_api_key(api_key_file: str | Path | None) -> str | None:
    return read_api_key_file(api_key_file)


def flatten_upload_config(config: dict[str, Any]) -> dict[str, Any]:
    segments_ai = config.get("segments_ai", {}) or {}
    rosbag = config.get("rosbag", {}) or {}
    upload = config.get("upload", {}) or {}

    return {
        "api_key_file": segments_ai.get("api_key_file"),
        "dataset": segments_ai.get("dataset"),
        "sample_name": segments_ai.get("sample_name"),
        "labelset": segments_ai.get("labelset", "ground-truth"),
        "create_dataset": bool(segments_ai.get("create_dataset", False)),
        "organization": segments_ai.get("organization"),
        "dataset_description": segments_ai.get(
            "dataset_description",
            "ROS 2 MCAP lidar sequence imported by segment_ai_wrapper",
        ),
        "bag": rosbag.get("bag"),
        "cloud_topic": rosbag.get("cloud_topic", "/sensor/lidar/top/points"),
        "boxes_topic": rosbag.get("boxes_topic", "/result_tracks_boxes3d"),
        "class_source_topic": rosbag.get("class_source_topic", "/result_boxes3d"),
        "tf_topics": list(rosbag.get("tf_topics", ["/tf", "/tf_static"])),
        "world_frame": rosbag.get("world_frame", "map"),
        "sensor_frame": rosbag.get("sensor_frame"),
        "stride": int(upload.get("stride", 1)),
        "max_frames": upload.get("max_frames"),
        "include_bounds": bool(upload.get("include_bounds", True)),
        "upload_labels": bool(upload.get("upload_labels", True)),
        "dry_run": bool(upload.get("dry_run", False)),
        "max_label_delta_ms": float(upload.get("max_label_delta_ms", 100.0)),
        "add_ego_pose": bool(upload.get("add_ego_pose", False)),
        "max_tf_delta_ms": float(upload.get("max_tf_delta_ms", 250.0)),
        "max_class_match_distance_m": float(upload.get("max_class_match_distance_m", 3.0)),
        "category_id": int(upload.get("fallback_category_id", 14)),
        "class_map": upload.get("class_map", DEFAULT_ROS_CLASS_TO_SEGMENTS_CATEGORY_ID),
    }


def class_map_to_json(class_map: dict[Any, Any] | None) -> str:
    class_map = class_map or DEFAULT_ROS_CLASS_TO_SEGMENTS_CATEGORY_ID
    return json.dumps({str(k): int(v) for k, v in class_map.items()})


def parse_class_map_json(value: str | None) -> dict[int, int]:
    mapping = dict(DEFAULT_ROS_CLASS_TO_SEGMENTS_CATEGORY_ID)
    if not value:
        return mapping
    raw = json.loads(value)
    for key, mapped_value in raw.items():
        mapping[int(key)] = int(mapped_value)
    return mapping


def print_class_map(mapping: dict[int, int]) -> None:
    category_names = {item["id"]: item["name"] for item in DEFAULT_SEGMENTS_CATEGORIES}
    print("ROS class -> Segments category map:")
    for ros_class_id, category_id in sorted(mapping.items()):
        print(f"  {ros_class_id} -> {category_id} ({category_names.get(category_id, 'unknown')})")


def is_delete_action(marker: Any) -> bool:
    action = int(getattr(marker, "action", 0))
    delete = int(getattr(Marker, "DELETE", 2))
    delete_all = int(getattr(Marker, "DELETEALL", 3))
    return action in {delete, delete_all}


def message_stamp_ns(msg: Any, fallback_ns: int) -> int:
    header = getattr(msg, "header", None)
    stamp = getattr(header, "stamp", None)
    if stamp is None:
        return int(fallback_ns)

    sec = int(getattr(stamp, "sec", 0))
    nanosec = int(getattr(stamp, "nanosec", 0))
    if sec == 0 and nanosec == 0:
        return int(fallback_ns)
    return sec * 1_000_000_000 + nanosec


def marker_array_stamp_ns(marker_array: Any, fallback_ns: int) -> int:
    markers = list(getattr(marker_array, "markers", []))
    if not markers:
        return int(fallback_ns)
    return message_stamp_ns(markers[0], fallback_ns)


def normalize_frame_id(frame_id: str | None) -> str:
    return str(frame_id or "").strip().strip("/")


def message_frame_id(msg: Any) -> str | None:
    header = getattr(msg, "header", None)
    frame_id = normalize_frame_id(getattr(header, "frame_id", ""))
    return frame_id or None


def marker_array_frame_id(marker_array: Any) -> str | None:
    markers = list(getattr(marker_array, "markers", []))
    if not markers:
        return None
    return message_frame_id(markers[0])


def transform_stamp_ns(transform: Any, fallback_ns: int) -> int:
    header = getattr(transform, "header", None)
    stamp = getattr(header, "stamp", None)
    if stamp is None:
        return int(fallback_ns)
    sec = int(getattr(stamp, "sec", 0))
    nanosec = int(getattr(stamp, "nanosec", 0))
    if sec == 0 and nanosec == 0:
        return int(fallback_ns)
    return sec * 1_000_000_000 + nanosec


def q_normalize(q: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    x, y, z, w = q
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm == 0.0:
        return 0.0, 0.0, 0.0, 1.0
    return x / norm, y / norm, z / norm, w / norm


def q_conjugate(q: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    x, y, z, w = q
    return -x, -y, -z, w


def q_multiply(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return q_normalize((
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ))


def q_rotate_vector(
    q: tuple[float, float, float, float],
    v: tuple[float, float, float],
) -> tuple[float, float, float]:
    qx, qy, qz, qw = q_normalize(q)
    vx, vy, vz = v

    # Efficient quaternion-vector rotation: v + 2*w*(q_xyz x v) + 2*(q_xyz x (q_xyz x v)).
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)

    return (
        vx + qw * tx + (qy * tz - qz * ty),
        vy + qw * ty + (qz * tx - qx * tz),
        vz + qw * tz + (qx * ty - qy * tx),
    )


def compose_pose(
    first: TransformSample,
    second: TransformSample,
) -> TransformSample:
    # Compose target->mid with mid->source to get target->source.
    rotated = q_rotate_vector(first.rotation, second.translation)
    translation = (
        first.translation[0] + rotated[0],
        first.translation[1] + rotated[1],
        first.translation[2] + rotated[2],
    )
    rotation = q_multiply(first.rotation, second.rotation)
    return TransformSample(
        timestamp_ns=max(first.timestamp_ns, second.timestamp_ns),
        parent_frame=first.parent_frame,
        child_frame=second.child_frame,
        translation=translation,
        rotation=rotation,
        is_static=first.is_static and second.is_static,
    )


def invert_pose(transform: TransformSample) -> TransformSample:
    inv_q = q_conjugate(q_normalize(transform.rotation))
    inv_t = q_rotate_vector(inv_q, (
        -transform.translation[0],
        -transform.translation[1],
        -transform.translation[2],
    ))
    return TransformSample(
        timestamp_ns=transform.timestamp_ns,
        parent_frame=transform.child_frame,
        child_frame=transform.parent_frame,
        translation=inv_t,
        rotation=inv_q,
        is_static=transform.is_static,
    )


def identity_pose(frame_id: str, timestamp_ns: int) -> TransformSample:
    return TransformSample(
        timestamp_ns=timestamp_ns,
        parent_frame=frame_id,
        child_frame=frame_id,
        translation=(0.0, 0.0, 0.0),
        rotation=(0.0, 0.0, 0.0, 1.0),
        is_static=True,
    )


def segments_ego_pose(transform: TransformSample) -> dict[str, Any]:
    qx, qy, qz, qw = q_normalize(transform.rotation)
    return {
        "position": {
            "x": float(transform.translation[0]),
            "y": float(transform.translation[1]),
            "z": float(transform.translation[2]),
        },
        "heading": {
            "qx": float(qx),
            "qy": float(qy),
            "qz": float(qz),
            "qw": float(qw),
        },
    }


class TfBuffer:
    def __init__(self) -> None:
        self._static: dict[tuple[str, str], TransformSample] = {}
        self._dynamic: dict[tuple[str, str], list[TransformSample]] = {}
        self.message_counts: dict[str, int] = {}

    def add_message(self, topic: str, msg: Any, bag_timestamp_ns: int) -> None:
        self.message_counts[topic] = self.message_counts.get(topic, 0) + 1
        is_static = topic.endswith("tf_static")
        for transform in getattr(msg, "transforms", []):
            parent = normalize_frame_id(getattr(transform.header, "frame_id", ""))
            child = normalize_frame_id(getattr(transform, "child_frame_id", ""))
            if not parent or not child:
                continue

            t = transform.transform.translation
            r = transform.transform.rotation
            sample = TransformSample(
                timestamp_ns=transform_stamp_ns(transform, bag_timestamp_ns),
                parent_frame=parent,
                child_frame=child,
                translation=(float(t.x), float(t.y), float(t.z)),
                rotation=q_normalize((float(r.x), float(r.y), float(r.z), float(r.w))),
                is_static=is_static,
            )
            key = (parent, child)
            if is_static:
                self._static[key] = sample
            else:
                self._dynamic.setdefault(key, []).append(sample)

    def sort(self) -> None:
        for samples in self._dynamic.values():
            samples.sort(key=lambda item: item.timestamp_ns)

    def transform_count(self) -> int:
        return len(self._static) + sum(len(samples) for samples in self._dynamic.values())

    def available_frames(self) -> set[str]:
        frames: set[str] = set()
        for parent, child in list(self._static.keys()) + list(self._dynamic.keys()):
            frames.add(parent)
            frames.add(child)
        return frames

    def _edge_at(
        self,
        key: tuple[str, str],
        timestamp_ns: int,
        max_delta_ns: int,
    ) -> TransformSample | None:
        if key in self._static:
            return self._static[key]

        samples = self._dynamic.get(key, [])
        if not samples:
            return None

        times = [sample.timestamp_ns for sample in samples]
        insert_at = bisect_left(times, timestamp_ns)
        candidates: list[TransformSample] = []
        if insert_at < len(samples):
            candidates.append(samples[insert_at])
        if insert_at > 0:
            candidates.append(samples[insert_at - 1])
        if not candidates:
            return None

        best = min(candidates, key=lambda sample: abs(sample.timestamp_ns - timestamp_ns))
        if abs(best.timestamp_ns - timestamp_ns) > max_delta_ns:
            return None
        return best

    def lookup_pose(
        self,
        target_frame: str,
        source_frame: str,
        timestamp_ns: int,
        max_delta_ns: int,
    ) -> TransformSample | None:
        target = normalize_frame_id(target_frame)
        source = normalize_frame_id(source_frame)
        if not target or not source:
            return None
        if target == source:
            return identity_pose(target, timestamp_ns)

        # Build a timestamp-specific undirected graph.
        graph: dict[str, list[tuple[str, TransformSample]]] = {}
        for key in set(self._static.keys()) | set(self._dynamic.keys()):
            edge = self._edge_at(key, timestamp_ns, max_delta_ns)
            if edge is None:
                continue
            graph.setdefault(edge.parent_frame, []).append((edge.child_frame, edge))
            graph.setdefault(edge.child_frame, []).append((edge.parent_frame, invert_pose(edge)))

        if target not in graph or source not in graph:
            return None

        queue: list[tuple[str, TransformSample]] = [(target, identity_pose(target, timestamp_ns))]
        visited = {target}

        while queue:
            current_frame, current_pose = queue.pop(0)
            if current_frame == source:
                current_pose.child_frame = source
                return current_pose

            for next_frame, step_pose in graph.get(current_frame, []):
                if next_frame in visited:
                    continue
                visited.add(next_frame)
                queue.append((next_frame, compose_pose(current_pose, step_pose)))

        return None


def yaw_from_quaternion(qx: float, qy: float, qz: float, qw: float) -> float:
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    return math.atan2(siny_cosp, cosy_cosp)


def normalize_yaw(yaw: float) -> float:
    while yaw > math.pi:
        yaw -= 2.0 * math.pi
    while yaw <= -math.pi:
        yaw += 2.0 * math.pi
    return yaw


def line_list_marker_to_cuboid_geometry(marker: Any) -> tuple[dict[str, float], dict[str, float], float] | None:
    points = getattr(marker, "points", [])
    if len(points) < 8:
        return None

    xyz = np.asarray([(float(p.x), float(p.y), float(p.z)) for p in points], dtype=np.float64)
    xyz = np.unique(np.round(xyz, decimals=6), axis=0)
    if xyz.shape[0] < 4:
        return None

    center = np.mean(xyz, axis=0)
    xy_centered = xyz[:, :2] - center[:2]

    if np.allclose(xy_centered, 0.0):
        yaw = 0.0
        x_axis = np.array([1.0, 0.0])
        y_axis = np.array([0.0, 1.0])
    else:
        covariance = np.cov(xy_centered.T)
        eigvals, eigvecs = np.linalg.eigh(covariance)
        x_axis = eigvecs[:, int(np.argmax(eigvals))]
        if x_axis[0] < 0.0:
            x_axis = -x_axis
        y_axis = np.array([-x_axis[1], x_axis[0]])
        yaw = normalize_yaw(math.atan2(float(x_axis[1]), float(x_axis[0])))

    proj_x = xy_centered @ x_axis
    proj_y = xy_centered @ y_axis
    min_z = float(np.min(xyz[:, 2]))
    max_z = float(np.max(xyz[:, 2]))

    dimensions = {
        "x": float(np.max(proj_x) - np.min(proj_x)),
        "y": float(np.max(proj_y) - np.min(proj_y)),
        "z": float(max_z - min_z),
    }
    position = {
        "x": float(center[0]),
        "y": float(center[1]),
        "z": float((min_z + max_z) / 2.0),
    }

    if dimensions["x"] <= 0.0 or dimensions["y"] <= 0.0 or dimensions["z"] <= 0.0:
        return None

    return position, dimensions, yaw


def marker_to_cuboid_geometry(
    marker: Any,
    require_cube_marker: bool = True,
) -> tuple[dict[str, float], dict[str, float], float] | None:
    marker_type = getattr(marker, "type", None)

    if marker_type == Marker.CUBE:
        sx = float(marker.scale.x)
        sy = float(marker.scale.y)
        sz = float(marker.scale.z)
        if sx <= 0.0 or sy <= 0.0 or sz <= 0.0:
            return None
        q = marker.pose.orientation
        position = {
            "x": float(marker.pose.position.x),
            "y": float(marker.pose.position.y),
            "z": float(marker.pose.position.z),
        }
        dimensions = {"x": sx, "y": sy, "z": sz}
        yaw = yaw_from_quaternion(float(q.x), float(q.y), float(q.z), float(q.w))
        return position, dimensions, yaw

    if marker_type == Marker.LINE_LIST:
        return line_list_marker_to_cuboid_geometry(marker)

    if require_cube_marker:
        return None

    return None


def parse_tracking_label_text(text: str) -> tuple[int | None, int | None]:
    text = text or ""
    track_id: int | None = None
    ros_class_id: int | None = None

    track_match = re.search(r"track\s+(\d+)", text, flags=re.IGNORECASE)
    if track_match:
        track_id = int(track_match.group(1))
    else:
        bare_track_match = re.fullmatch(r"\s*(\d+)\s*", text)
        if bare_track_match:
            track_id = int(bare_track_match.group(1))

    class_match = re.search(r"\(([-+]?\d+)\)", text)
    if class_match:
        ros_class_id = int(class_match.group(1))

    return track_id, ros_class_id


def ros_class_id_from_marker_color(marker: Any, tolerance: float = 0.05) -> int | None:
    color = getattr(marker, "color", None)
    if color is None:
        return None

    rgb = (float(color.r), float(color.g), float(color.b))
    best_class: int | None = None
    best_distance = float("inf")
    for class_id, class_rgb in BEVFUSION_CLASS_COLORS:
        distance = math.sqrt(sum((rgb[i] - class_rgb[i]) ** 2 for i in range(3)))
        if distance < best_distance:
            best_class = int(class_id)
            best_distance = distance

    return best_class if best_distance <= tolerance else None


def build_marker_label_lookup(marker_array: Any) -> dict[int, dict[str, int]]:
    lookup: dict[int, dict[str, int]] = {}
    for marker in getattr(marker_array, "markers", []):
        if int(getattr(marker, "type", -1)) != int(Marker.TEXT_VIEW_FACING):
            continue
        if is_delete_action(marker):
            continue

        track_id, ros_class_id = parse_tracking_label_text(getattr(marker, "text", ""))
        if track_id is None and ros_class_id is None:
            continue

        namespace = str(getattr(marker, "ns", ""))
        marker_id = int(marker.id)
        if namespace == "result_track_ids":
            candidate_box_ids = [marker_id]
        elif namespace in {"bevfusion_box_labels", "tracking_box_labels"}:
            candidate_box_ids = [marker_id - 1, marker_id]
        else:
            candidate_box_ids = [marker_id, marker_id - 1]

        for box_marker_id in candidate_box_ids:
            if box_marker_id < 0:
                continue
            entry = lookup.setdefault(box_marker_id, {})
            if track_id is not None:
                entry["track_id"] = int(track_id)
            if ros_class_id is not None:
                entry["ros_class_id"] = int(ros_class_id)
    return lookup


def build_detection_class_entries(marker_array: Any) -> list[DetectionClassEntry]:
    label_lookup = build_marker_label_lookup(marker_array)
    entries: list[DetectionClassEntry] = []

    for marker in getattr(marker_array, "markers", []):
        if is_delete_action(marker):
            continue

        semantic_info = label_lookup.get(int(getattr(marker, "id", -1)), {})
        ros_class_id = semantic_info.get("ros_class_id")
        if ros_class_id is None:
            ros_class_id = ros_class_id_from_marker_color(marker)
        if ros_class_id is None:
            continue

        geometry = marker_to_cuboid_geometry(marker, require_cube_marker=False)
        if geometry is None:
            continue

        position, dimensions, yaw = geometry
        entries.append(
            DetectionClassEntry(
                ros_class_id=int(ros_class_id),
                position=position,
                dimensions=dimensions,
                yaw=float(yaw),
                marker_id=int(getattr(marker, "id", -1)),
            )
        )

    return entries


def matched_detection_class_id(
    position: dict[str, float],
    dimensions: dict[str, float],
    yaw: float,
    class_source_entries: list[DetectionClassEntry],
    max_distance_m: float,
) -> int | None:
    if max_distance_m <= 0.0 or not class_source_entries:
        return None

    best_entry: DetectionClassEntry | None = None
    best_score: float | None = None

    for entry in class_source_entries:
        dx = float(position["x"]) - float(entry.position["x"])
        dy = float(position["y"]) - float(entry.position["y"])
        dz = float(position["z"]) - float(entry.position["z"])
        center_distance_xy = math.hypot(dx, dy)
        if center_distance_xy > max_distance_m:
            continue

        dim_delta = (
            abs(float(dimensions["x"]) - float(entry.dimensions["x"]))
            + abs(float(dimensions["y"]) - float(entry.dimensions["y"]))
            + abs(float(dimensions["z"]) - float(entry.dimensions["z"]))
        )
        yaw_delta = abs(normalize_yaw(float(yaw) - float(entry.yaw)))
        score = center_distance_xy + 0.25 * abs(dz) + 0.05 * dim_delta + 0.1 * yaw_delta
        if best_score is None or score < best_score:
            best_score = score
            best_entry = entry

    return None if best_entry is None else int(best_entry.ros_class_id)


def topic_type_map(reader: Any) -> dict[str, str]:
    return {topic.name: topic.type for topic in reader.get_all_topics_and_types()}


def iter_bag_messages(bag_path: Path, topics_to_read: set[str] | None = None) -> Iterable[tuple[str, Any, int]]:
    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(bag_path), storage_id="mcap"),
        rosbag2_py.ConverterOptions(
            input_serialization_format="cdr",
            output_serialization_format="cdr",
        ),
    )
    types = topic_type_map(reader)

    while reader.has_next():
        topic, data, timestamp_ns = reader.read_next()
        if topics_to_read is not None and topic not in topics_to_read:
            continue
        if topic not in types:
            continue
        msg_type = get_message(types[topic])
        msg = deserialize_message(data, msg_type)
        yield topic, msg, int(timestamp_ns)

    del reader


def read_bag_topic_types(bag_path: Path) -> dict[str, str]:
    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(bag_path), storage_id="mcap"),
        rosbag2_py.ConverterOptions(
            input_serialization_format="cdr",
            output_serialization_format="cdr",
        ),
    )
    types = topic_type_map(reader)
    del reader
    return types


def validate_rosbag_topics(
    bag: Path,
    cloud_topic: str,
    boxes_topic: str | None,
    class_source_topic: str | None,
    tf_topics: list[str],
    add_ego_pose: bool,
) -> None:
    topics = read_bag_topic_types(bag)

    expected = {cloud_topic: "sensor_msgs/msg/PointCloud2"}
    if boxes_topic:
        expected[boxes_topic] = "visualization_msgs/msg/MarkerArray"
    if class_source_topic:
        expected[class_source_topic] = "visualization_msgs/msg/MarkerArray"

    missing = [topic for topic in expected if topic not in topics]
    if missing:
        available = "\n".join(f"  {topic}: {msg_type}" for topic, msg_type in sorted(topics.items()))
        raise RuntimeError(
            "Configured topic(s) are missing from the bag: "
            f"{', '.join(missing)}\nAvailable topics:\n{available}"
        )

    wrong_type = [
        (topic, expected_type, topics.get(topic))
        for topic, expected_type in expected.items()
        if topics.get(topic) != expected_type
    ]
    if wrong_type:
        details = "\n".join(
            f"  {topic}: expected {expected_type}, got {actual_type}"
            for topic, expected_type, actual_type in wrong_type
        )
        raise RuntimeError(f"Configured topic(s) have incompatible type(s):\n{details}")

    missing_tf = [topic for topic in tf_topics if topic not in topics]
    if add_ego_pose and missing_tf:
        print(
            "WARNING: TF ego_pose requested, but these TF topic(s) are not in the bag: "
            + ", ".join(missing_tf)
        )

    print("Bag topic compatibility check passed:")
    print(f"  cloud_topic: {cloud_topic} ({topics[cloud_topic]})")
    if boxes_topic:
        print(f"  boxes_topic: {boxes_topic} ({topics[boxes_topic]})")
    if class_source_topic:
        print(f"  class_source_topic: {class_source_topic} ({topics[class_source_topic]})")
    if tf_topics:
        present_tf = [topic for topic in tf_topics if topic in topics]
        print(f"  tf_topics present: {present_tf if present_tf else 'none'}")


def sorted_unique(values: Iterable[str | None]) -> list[str]:
    return sorted({value for value in values if value})


def marker_type_name(marker_type: int | None) -> str:
    names = {
        int(Marker.ARROW): "ARROW",
        int(Marker.CUBE): "CUBE",
        int(Marker.SPHERE): "SPHERE",
        int(Marker.CYLINDER): "CYLINDER",
        int(Marker.LINE_STRIP): "LINE_STRIP",
        int(Marker.LINE_LIST): "LINE_LIST",
        int(Marker.CUBE_LIST): "CUBE_LIST",
        int(Marker.SPHERE_LIST): "SPHERE_LIST",
        int(Marker.POINTS): "POINTS",
        int(Marker.TEXT_VIEW_FACING): "TEXT_VIEW_FACING",
        int(Marker.MESH_RESOURCE): "MESH_RESOURCE",
        int(Marker.TRIANGLE_LIST): "TRIANGLE_LIST",
    }
    if marker_type is None:
        return "UNKNOWN"
    return names.get(int(marker_type), str(marker_type))


def marker_array_summary(marker_array: Any) -> dict[str, Any]:
    type_counts: dict[str, int] = {}
    ns_counts: dict[str, int] = {}
    frame_ids: set[str] = set()
    label_text_examples: list[str] = []

    for marker in getattr(marker_array, "markers", []):
        type_name = marker_type_name(getattr(marker, "type", None))
        type_counts[type_name] = type_counts.get(type_name, 0) + 1

        namespace = str(getattr(marker, "ns", ""))
        ns_counts[namespace] = ns_counts.get(namespace, 0) + 1

        frame_id = message_frame_id(marker)
        if frame_id:
            frame_ids.add(frame_id)

        text = str(getattr(marker, "text", ""))
        if text and len(label_text_examples) < 3:
            label_text_examples.append(text)

    return {
        "frame_ids": sorted(frame_ids),
        "marker_types": dict(sorted(type_counts.items())),
        "namespaces": dict(sorted(ns_counts.items())),
        "label_text_examples": label_text_examples,
    }


def pointcloud2_to_xyzi(msg: Any) -> np.ndarray:
    available_fields = {field.name for field in msg.fields}
    required = {"x", "y", "z"}
    missing = required - available_fields
    if missing:
        raise ValueError(f"PointCloud2 is missing required fields: {sorted(missing)}")

    has_intensity = "intensity" in available_fields
    field_names = ["x", "y", "z", "intensity"] if has_intensity else ["x", "y", "z"]
    rows = point_cloud2.read_points(msg, field_names=field_names, skip_nans=True)

    xyzi_rows = []
    for row in rows:
        x = float(row[0])
        y = float(row[1])
        z = float(row[2])
        intensity = float(row[3]) if has_intensity else 0.0
        xyzi_rows.append((x, y, z, intensity))

    if not xyzi_rows:
        return np.zeros((0, 4), dtype="<f4")

    return np.asarray(xyzi_rows, dtype="<f4")


def bounds_from_xyzi(xyzi: np.ndarray) -> dict[str, float]:
    if xyzi.shape[0] == 0:
        return {}
    xyz = xyzi[:, :3]
    mins = np.min(xyz, axis=0)
    maxs = np.max(xyz, axis=0)
    return {
        "min_x": float(mins[0]),
        "max_x": float(maxs[0]),
        "min_y": float(mins[1]),
        "max_y": float(maxs[1]),
        "min_z": float(mins[2]),
        "max_z": float(maxs[2]),
    }


def write_binary_xyzi(path: Path, xyzi: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    xyzi.astype("<f4", copy=False).tofile(path)


def marker_to_segments_cuboid(
    marker: Any,
    track_ids: TrackIdMapper,
    default_category_id: int,
    marker_label_lookup: dict[int, dict[str, int]],
    class_id_to_category_id: dict[int, int],
    class_source_entries: list[DetectionClassEntry] | None = None,
    max_class_match_distance_m: float = 0.0,
    require_cube_marker: bool = True,
) -> dict[str, Any] | None:
    if is_delete_action(marker):
        return None

    marker_type = getattr(marker, "type", None)
    geometry = marker_to_cuboid_geometry(marker, require_cube_marker=require_cube_marker)
    if geometry is None:
        return None
    position, dimensions, yaw = geometry

    semantic_info = marker_label_lookup.get(int(marker.id), {})

    ros_track_id = semantic_info.get("track_id")
    if ros_track_id is None:
        if int(marker.id) > 0 and int(marker.id) % 10 == 0:
            ros_track_id = int(marker.id) // 10
        else:
            ros_track_id = track_ids.get(getattr(marker, "ns", ""), int(marker.id))

    ros_class_id = semantic_info.get("ros_class_id")
    if ros_class_id is None and class_source_entries:
        ros_class_id = matched_detection_class_id(
            position=position,
            dimensions=dimensions,
            yaw=yaw,
            class_source_entries=class_source_entries,
            max_distance_m=max_class_match_distance_m,
        )
    category_id = (
        class_id_to_category_id.get(int(ros_class_id), default_category_id)
        if ros_class_id is not None
        else default_category_id
    )

    return {
        "id": int(ros_track_id),
        "track_id": int(ros_track_id),
        "category_id": int(category_id),
        "type": "cuboid",
        "position": position,
        "dimensions": dimensions,
        "yaw": float(yaw),
        "is_keyframe": True,
        "attributes": {
            "ros_marker_ns": str(getattr(marker, "ns", "")),
            "ros_marker_id": int(getattr(marker, "id", ros_track_id)),
            "ros_marker_type": int(marker_type),
            "ros_track_id": int(ros_track_id),
            "ros_class_id": int(ros_class_id) if ros_class_id is not None else None,
        },
    }


def nearest_marker_frame(timestamp_ns: int, marker_frames: list[MarkerFrame], max_delta_ns: int) -> MarkerFrame | None:
    if not marker_frames:
        return None

    times = [m.timestamp_ns for m in marker_frames]
    insert_at = bisect_left(times, timestamp_ns)
    candidates = []
    if insert_at < len(marker_frames):
        candidates.append(marker_frames[insert_at])
    if insert_at > 0:
        candidates.append(marker_frames[insert_at - 1])

    if not candidates:
        return None

    best = min(candidates, key=lambda m: abs(m.timestamp_ns - timestamp_ns))
    if abs(best.timestamp_ns - timestamp_ns) > max_delta_ns:
        return None
    return best


def export_frames_and_collect_markers(
    bag: Path,
    cloud_topic: str,
    boxes_topic: str | None,
    class_source_topic: str | None,
    out_dir: Path,
    stride: int,
    max_frames: int | None,
    tf_topics: list[str],
    add_ego_pose: bool,
    world_frame: str,
    sensor_frame: str | None,
    max_tf_delta_ns: int,
) -> tuple[list[FrameExport], list[MarkerFrame], list[MarkerFrame], TfBuffer]:
    frames: list[FrameExport] = []
    marker_frames: list[MarkerFrame] = []
    class_source_frames: list[MarkerFrame] = []
    tf_buffer = TfBuffer()
    seen_clouds = 0

    topics_to_read = {cloud_topic}
    if boxes_topic:
        topics_to_read.add(boxes_topic)
    if class_source_topic:
        topics_to_read.add(class_source_topic)
    if add_ego_pose:
        topics_to_read.update(tf_topics)

    for topic, msg, bag_timestamp_ns in iter_bag_messages(bag, topics_to_read=topics_to_read):
        if add_ego_pose and topic in tf_topics:
            tf_buffer.add_message(topic, msg, bag_timestamp_ns)
            continue

        if boxes_topic and topic == boxes_topic:
            marker_frames.append(
                MarkerFrame(
                    timestamp_ns=marker_array_stamp_ns(msg, bag_timestamp_ns),
                    msg=msg,
                    frame_id=marker_array_frame_id(msg),
                )
            )
        if class_source_topic and topic == class_source_topic:
            class_source_frames.append(
                MarkerFrame(
                    timestamp_ns=marker_array_stamp_ns(msg, bag_timestamp_ns),
                    msg=msg,
                    frame_id=marker_array_frame_id(msg),
                )
            )
        if (boxes_topic and topic == boxes_topic) or (class_source_topic and topic == class_source_topic):
            continue

        if topic != cloud_topic:
            continue

        seen_clouds += 1
        if stride > 1 and ((seen_clouds - 1) % stride) != 0:
            continue

        frame_index = len(frames)
        timestamp_ns = message_stamp_ns(msg, bag_timestamp_ns)
        xyzi = pointcloud2_to_xyzi(msg)
        frame_name = f"frame_{frame_index:06d}_{timestamp_ns}"
        file_path = out_dir / f"{frame_name}.bin"
        write_binary_xyzi(file_path, xyzi)

        frames.append(
            FrameExport(
                index=frame_index,
                timestamp_ns=timestamp_ns,
                file_path=file_path,
                name=frame_name,
                bounds=bounds_from_xyzi(xyzi),
                frame_id=message_frame_id(msg),
            )
        )

        if max_frames is not None and len(frames) >= max_frames:
            break

    marker_frames.sort(key=lambda m: m.timestamp_ns)
    class_source_frames.sort(key=lambda m: m.timestamp_ns)
    tf_buffer.sort()

    if add_ego_pose:
        target_frame = normalize_frame_id(world_frame)
        explicit_sensor_frame = normalize_frame_id(sensor_frame) if sensor_frame else None
        missing_pose_frames: list[FrameExport] = []

        for frame in frames:
            source_frame = explicit_sensor_frame or normalize_frame_id(frame.frame_id)
            pose = tf_buffer.lookup_pose(
                target_frame=target_frame,
                source_frame=source_frame,
                timestamp_ns=frame.timestamp_ns,
                max_delta_ns=max_tf_delta_ns,
            )
            if pose is None:
                missing_pose_frames.append(frame)
                continue
            frame.ego_pose = segments_ego_pose(pose)

        if missing_pose_frames:
            available = ", ".join(sorted(tf_buffer.available_frames())) or "none"
            first = missing_pose_frames[0]
            raise RuntimeError(
                "Could not compute Segments ego_pose for "
                f"{len(missing_pose_frames)}/{len(frames)} frame(s). "
                f"First missing frame: {first.name}, cloud frame_id={first.frame_id!r}. "
                f"Configured world_frame={target_frame!r}, sensor_frame={explicit_sensor_frame!r}. "
                f"Available TF frames: {available}. "
                "Either set rosbag.sensor_frame to the lidar frame that exists in TF, "
                "increase upload.max_tf_delta_ms, or set upload.add_ego_pose: false."
            )

    return frames, marker_frames, class_source_frames, tf_buffer


def build_sequence_attributes(frames: list[FrameExport], include_bounds: bool) -> dict[str, Any]:
    attributes_frames = []
    for frame in frames:
        if not frame.url:
            raise ValueError(f"Frame {frame.name} has no uploaded URL")
        item: dict[str, Any] = {
            "pcd": {
                "url": frame.url,
                "type": "binary-xyzi",
            },
            "name": frame.name,
            "timestamp": str(frame.timestamp_ns),
        }
        if frame.ego_pose is not None:
            item["ego_pose"] = frame.ego_pose
        if include_bounds and frame.bounds:
            item["bounds"] = frame.bounds
        attributes_frames.append(item)
    return {"frames": attributes_frames}


def build_sequence_cuboid_label(
    frames: list[FrameExport],
    marker_frames: list[MarkerFrame],
    class_source_frames: list[MarkerFrame],
    max_label_time_delta_ns: int,
    category_id: int,
    class_id_to_category_id: dict[int, int],
    max_class_match_distance_m: float,
    require_cube_markers: bool,
) -> dict[str, Any]:
    track_ids = TrackIdMapper()
    label_frames = []
    track_class_votes: dict[int, dict[int, int]] = {}
    all_annotations: list[dict[str, Any]] = []

    for frame in frames:
        marker_frame = nearest_marker_frame(
            frame.timestamp_ns,
            marker_frames,
            max_label_time_delta_ns,
        )
        annotations = []
        if marker_frame is not None:
            marker_label_lookup = build_marker_label_lookup(marker_frame.msg)
            class_source_entries: list[DetectionClassEntry] = []
            class_source_frame = nearest_marker_frame(
                frame.timestamp_ns,
                class_source_frames,
                max_label_time_delta_ns,
            )
            if class_source_frame is not None:
                class_source_entries = build_detection_class_entries(class_source_frame.msg)

            for marker in getattr(marker_frame.msg, "markers", []):
                ann = marker_to_segments_cuboid(
                    marker=marker,
                    track_ids=track_ids,
                    default_category_id=category_id,
                    marker_label_lookup=marker_label_lookup,
                    class_id_to_category_id=class_id_to_category_id,
                    class_source_entries=class_source_entries,
                    max_class_match_distance_m=max_class_match_distance_m,
                    require_cube_marker=require_cube_markers,
                )
                if ann is not None:
                    ros_class_id = ann.get("attributes", {}).get("ros_class_id")
                    if ros_class_id is not None:
                        ros_track_id = int(ann["track_id"])
                        ros_class_id = int(ros_class_id)
                        votes = track_class_votes.setdefault(ros_track_id, {})
                        votes[ros_class_id] = votes.get(ros_class_id, 0) + 1
                    all_annotations.append(ann)
                    annotations.append(ann)

        label_frames.append(
            {
                "annotations": annotations,
                "timestamp": str(frame.timestamp_ns),
            }
        )

    track_class_by_id = {
        track_id: max(class_votes.items(), key=lambda item: item[1])[0]
        for track_id, class_votes in track_class_votes.items()
        if class_votes
    }
    for ann in all_annotations:
        ros_track_id = int(ann["track_id"])
        if ros_track_id not in track_class_by_id:
            continue
        ros_class_id = int(track_class_by_id[ros_track_id])
        ann["category_id"] = int(class_id_to_category_id.get(ros_class_id, category_id))
        ann.setdefault("attributes", {})["ros_class_id"] = ros_class_id

    return {
        "format_version": "0.1",
        "frames": label_frames,
    }


def validate_label_frame_timestamps(frames: list[FrameExport], label_attrs: dict[str, Any]) -> None:
    label_frames = label_attrs.get("frames", [])
    if len(label_frames) != len(frames):
        raise RuntimeError(
            "Label frame count does not match pointcloud frame count: "
            f"{len(label_frames)} labels vs {len(frames)} pointclouds"
        )

    mismatches: list[str] = []
    for index, (frame, label_frame) in enumerate(zip(frames, label_frames)):
        label_timestamp = label_frame.get("timestamp")
        if label_timestamp is None:
            mismatches.append(f"frame {index}: missing label timestamp, expected {frame.timestamp_ns}")
            continue
        if str(label_timestamp) != str(frame.timestamp_ns):
            mismatches.append(
                f"frame {index}: label timestamp {label_timestamp}, pointcloud timestamp {frame.timestamp_ns}"
            )

    if mismatches:
        preview = "; ".join(mismatches[:5])
        raise RuntimeError(
            "Label frame timestamps do not match pointcloud frame timestamps. "
            f"First mismatch(es): {preview}"
        )

    print(f"Label frame timestamp check passed for {len(frames)} frame(s)")


def annotation_summary(label_attrs: dict[str, Any]) -> dict[str, Any]:
    frames = label_attrs.get("frames", [])
    per_frame = [len(frame.get("annotations", [])) for frame in frames]
    by_category: dict[int, int] = {}
    by_ros_class: dict[int, int] = {}
    for frame in frames:
        for ann in frame.get("annotations", []):
            category_id = int(ann.get("category_id", -1))
            by_category[category_id] = by_category.get(category_id, 0) + 1
            ros_class_id = ann.get("attributes", {}).get("ros_class_id")
            if ros_class_id is not None:
                ros_class_id = int(ros_class_id)
                by_ros_class[ros_class_id] = by_ros_class.get(ros_class_id, 0) + 1
    return {
        "frames": len(frames),
        "per_frame": per_frame,
        "total": sum(per_frame),
        "by_category": dict(sorted(by_category.items())),
        "by_ros_class": dict(sorted(by_ros_class.items())),
    }


def upload_frame_assets(client: Any, frames: list[FrameExport]) -> None:
    for idx, frame in enumerate(frames, start=1):
        print(f"Uploading frame asset {idx}/{len(frames)}: {frame.file_path.name}")
        with frame.file_path.open("rb") as file_obj:
            asset = client.upload_asset(file_obj, frame.file_path.name)
        frame.url = asset.url


def parse_metadata_json(value: str | None) -> dict[str, Any]:
    if not value:
        return {}
    if value.startswith("@"):
        return json.loads(Path(value[1:]).read_text())
    return json.loads(value)


def make_default_task_attributes(category_name: str, category_id: int) -> dict[str, Any]:
    return {
        "format_version": "0.1",
        "categories": DEFAULT_SEGMENTS_CATEGORIES,
    }


def split_dataset_identifier(dataset: str, organization: str | None) -> tuple[str | None, str]:
    dataset = dataset.strip()
    if "/" in dataset:
        owner, name = dataset.split("/", 1)
        return owner.strip() or organization, name.strip()
    return organization, dataset


def dataset_identifier(args: argparse.Namespace) -> str:
    owner, name = split_dataset_identifier(args.dataset, args.organization)
    return f"{owner}/{name}" if owner else name


def ensure_dataset(args: argparse.Namespace, client: Any) -> str:
    ds_id = dataset_identifier(args)
    try:
        client.get_dataset(ds_id)
        print(f"Segments.ai dataset exists: {ds_id}")
        return ds_id
    except NotFoundError:
        pass

    if not args.create_dataset:
        raise RuntimeError(
            f"Segments.ai dataset does not exist or is not visible to this API key: {ds_id}. "
            "Set segments_ai.create_dataset: true to create it automatically, or fix segments_ai.dataset."
        )

    owner, name = split_dataset_identifier(args.dataset, args.organization)
    if not name:
        raise ValueError(f"Invalid Segments.ai dataset name: {args.dataset!r}")

    print(f"Creating Segments.ai dataset: {ds_id}")
    try:
        client.add_dataset(
            name=name,
            description=args.dataset_description,
            task_type="pointcloud-cuboid-sequence",
            task_attributes=make_default_task_attributes(args.category_name, args.category_id),
            organization=owner,
            enable_interpolation=True,
            enable_same_dimensions_track_constraint=False,
            enable_3d_cuboid_rotation=False,
        )
    except AlreadyExistsError:
        print(f"Segments.ai dataset was created by another process: {ds_id}")

    client.get_dataset(ds_id)
    return ds_id


def ensure_labelset(args: argparse.Namespace, client: Any, ds_id: str) -> None:
    if not args.upload_labels:
        return
    try:
        client.get_labelset(ds_id, args.labelset)
        print(f"Segments.ai labelset exists: {args.labelset}")
        return
    except NotFoundError:
        pass

    print(f"Creating Segments.ai labelset: {args.labelset}")
    try:
        client.add_labelset(ds_id, args.labelset)
    except AlreadyExistsError:
        print(f"Segments.ai labelset was created by another process: {args.labelset}")


def ensure_sample_absent(args: argparse.Namespace, client: Any, ds_id: str) -> None:
    samples = client.get_samples(ds_id, name=args.sample_name, per_page=1)
    if samples:
        sample = samples[0]
        sample_uuid = getattr(sample, "uuid", "<unknown>")
        raise RuntimeError(
            f"Segments.ai sample already exists in {ds_id}: {args.sample_name} "
            f"(uuid={sample_uuid}). Use a new pipeline run_stamp/sample name."
        )


def build_parser_with_config() -> argparse.ArgumentParser:
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument(
        "--config",
        default=None,
        help="Path to YAML config. Defaults to package config/segments_upload.yaml",
    )
    pre_args, _ = pre_parser.parse_known_args()

    config_path = Path(pre_args.config).expanduser() if pre_args.config else None
    config = flatten_upload_config(load_config_file(config_path))

    parser = argparse.ArgumentParser(parents=[pre_parser])
    parser.add_argument("--bag", default=config.get("bag"), type=Path, help="ROS 2 bag directory or MCAP file path")
    parser.add_argument("--dataset", default=config.get("dataset"), help="Segments dataset identifier")
    parser.add_argument("--sample-name", default=config.get("sample_name"))
    parser.add_argument("--cloud-topic", default=config.get("cloud_topic"))
    parser.add_argument("--boxes-topic", default=config.get("boxes_topic"))
    parser.add_argument("--class-source-topic", default=config.get("class_source_topic"))
    parser.add_argument("--tf-topics", nargs="+", default=config.get("tf_topics", ["/tf", "/tf_static"]))
    parser.add_argument("--world-frame", default=config.get("world_frame", "map"))
    parser.add_argument("--sensor-frame", default=config.get("sensor_frame"))
    parser.add_argument(
        "--api-key-file",
        default=config.get("api_key_file"),
        help="Path to a text file containing only the Segments.ai API key.",
    )
    parser.add_argument("--labelset", default=config.get("labelset", "ground-truth"))
    parser.add_argument("--stride", type=int, default=config.get("stride", 1), help="Export every Nth point cloud frame")
    parser.add_argument("--max-frames", type=int, default=config.get("max_frames"))
    parser.add_argument("--max-label-delta-ms", type=float, default=config.get("max_label_delta_ms", 100.0))
    parser.add_argument("--max-tf-delta-ms", type=float, default=config.get("max_tf_delta_ms", 250.0))
    parser.add_argument(
        "--max-class-match-distance-m",
        type=float,
        default=config.get("max_class_match_distance_m", 3.0),
    )
    parser.add_argument("--category-id", type=int, default=config.get("category_id", 14))
    parser.add_argument("--category-name", default="unknown")
    parser.add_argument("--keep-export-dir", type=Path, default=None)
    parser.add_argument("--metadata-json", default=None, help="JSON string, or @path/to/metadata.json")
    parser.add_argument("--raw-bag-url", default=None, help="Optional URL to the original MCAP/bag for traceability")
    parser.add_argument("--allow-non-cube-markers", action="store_true")

    parser.add_argument("--include-bounds", dest="include_bounds", action="store_true", default=config.get("include_bounds", True))
    parser.add_argument("--no-include-bounds", dest="include_bounds", action="store_false")
    parser.add_argument("--upload-labels", dest="upload_labels", action="store_true", default=config.get("upload_labels", True))
    parser.add_argument("--no-upload-labels", dest="upload_labels", action="store_false")
    parser.add_argument("--add-ego-pose", dest="add_ego_pose", action="store_true", default=config.get("add_ego_pose", False))
    parser.add_argument("--no-add-ego-pose", dest="add_ego_pose", action="store_false")
    parser.add_argument("--dry-run", dest="dry_run", action="store_true", default=config.get("dry_run", False))
    parser.add_argument("--no-dry-run", dest="dry_run", action="store_false")
    parser.add_argument("--create-dataset", dest="create_dataset", action="store_true", default=config.get("create_dataset", False))
    parser.add_argument("--no-create-dataset", dest="create_dataset", action="store_false")

    parser.add_argument("--organization", default=config.get("organization"))
    parser.add_argument("--dataset-description", default=config.get("dataset_description"))
    parser.add_argument(
        "--class-map-json",
        default=class_map_to_json(config.get("class_map")),
        help="JSON mapping from ROS class IDs to Segments category IDs",
    )
    return parser


def main() -> int:
    parser = build_parser_with_config()
    args = parser.parse_args()

    if args.bag is None:
        raise ValueError("Missing bag path. Set rosbag.bag in YAML or pass --bag")
    args.bag = Path(args.bag).expanduser()

    if not args.dataset:
        raise ValueError("Missing dataset. Set segments_ai.dataset in YAML or pass --dataset")
    if not args.sample_name:
        raise ValueError("Missing sample name. Set segments_ai.sample_name in YAML or pass --sample-name")
    if not args.bag.exists():
        raise FileNotFoundError(args.bag)
    if args.stride < 1:
        raise ValueError("--stride must be >= 1")
    if args.max_tf_delta_ms < 0:
        raise ValueError("--max-tf-delta-ms must be >= 0")
    if args.max_class_match_distance_m < 0:
        raise ValueError("--max-class-match-distance-m must be >= 0")
    if args.dry_run:
        try:
            args.api_key = resolve_api_key(args.api_key_file)
        except (FileNotFoundError, ValueError) as exc:
            args.api_key = None
            print(f"WARNING: API key was not loaded during dry run: {exc}")
    else:
        args.api_key = resolve_api_key(args.api_key_file)
        if not args.api_key:
            raise ValueError(
                "No Segments.ai API key found. Create a one-line key file and set "
                "segments_ai.api_key_file in YAML, or pass --api-key-file."
            )

    args.tf_topics = [topic for topic in args.tf_topics if topic]
    validate_rosbag_topics(
        bag=args.bag,
        cloud_topic=args.cloud_topic,
        boxes_topic=args.boxes_topic if args.upload_labels else None,
        class_source_topic=args.class_source_topic if args.upload_labels else None,
        tf_topics=args.tf_topics,
        add_ego_pose=args.add_ego_pose,
    )

    class_id_to_category_id = parse_class_map_json(args.class_map_json)
    print_class_map(class_id_to_category_id)

    client = None
    ds_id = None
    if not args.dry_run:
        client = SegmentsClient(args.api_key)
        ds_id = ensure_dataset(args, client)
        ensure_labelset(args, client, ds_id)
        ensure_sample_absent(args, client, ds_id)

    temp_dir = None
    if args.keep_export_dir:
        export_dir = Path(args.keep_export_dir).expanduser()
        export_dir.mkdir(parents=True, exist_ok=True)
    else:
        temp_dir = tempfile.mkdtemp(prefix="segments_ros2_mcap_")
        export_dir = Path(temp_dir)

    try:
        print(f"Exporting point clouds from {args.cloud_topic} to {export_dir}")
        frames, marker_frames, class_source_frames, tf_buffer = export_frames_and_collect_markers(
            bag=args.bag,
            cloud_topic=args.cloud_topic,
            boxes_topic=args.boxes_topic if args.upload_labels else None,
            class_source_topic=args.class_source_topic if args.upload_labels else None,
            out_dir=export_dir,
            stride=args.stride,
            max_frames=args.max_frames,
            tf_topics=args.tf_topics,
            add_ego_pose=args.add_ego_pose,
            world_frame=args.world_frame,
            sensor_frame=args.sensor_frame,
            max_tf_delta_ns=int(args.max_tf_delta_ms * 1_000_000),
        )

        if not frames:
            raise RuntimeError(f"No point cloud frames were exported from topic {args.cloud_topic}")

        print(f"Exported {len(frames)} frame(s)")
        print(f"PointCloud2 frame_id(s): {sorted_unique(frame.frame_id for frame in frames)}")
        if args.add_ego_pose:
            ego_pose_count = sum(1 for frame in frames if frame.ego_pose is not None)
            print(f"Collected TF message counts: {tf_buffer.message_counts}")
            print(f"Computed Segments ego_pose for {ego_pose_count}/{len(frames)} frame(s)")
        if args.upload_labels:
            print(f"Collected {len(marker_frames)} MarkerArray message(s) from {args.boxes_topic}")
            print(f"MarkerArray frame_id(s): {sorted_unique(marker.frame_id for marker in marker_frames)}")
            if marker_frames:
                print("First MarkerArray summary:")
                print(json.dumps(marker_array_summary(marker_frames[0].msg), indent=2))
            if args.class_source_topic:
                print(
                    f"Collected {len(class_source_frames)} class-source MarkerArray message(s) "
                    f"from {args.class_source_topic}"
                )
                if class_source_frames:
                    first_class_entries = build_detection_class_entries(class_source_frames[0].msg)
                    first_class_counts: dict[int, int] = {}
                    for entry in first_class_entries:
                        first_class_counts[entry.ros_class_id] = first_class_counts.get(entry.ros_class_id, 0) + 1
                    print(f"First class-source ROS class counts: {dict(sorted(first_class_counts.items()))}")

        label_attrs = None
        if args.upload_labels:
            label_attrs = build_sequence_cuboid_label(
                frames=frames,
                marker_frames=marker_frames,
                class_source_frames=class_source_frames,
                max_label_time_delta_ns=int(args.max_label_delta_ms * 1_000_000),
                category_id=args.category_id,
                class_id_to_category_id=class_id_to_category_id,
                max_class_match_distance_m=args.max_class_match_distance_m,
                require_cube_markers=not args.allow_non_cube_markers,
            )
            validate_label_frame_timestamps(frames, label_attrs)
            summary = annotation_summary(label_attrs)
            print(f"Prepared {summary['total']} cuboid annotation(s)")
            print(f"Annotations per frame: {summary['per_frame']}")
            print(f"Annotations by ROS class ID: {summary['by_ros_class']}")
            print(f"Annotations by Segments category ID: {summary['by_category']}")

        if args.dry_run:
            print("Dry run complete. No assets, samples, or labels were uploaded.")
            print(f"First frame file: {frames[0].file_path}")
            return 0

        assert client is not None
        assert ds_id is not None

        upload_frame_assets(client, frames)
        attributes = build_sequence_attributes(frames, include_bounds=args.include_bounds)

        metadata = {
            "source_bag": str(args.bag),
            "cloud_topic": args.cloud_topic,
            "boxes_topic": args.boxes_topic,
            "tf_topics": args.tf_topics,
            "world_frame": args.world_frame,
            "sensor_frame": args.sensor_frame,
            "pointcloud_frame_ids": sorted_unique(frame.frame_id for frame in frames),
            "marker_frame_ids": sorted_unique(marker.frame_id for marker in marker_frames),
            "add_ego_pose": args.add_ego_pose,
            "stride": args.stride,
            "frame_count": len(frames),
            "ros_class_to_segments_category_id": class_id_to_category_id,
        }
        metadata.update(parse_metadata_json(args.metadata_json))
        if args.raw_bag_url:
            metadata["raw_bag_url"] = args.raw_bag_url

        print(f"Creating Segments.ai sample {args.sample_name} in {ds_id}")
        sample = client.add_sample(ds_id, args.sample_name, attributes, metadata=metadata)
        print(f"Created sample UUID: {sample.uuid}")

        if args.upload_labels:
            assert label_attrs is not None
            total_annotations = annotation_summary(label_attrs)["total"]
            print(f"Uploading {total_annotations} cuboid annotation(s) to labelset {args.labelset}")
            if LabelStatus is not None:
                client.add_label(sample.uuid, args.labelset, label_attrs, label_status=LabelStatus.PRELABELED)
            else:
                client.add_label(sample.uuid, args.labelset, label_attrs)

        print("Done")
        return 0

    finally:
        if temp_dir:
            shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
