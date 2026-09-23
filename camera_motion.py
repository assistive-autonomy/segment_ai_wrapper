"""Camera poses at exposure time, expressed in a deskewed LiDAR frame.

Association selects records; it does not calibrate exposure times. This rig's
cameras trigger at their viewing directions in the top-LiDAR rotation. Measure
that phase in the deskewer's time base instead of treating image headers as
exposure times. No pixels, LiDAR points, or source stamps are changed.
"""

from __future__ import annotations

import math
from typing import Any
from dataclasses import dataclass

import numpy as np

from lidar_deskew import PoseTrajectory, RigidTransform


CAMERA_MOTION_METHOD = "fastlio_camera_scan_phase_v1"


@dataclass(frozen=True)
class ScanPhase:
    """Measured encoder phase in the same relative time base as the deskewer."""

    angle_at_zero: float
    radians_per_ns: float
    rms_error_radians: float

    @property
    def period_ns(self) -> float:
        return 2 * math.pi / abs(self.radians_per_ns)

    def offset_ns(self, direction: np.ndarray) -> float:
        angle = math.atan2(float(direction[1]), float(direction[0]))
        return ((angle - self.angle_at_zero) / self.radians_per_ns) % self.period_ns


def fit_scan_phase(xyz: Any, offsets_ns: Any) -> ScanPhase:
    """Fit rotation to time-binned native (NOT deskewed) top-LiDAR azimuths.

    A 1 ms circular mean avoids return density bias and handles both rotation
    directions, nonmonotonic packet order, and scans crossing the +/-pi seam.
    Reject incomplete/nonspinning/corrupt scans instead of guessing a delay.
    """
    xyz = np.asarray(xyz)
    times = np.asarray(offsets_ns, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] < 3 or times.shape != (len(xyz),):
        raise ValueError("scan phase points/times do not align")
    good = np.isfinite(xyz[:, :3]).all(axis=1) & np.isfinite(times)
    good &= np.hypot(xyz[:, 0], xyz[:, 1]) > 1.0
    if good.sum() < 100:
        raise ValueError("insufficient top-LiDAR points for scan phase")
    t = times[good]
    if t.min() < 0 or t.max() > 200_000_000:
        raise ValueError("scan phase requires normalized relative point times")
    a = np.arctan2(xyz[good, 1], xyz[good, 0])
    bins = (t // 1_000_000).astype(np.int64)
    count = np.bincount(bins)
    valid = count >= 10
    if valid.sum() < 40:
        raise ValueError("insufficient angular coverage for scan phase")
    time_means = np.bincount(bins, weights=t)[valid] / count[valid]
    angles = np.unwrap(np.arctan2(
        np.bincount(bins, weights=np.sin(a))[valid],
        np.bincount(bins, weights=np.cos(a))[valid],
    ))
    # Milliseconds keep the linear solve well conditioned.
    slope, intercept = np.polyfit(time_means / 1e6, angles, 1)
    error = float(np.sqrt(np.mean((angles - (intercept + slope * time_means / 1e6)) ** 2)))
    if abs(slope) < 1e-8:
        raise ValueError("top LiDAR is not rotating")
    model = ScanPhase(float(intercept), float(slope / 1e6), error)
    if not 50_000_000 <= model.period_ns <= 200_000_000:
        raise ValueError("top-LiDAR rotation period outside 50..200 ms")
    if time_means[-1] - time_means[0] < 0.85 * model.period_ns:
        raise ValueError("top-LiDAR scan covers less than 85% of a rotation")
    if error > math.radians(1):
        raise ValueError("top-LiDAR time/azimuth fit exceeds one degree RMS")
    return model


def capture_offsets_from_scan_phase(
    scans: list[ScanPhase],
    top_from_cameras: dict[str, RigidTransform],
    association_offsets_ns: dict[str, int],
) -> tuple[dict[str, int], dict[str, Any]]:
    """Resolve boresight-trigger phases without assuming a 20 ms clock bias.

    The calibrated rig triggers each camera as the top LiDAR passes its viewing
    direction. Association offsets select messages, NOT exposure times. Their
    relative spacing only resolves the rotation-cycle ambiguity at the rear
    scan seam; the common header bias is measured, never subtracted globally.
    """
    if not scans or set(top_from_cameras) != set(association_offsets_ns):
        raise ValueError("scan phase needs all camera transforms and association offsets")
    period = float(np.median([s.period_ns for s in scans]))
    if max(abs(s.period_ns - period) for s in scans) > 0.02 * period:
        raise ValueError("top-LiDAR rotation period is not stable within 2%")
    phases = {}
    for name, transform in top_from_cameras.items():
        direction = RigidTransform(np.zeros(3), transform.quaternion_xyzw).apply([0, 0, 1])
        if np.hypot(direction[0], direction[1]) < 0.5:
            raise ValueError(f"camera {name} has no horizontal trigger direction")
        values = np.array([s.offset_ns(direction) / s.period_ns * 2 * math.pi for s in scans])
        mean = math.atan2(float(np.sin(values).mean()), float(np.cos(values).mean()))
        deviations = np.angle(np.exp(1j * (values - mean))) * period / (2 * math.pi)
        if np.max(np.abs(deviations)) > 2_000_000:
            raise ValueError(f"camera {name} scan phase varies by more than 2 ms")
        phases[name] = (mean % (2 * math.pi)) * period / (2 * math.pi)
    biases = np.array([association_offsets_ns[n] - phases[n] for n in phases])
    circular_bias = np.exp(2j * math.pi * biases / period).mean()
    if abs(circular_bias) < 0.95:
        raise ValueError("camera association offsets disagree with boresight trigger phases")
    bias = float(np.angle(circular_bias) * period / (2 * math.pi))
    offsets = {n: int(round(p + round((association_offsets_ns[n] - bias - p) / period) * period))
               for n, p in phases.items()}
    if max(abs(association_offsets_ns[n] - offsets[n] - bias) for n in offsets) > 3_000_000:
        raise ValueError("camera header/scan-phase residual exceeds 3 ms")
    return offsets, {
        "method": CAMERA_MOTION_METHOD,
        "trigger_model": "top_lidar_crosses_camera_optical_azimuth",
        "scan_count": len(scans),
        "rotation_period_ns": int(round(period)),
        "maximum_phase_fit_rms_degrees": math.degrees(max(s.rms_error_radians for s in scans)),
        "association_header_offsets_ns": association_offsets_ns,
        "capture_offsets_ns": offsets,
        "observed_common_header_bias_ns": int(round(bias)),
    }


def scan_phase_from_message(message: Any) -> ScanPhase:
    # Use exactly the signed-time interpretation/normalization of the deskewer.
    from lidar_deskew import _field, _field_values
    if message.is_bigendian or message.row_step != message.width * message.point_step:
        raise ValueError("unsupported top-LiDAR point layout for camera phase")
    count = int(message.width) * int(message.height)
    source = memoryview(message.data)
    xyz = np.column_stack([
        _field_values(message, source, _field(message, axis, 7), count)
        for axis in ("x", "y", "z")
    ])
    times = _field_values(message, source, _field(message, "time_stamp", 6), count, "i4").astype(np.int64)
    return fit_scan_phase(xyz, times - times.min())


def build_camera_motion(
    scans: list[ScanPhase],
    top_from_cameras: dict[str, RigidTransform],
    association_offsets_ns: dict[str, int],
    image_stamps_ns: dict[str, list[int]],
    body_from_top: RigidTransform,
    trajectory: PoseTrajectory,
    max_extrapolation_ns: int,
    max_startup_hold_ns: int,
) -> dict[str, Any]:
    offsets, contract = capture_offsets_from_scan_phase(
        scans, top_from_cameras, association_offsets_ns
    )
    camera_poses = {}
    for name, transform in top_from_cameras.items():
        body_from_camera = body_from_top.compose(transform)
        stamps = [capture_stamp_ns(s, association_offsets_ns[name], offsets[name])
                  for s in image_stamps_ns[name]]
        poses = []
        held_count = 0
        for stamp in stamps:
            pose, held = pose_at_exposure(trajectory, stamp, max_extrapolation_ns, max_startup_hold_ns)
            poses.append(transform_dict(pose.compose(body_from_camera)))
            held_count += int(held)
        camera_poses[name] = {
            "exposure_timestamps_ns": stamps,
            "map_from_camera": poses,
            "startup_held_frames": held_count,
        }
    contract["cameras"] = camera_poses
    return contract


def camera_extrinsic_at_frame(lidar_ego_pose: dict, motion: dict, camera: str, index: int) -> dict:
    return transform_dict(pose_from_dict(lidar_ego_pose).inverse().compose(
        transform_from_dict(motion["cameras"][camera]["map_from_camera"][index])
    ))


def capture_stamp_ns(
    image_header_ns: int, association_header_offset_ns: int, capture_offset_ns: int
) -> int:
    """Convert the selected image's clock using calibrated association timing.

    This is equivalent to reference + capture_offset + association residual.
    Using the image stamp preserves skipped/reused source records: the same
    physical image has one pose even if several groups reference that image.
    """
    return int(image_header_ns) - int(association_header_offset_ns) + int(capture_offset_ns)


def pose_at_exposure(
    trajectory: PoseTrajectory,
    stamp_ns: int,
    max_extrapolation_ns: int,
    max_startup_hold_ns: int,
) -> tuple[RigidTransform, bool]:
    """Use the same bounded trajectory/startup policy as LiDAR deskewing."""
    stamp_ns = int(stamp_ns)
    held = False
    leading = trajectory.first_stamp_ns - stamp_ns
    if leading > max_extrapolation_ns:
        if leading > max_startup_hold_ns or not trajectory.has_stationary_start():
            raise ValueError("camera exposure precedes the validated FastLIO trajectory")
        stamp_ns = trajectory.first_stamp_ns
        held = True
    return trajectory.sample_pose(stamp_ns, max_extrapolation_ns), held


def pose_from_dict(value: dict[str, Any]) -> RigidTransform:
    return RigidTransform(
        np.asarray([value["position"][axis] for axis in ("x", "y", "z")]),
        np.asarray([value["heading"][axis] for axis in ("qx", "qy", "qz", "qw")]),
    )


def transform_from_dict(value: dict[str, Any]) -> RigidTransform:
    return RigidTransform(
        np.asarray([value["translation"][axis] for axis in ("x", "y", "z")]),
        np.asarray([value["rotation"][axis] for axis in ("qx", "qy", "qz", "qw")]),
    )


def transform_dict(value: RigidTransform) -> dict[str, Any]:
    return {
        "translation": dict(zip(("x", "y", "z"), map(float, value.translation))),
        "rotation": dict(zip(("qx", "qy", "qz", "qw"), map(float, value.quaternion_xyzw))),
    }


def exposure_extrinsics(
    map_from_lidar_reference: RigidTransform,
    map_from_body_exposure: RigidTransform,
    body_from_rectified_camera: RigidTransform,
) -> dict[str, Any]:
    """T_lidar(ref)_camera(exposure) = inv(T_map_lidar(ref)) T_map_camera(exposure)."""
    return transform_dict(
        map_from_lidar_reference.inverse().compose(
            map_from_body_exposure.compose(body_from_rectified_camera)
        )
    )
