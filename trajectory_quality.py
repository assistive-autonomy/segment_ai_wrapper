"""Conservatively check FAST_LIO rotation against the recorded body gyroscope.

This checks gross trajectory corruption, not localization accuracy. In
particular, a moving bag must not initialize a physical turn rate as gyro bias.
No ROS messages or absolute heading calibration are needed: compare relative
rotations in covered windows after the bootstrap interval.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from lidar_deskew import PoseTrajectory, _multiply_quaternions


_BOOTSTRAP_NS = 500_000_000
_MINIMUM_COVERAGE_NS = 2_000_000_000
_MAXIMUM_IMU_GAP_NS = 100_000_000
_MAXIMUM_COMPARISON_WINDOW_NS = 10_000_000_000


def _not_checked(reason: str, **metrics: Any) -> dict[str, Any]:
    return {"checked": False, "reason_not_checked": reason, **metrics}


def _rotation_increment(rotation_vector: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(rotation_vector))
    if angle < 1e-12:
        # The multiply helper normalizes the resulting quaternion.
        return np.asarray((*map(float, rotation_vector * 0.5), 1.0))
    return np.asarray(
        (*map(float, rotation_vector * (math.sin(angle * 0.5) / angle)),
         math.cos(angle * 0.5))
    )


def validate_gyro_motion(
    trajectory: PoseTrajectory,
    imu_stamps_ns: Any,
    angular_velocities_body: Any,
    max_disagreement_degrees: float = 30.0,
) -> dict[str, Any]:
    """Reject gross relative-rotation disagreement with the body gyroscope.

    Angular velocities must be in the same body frame as ``trajectory`` and in
    radians per second. Integrate trapezoidal body-rate increments on the right
    of the current quaternion, including every trajectory comparison time.
    Compare overlapping windows of 2..10 seconds, so a small factory gyro bias
    does not accumulate for an entire long recording and cause a false alarm.
    A sparse, missing, or short IMU overlap is reported as unchecked; it is never
    replaced with guessed motion. Translation and independently moving objects
    are outside this check.
    """
    if not isinstance(trajectory, PoseTrajectory):
        raise TypeError("trajectory must be a PoseTrajectory")
    threshold = float(max_disagreement_degrees)
    if not math.isfinite(threshold) or not 0.0 < threshold <= 180.0:
        raise ValueError("max_disagreement_degrees must be finite and in (0, 180]")
    stamps = np.asarray(imu_stamps_ns, dtype=np.int64)
    rates = np.asarray(angular_velocities_body, dtype=np.float64)
    if stamps.ndim != 1:
        raise ValueError("IMU timestamps must be one-dimensional")
    if not len(stamps) and rates.size == 0:
        return _not_checked("no recorded IMU samples")
    if rates.shape != (len(stamps), 3):
        raise ValueError("IMU body angular velocities must have shape (N, 3)")
    if not np.isfinite(rates).all():
        raise ValueError("IMU body angular velocities contain non-finite values")

    order = np.argsort(stamps, kind="stable")
    stamps = stamps[order]
    rates = rates[order]
    repeated = np.flatnonzero(np.diff(stamps) == 0)
    for index in repeated:
        if not np.allclose(rates[index], rates[index + 1], atol=1e-12, rtol=0.0):
            raise ValueError(f"conflicting duplicate IMU timestamp {int(stamps[index])}")
    unique = np.r_[True, np.diff(stamps) != 0]
    stamps = stamps[unique]
    rates = rates[unique]
    if len(stamps) < 2:
        return _not_checked("fewer than two unique recorded IMU samples")

    first = max(trajectory.first_stamp_ns + _BOOTSTRAP_NS, int(stamps[0]))
    last = min(trajectory.last_stamp_ns, int(stamps[-1]))
    covered = np.flatnonzero(
        (trajectory.stamps_ns >= first) & (trajectory.stamps_ns <= last)
    )
    if len(covered) < 2:
        return _not_checked("no trajectory overlap after the 0.5 s bootstrap interval")
    anchor = int(trajectory.stamps_ns[covered[0]])
    end = int(trajectory.stamps_ns[covered[-1]])
    duration = end - anchor
    if duration < _MINIMUM_COVERAGE_NS:
        return _not_checked(
            "less than 2 s of covered trajectory after bootstrap",
            covered_duration_ns=duration,
        )

    # Include the samples bracketing both boundaries; a gap must not disappear
    # merely because a comparison pose falls between two sparse measurements.
    left = int(np.searchsorted(stamps, anchor, side="right")) - 1
    right = int(np.searchsorted(stamps, end, side="left"))
    span_stamps = stamps[left:right + 1]
    maximum_gap = int(np.diff(span_stamps).max())
    if maximum_gap > _MAXIMUM_IMU_GAP_NS:
        return _not_checked(
            "recorded IMU gap exceeds 100 ms",
            maximum_imu_gap_ns=maximum_gap,
            covered_duration_ns=duration,
        )
    if len(span_stamps) < 21:
        return _not_checked("fewer than 21 IMU samples cover the comparison interval")

    comparison_stamps = trajectory.stamps_ns[covered]
    integration_stamps = np.unique(np.concatenate((
        stamps[(stamps >= anchor) & (stamps <= end)], comparison_stamps,
    )))
    before = np.searchsorted(stamps, integration_stamps, side="right") - 1
    before = np.clip(before, 0, len(stamps) - 2)
    fractions = (integration_stamps - stamps[before]) / (
        stamps[before + 1] - stamps[before]
    ).astype(np.float64)
    integration_rates = rates[before] + fractions[:, None] * (
        rates[before + 1] - rates[before]
    )

    integrated = np.empty((len(integration_stamps), 4), dtype=np.float64)
    integrated[0] = (0.0, 0.0, 0.0, 1.0)
    for index in range(1, len(integration_stamps)):
        dt = float(integration_stamps[index] - integration_stamps[index - 1]) * 1e-9
        rotation_vector = (integration_rates[index - 1] + integration_rates[index]) * (0.5 * dt)
        integrated[index] = _multiply_quaternions(
            integrated[index - 1], _rotation_increment(rotation_vector)
        )

    gyro_at_poses = integrated[np.searchsorted(integration_stamps, comparison_stamps)]
    # The earliest covered pose inside each 10-second window maximizes the
    # useful comparison duration without exceeding the bound on gyro drift.
    window_anchors = np.searchsorted(
        comparison_stamps,
        comparison_stamps - _MAXIMUM_COMPARISON_WINDOW_NS,
        side="left",
    )
    window_durations = comparison_stamps - comparison_stamps[window_anchors]
    compared = np.flatnonzero(window_durations >= _MINIMUM_COVERAGE_NS)
    if not len(compared):
        return _not_checked("no covered 2..10 s rotation comparison window")
    relative_trajectory = []
    relative_gyro = []
    for index in compared:
        window_anchor = int(window_anchors[index])
        inverse_pose = trajectory.quaternions_xyzw[covered[window_anchor]].copy()
        inverse_pose[:3] *= -1.0
        inverse_gyro = gyro_at_poses[window_anchor].copy()
        inverse_gyro[:3] *= -1.0
        relative_trajectory.append(_multiply_quaternions(
            inverse_pose, trajectory.quaternions_xyzw[covered[index]]
        ))
        relative_gyro.append(_multiply_quaternions(inverse_gyro, gyro_at_poses[index]))
    # Quaternion sign is arbitrary. Check every eligible intermediate pose,
    # rather than endpoints alone which could conceal a spurious full turn.
    dots = np.abs(np.sum(np.asarray(relative_trajectory) * np.asarray(relative_gyro), axis=1))
    disagreements = np.degrees(2.0 * np.arccos(np.clip(dots, 0.0, 1.0)))
    worst = int(np.argmax(disagreements))
    maximum = float(disagreements[worst])
    metrics = {
        "checked": True,
        "anchor_stamp_ns": anchor,
        "covered_duration_ns": duration,
        "comparison_pose_count": len(compared),
        "covered_pose_count": len(covered),
        "comparison_window_limit_ns": _MAXIMUM_COMPARISON_WINDOW_NS,
        "maximum_comparison_window_ns": int(window_durations[compared].max()),
        "imu_sample_count": len(span_stamps),
        "maximum_imu_gap_ns": maximum_gap,
        "maximum_rotation_disagreement_degrees": maximum,
        "maximum_disagreement_stamp_ns": int(comparison_stamps[compared[worst]]),
        "maximum_disagreement_anchor_stamp_ns": int(
            comparison_stamps[window_anchors[compared[worst]]]
        ),
        "rotation_disagreement_limit_degrees": threshold,
    }
    if maximum > threshold:
        raise ValueError(
            "FAST_LIO trajectory disagrees with recorded IMU motion "
            f"by {maximum:.1f} degrees (limit {threshold:.1f}) at "
            f"{metrics['maximum_disagreement_stamp_ns']}; "
            "rerun SLAM with moving-start initialization"
        )
    return metrics
