"""Motion-compensate recorded LiDAR scans with a FastLIO trajectory.

The project LiDAR drivers declare their per-point ``time_stamp`` field as a
``UINT32`` even though the payload contains signed nanosecond offsets.  This
module intentionally reinterprets those four bytes as ``int32`` before making
the earliest point in each scan time zero.

Transforms use the ROS convention ``target_from_source``.  A deskewed cloud is
returned in the LiDAR sensor frame at one reference timestamp so a consumer can
keep using that same timestamp's ``map_from_sensor`` ego pose.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np


LIDAR_DESKEW_METHOD = "fastlio_per_point_deskew_v2"
STARTUP_POSE_HOLD_METHOD = "stationary_fastlio_bootstrap_hold_v1"

_POINT_FIELD_DTYPES = {
    1: "i1",
    2: "u1",
    3: "i2",
    4: "u2",
    5: "i4",
    6: "u4",
    7: "f4",
    8: "f8",
}
_UINT32 = 6
_FLOAT32 = 7


def _normalise_quaternion(quaternion_xyzw: Any) -> np.ndarray:
    quaternion = np.asarray(quaternion_xyzw, dtype=np.float64)
    if quaternion.shape != (4,) or not np.isfinite(quaternion).all():
        raise ValueError("quaternion must contain four finite xyzw values")
    norm = float(np.linalg.norm(quaternion))
    if not math.isfinite(norm) or norm <= 1e-12:
        raise ValueError("quaternion has zero length")
    return quaternion / norm


def _rotate_points(points: np.ndarray, quaternion_xyzw: np.ndarray) -> np.ndarray:
    """Rotate one or many row-vector points with an xyzw quaternion."""
    values = np.asarray(points, dtype=np.float32)
    single = values.ndim == 1
    if single:
        if values.shape != (3,):
            raise ValueError("point must contain three coordinates")
        values = values.reshape(1, 3)
    elif values.ndim != 2 or values.shape[1] != 3:
        raise ValueError("points must have shape (N, 3)")

    qx, qy, qz, qw = np.asarray(quaternion_xyzw, dtype=np.float32)
    x = values[:, 0]
    y = values[:, 1]
    z = values[:, 2]
    tx = 2.0 * (qy * z - qz * y)
    ty = 2.0 * (qz * x - qx * z)
    tz = 2.0 * (qx * y - qy * x)
    rotated = np.empty_like(values)
    rotated[:, 0] = x + qw * tx + qy * tz - qz * ty
    rotated[:, 1] = y + qw * ty + qz * tx - qx * tz
    rotated[:, 2] = z + qw * tz + qx * ty - qy * tx
    return rotated[0] if single else rotated


def _multiply_quaternions(first_xyzw: np.ndarray, second_xyzw: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = first_xyzw
    bx, by, bz, bw = second_xyzw
    return _normalise_quaternion(
        (
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        )
    )


@dataclass(frozen=True)
class RigidTransform:
    """A rigid ``target_from_source`` transform."""

    translation: np.ndarray
    quaternion_xyzw: np.ndarray

    def __post_init__(self) -> None:
        translation = np.asarray(self.translation, dtype=np.float64)
        if translation.shape != (3,) or not np.isfinite(translation).all():
            raise ValueError("translation must contain three finite values")
        translation = translation.copy()
        quaternion = _normalise_quaternion(self.quaternion_xyzw).copy()
        translation.setflags(write=False)
        quaternion.setflags(write=False)
        object.__setattr__(self, "translation", translation)
        object.__setattr__(self, "quaternion_xyzw", quaternion)

    @classmethod
    def identity(cls) -> "RigidTransform":
        return cls(np.zeros(3), np.asarray((0.0, 0.0, 0.0, 1.0)))

    def compose(self, source_from_child: "RigidTransform") -> "RigidTransform":
        """Compose ``self`` with a transform whose target is this source."""
        if not isinstance(source_from_child, RigidTransform):
            raise TypeError("compose expects a RigidTransform")
        rotated_translation = _rotate_points(
            source_from_child.translation, self.quaternion_xyzw
        ).astype(np.float64)
        return RigidTransform(
            self.translation + rotated_translation,
            _multiply_quaternions(
                self.quaternion_xyzw, source_from_child.quaternion_xyzw
            ),
        )

    def inverse(self) -> "RigidTransform":
        inverse_quaternion = self.quaternion_xyzw.copy()
        inverse_quaternion[:3] *= -1.0
        inverse_translation = _rotate_points(
            -self.translation, inverse_quaternion
        ).astype(np.float64)
        return RigidTransform(inverse_translation, inverse_quaternion)

    def apply(self, points: Any) -> np.ndarray:
        values = np.asarray(points, dtype=np.float32)
        rotated = _rotate_points(values, self.quaternion_xyzw)
        return rotated + self.translation.astype(np.float32)


@dataclass(frozen=True)
class PoseTrajectory:
    """Timestamped ``map_from_body`` poses with bounded constant-motion tails."""

    stamps_ns: np.ndarray
    translations: np.ndarray
    quaternions_xyzw: np.ndarray

    def __post_init__(self) -> None:
        stamps = np.asarray(self.stamps_ns, dtype=np.int64)
        translations = np.asarray(self.translations, dtype=np.float64)
        quaternions = np.asarray(self.quaternions_xyzw, dtype=np.float64)
        if stamps.ndim != 1 or len(stamps) < 2:
            raise ValueError("trajectory must contain at least two poses")
        if translations.shape != (len(stamps), 3):
            raise ValueError("trajectory translations have an invalid shape")
        if quaternions.shape != (len(stamps), 4):
            raise ValueError("trajectory quaternions have an invalid shape")
        if np.any(np.diff(stamps) <= 0):
            raise ValueError("trajectory timestamps must be strictly increasing")
        if not np.isfinite(translations).all():
            raise ValueError("trajectory translations contain non-finite values")

        stamps = stamps.copy()
        translations = translations.copy()
        normalised = np.empty_like(quaternions)
        for index, quaternion in enumerate(quaternions):
            normalised[index] = _normalise_quaternion(quaternion)
            if index and float(normalised[index - 1] @ normalised[index]) < 0.0:
                normalised[index] *= -1.0
        stamps.setflags(write=False)
        translations.setflags(write=False)
        normalised.setflags(write=False)
        object.__setattr__(self, "stamps_ns", stamps)
        object.__setattr__(self, "translations", translations)
        object.__setattr__(self, "quaternions_xyzw", normalised)

    @property
    def first_stamp_ns(self) -> int:
        return int(self.stamps_ns[0])

    @property
    def last_stamp_ns(self) -> int:
        return int(self.stamps_ns[-1])

    def has_stationary_start(
        self,
        translation_tolerance: float = 1e-6,
        quaternion_dot_tolerance: float = 1e-9,
    ) -> bool:
        """Whether the first two poses support a constant startup hold."""
        translation_delta = float(
            np.linalg.norm(self.translations[1] - self.translations[0])
        )
        quaternion_dot = abs(
            float(self.quaternions_xyzw[0] @ self.quaternions_xyzw[1])
        )
        return (
            translation_delta <= float(translation_tolerance)
            and 1.0 - quaternion_dot <= float(quaternion_dot_tolerance)
        )

    def _validate_stamps(
        self, stamps_ns: np.ndarray, max_extrapolation_ns: int
    ) -> None:
        maximum = int(max_extrapolation_ns)
        if maximum < 0:
            raise ValueError("max_extrapolation_ns cannot be negative")
        if stamps_ns.size == 0:
            return
        first = int(stamps_ns.min())
        last = int(stamps_ns.max())
        if first < self.first_stamp_ns - maximum:
            required = self.first_stamp_ns - first
            raise ValueError(
                "trajectory request precedes the available poses by "
                f"{required} ns, exceeding max_extrapolation_ns={maximum}"
            )
        if last > self.last_stamp_ns + maximum:
            required = last - self.last_stamp_ns
            raise ValueError(
                "trajectory request follows the available poses by "
                f"{required} ns, exceeding max_extrapolation_ns={maximum}"
            )

    def _interpolation_indices(self, stamps_ns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        right = np.searchsorted(self.stamps_ns, stamps_ns, side="right")
        before = np.clip(right - 1, 0, len(self.stamps_ns) - 2)
        after = before + 1
        return before, after

    def _sample_arrays(
        self, stamps_ns: np.ndarray, max_extrapolation_ns: int
    ) -> tuple[np.ndarray, np.ndarray]:
        stamps = np.asarray(stamps_ns, dtype=np.int64)
        if stamps.ndim != 1:
            raise ValueError("trajectory sample timestamps must be one-dimensional")
        self._validate_stamps(stamps, max_extrapolation_ns)
        if not len(stamps):
            return (
                np.empty((0, 3), dtype=np.float32),
                np.empty((0, 4), dtype=np.float32),
            )

        before, after = self._interpolation_indices(stamps)
        intervals = self.stamps_ns[after] - self.stamps_ns[before]
        fractions = (
            (stamps - self.stamps_ns[before]) / intervals.astype(np.float32)
        ).astype(np.float32)
        translations = np.empty((len(stamps), 3), dtype=np.float32)
        quaternions = np.empty((len(stamps), 4), dtype=np.float32)

        interval_keys = before * len(self.stamps_ns) + after
        for key in np.unique(interval_keys):
            selected = np.flatnonzero(interval_keys == key)
            first_index = int(before[selected[0]])
            second_index = int(after[selected[0]])
            fraction = fractions[selected]

            first_t = self.translations[first_index].astype(np.float32)
            delta_t = (
                self.translations[second_index] - self.translations[first_index]
            ).astype(np.float32)
            translations[selected] = first_t + fraction[:, None] * delta_t

            first_q = self.quaternions_xyzw[first_index].astype(np.float32)
            second_q = self.quaternions_xyzw[second_index].astype(np.float32)
            dot = float(first_q @ second_q)
            if dot < 0.0:
                second_q = -second_q
                dot = -dot
            dot = float(np.clip(dot, -1.0, 1.0))
            if dot > 0.9995:
                interpolated = first_q + fraction[:, None] * (second_q - first_q)
            else:
                angle = math.acos(dot)
                sine = math.sin(angle)
                first_weight = np.sin((1.0 - fraction) * angle) / sine
                second_weight = np.sin(fraction * angle) / sine
                interpolated = (
                    first_weight[:, None] * first_q
                    + second_weight[:, None] * second_q
                )
            inverse_norm = 1.0 / np.linalg.norm(interpolated, axis=1)
            quaternions[selected] = interpolated * inverse_norm[:, None]
        return translations, quaternions

    def sample_pose(
        self, stamp_ns: int, max_extrapolation_ns: int = 0
    ) -> RigidTransform:
        translations, quaternions = self._sample_arrays(
            np.asarray((int(stamp_ns),), dtype=np.int64), max_extrapolation_ns
        )
        return RigidTransform(translations[0], quaternions[0])

    def transform_points(
        self,
        points_body: Any,
        acquisition_ns: Any,
        max_extrapolation_ns: int = 0,
    ) -> np.ndarray:
        """Apply an interpolated/extrapolated ``map_from_body`` pose per point."""
        points = np.asarray(points_body, dtype=np.float32)
        stamps = np.asarray(acquisition_ns, dtype=np.int64)
        if stamps.ndim != 1 or points.shape != (len(stamps), 3):
            raise ValueError("point and acquisition-time arrays do not align")
        translations, quaternions = self._sample_arrays(stamps, max_extrapolation_ns)
        output = np.empty_like(points)
        if not len(points):
            return output

        # Group equal interpolation intervals to retain the efficient float32
        # vector math used by the proven RViz implementation.
        before, after = self._interpolation_indices(stamps)
        interval_keys = before * len(self.stamps_ns) + after
        for key in np.unique(interval_keys):
            selected = np.flatnonzero(interval_keys == key)
            local = points[selected]
            qx = quaternions[selected, 0]
            qy = quaternions[selected, 1]
            qz = quaternions[selected, 2]
            qw = quaternions[selected, 3]
            x = local[:, 0]
            y = local[:, 1]
            z = local[:, 2]
            tx = 2.0 * (qy * z - qz * y)
            ty = 2.0 * (qz * x - qx * z)
            tz = 2.0 * (qx * y - qy * x)
            output[selected, 0] = (
                x + qw * tx + qy * tz - qz * ty + translations[selected, 0]
            )
            output[selected, 1] = (
                y + qw * ty + qz * tx - qx * tz + translations[selected, 1]
            )
            output[selected, 2] = (
                z + qw * tz + qx * ty - qy * tx + translations[selected, 2]
            )
        return output


@dataclass(frozen=True)
class DeskewedPointCloud:
    """A finite XYZI cloud expressed in the sensor frame at one timestamp."""

    points_xyzi: np.ndarray
    world_from_reference: RigidTransform
    reference_stamp_ns: int
    scan_start_ns: int
    scan_end_ns: int
    scan_span_ns: int
    input_point_count: int
    output_point_count: int
    nonfinite_point_count: int
    extrapolated_point_count: int
    reference_pose_extrapolated: bool
    startup_held_point_count: int
    startup_reference_held: bool
    startup_hold_max_ns: int

    def __post_init__(self) -> None:
        points = np.asarray(self.points_xyzi, dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 4:
            raise ValueError("points_xyzi must have shape (N, 4)")
        if len(points) != int(self.output_point_count):
            raise ValueError("output_point_count does not match points_xyzi")
        if not isinstance(self.world_from_reference, RigidTransform):
            raise TypeError("world_from_reference must be a RigidTransform")
        object.__setattr__(self, "points_xyzi", points)


def _message_stamp_ns(message: Any) -> int:
    stamp = message.header.stamp
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def _field(message: Any, name: str, datatype: int | None = None) -> Any:
    field = next((item for item in message.fields if str(item.name) == name), None)
    if field is None:
        raise ValueError(f"PointCloud2 has no {name!r} field")
    actual_datatype = int(field.datatype)
    if datatype is not None and actual_datatype != datatype:
        raise ValueError(f"PointCloud2 field {name!r} has an unsupported datatype")
    if int(field.count) != 1:
        raise ValueError(f"PointCloud2 field {name!r} has an unsupported count")
    dtype_name = _POINT_FIELD_DTYPES.get(actual_datatype)
    if dtype_name is None:
        raise ValueError(f"PointCloud2 field {name!r} has an unsupported datatype")
    itemsize = np.dtype(dtype_name).itemsize
    if int(field.offset) < 0 or int(field.offset) + itemsize > int(message.point_step):
        raise ValueError(f"PointCloud2 field {name!r} exceeds point_step")
    return field


def _field_values(
    message: Any, source: memoryview, field: Any, count: int, dtype_name: str | None = None
) -> np.ndarray:
    if dtype_name is None:
        dtype_name = _POINT_FIELD_DTYPES[int(field.datatype)]
    return np.ndarray(
        (count,),
        dtype=np.dtype("<" + dtype_name),
        buffer=source,
        offset=int(field.offset),
        strides=(int(message.point_step),),
    )


def deskew_pointcloud_to_reference(
    message: Any,
    body_from_sensor: RigidTransform,
    trajectory: PoseTrajectory,
    reference_stamp_ns: int,
    max_extrapolation_ns: int,
    scan_offset_limit_ns: int = 200_000_000,
    max_startup_hold_ns: int = 0,
) -> DeskewedPointCloud:
    """Deskew a PointCloud2 into its sensor frame at ``reference_stamp_ns``."""
    if not isinstance(body_from_sensor, RigidTransform):
        raise TypeError("body_from_sensor must be a RigidTransform")
    if not isinstance(trajectory, PoseTrajectory):
        raise TypeError("trajectory must be a PoseTrajectory")
    if bool(message.is_bigendian):
        raise ValueError("big-endian PointCloud2 data is not supported")
    count = int(message.width) * int(message.height)
    point_step = int(message.point_step)
    if count <= 0 or point_step <= 0:
        raise ValueError("PointCloud2 must contain at least one point")
    if int(message.row_step) != int(message.width) * point_step:
        raise ValueError("PointCloud2 row padding is not supported")
    if len(message.data) != count * point_step:
        raise ValueError("PointCloud2 data size does not match its dimensions")
    limit = int(scan_offset_limit_ns)
    if limit <= 0:
        raise ValueError("scan_offset_limit_ns must be positive")

    x_field = _field(message, "x", _FLOAT32)
    y_field = _field(message, "y", _FLOAT32)
    z_field = _field(message, "z", _FLOAT32)
    time_field = _field(message, "time_stamp", _UINT32)
    intensity_field = next(
        (item for item in message.fields if str(item.name) == "intensity"), None
    )
    if intensity_field is not None:
        intensity_field = _field(message, "intensity")

    source = memoryview(message.data)
    # Deliberately signed despite the ROS declaration; see the module docstring.
    raw_times = _field_values(message, source, time_field, count, "i4")
    offsets_ns = raw_times.astype(np.int64) - int(raw_times.min())
    scan_span_ns = int(offsets_ns.max())
    if scan_span_ns >= limit:
        raise ValueError(
            f"PointCloud2 scan span {scan_span_ns} ns reaches/exceeds "
            f"scan_offset_limit_ns={limit}"
        )
    scan_start_ns = _message_stamp_ns(message)
    acquisition_ns = scan_start_ns + offsets_ns
    scan_end_ns = int(acquisition_ns.max())

    xyz = np.empty((count, 3), dtype=np.float32)
    for column, field in enumerate((x_field, y_field, z_field)):
        xyz[:, column] = _field_values(message, source, field, count, "f4")
    if intensity_field is None:
        intensity = np.zeros(count, dtype=np.float32)
    else:
        intensity = _field_values(
            message, source, intensity_field, count
        ).astype(np.float32)

    finite = np.isfinite(xyz).all(axis=1)
    selected_xyz = xyz[finite]
    selected_intensity = intensity[finite]
    selected_acquisition_ns = acquisition_ns[finite]

    maximum = int(max_extrapolation_ns)
    startup_maximum = int(max_startup_hold_ns)
    if startup_maximum < 0:
        raise ValueError("max_startup_hold_ns cannot be negative")

    def sampling_stamps(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        requested = np.asarray(values, dtype=np.int64)
        held = np.zeros(requested.shape, dtype=bool)
        if requested.size:
            leading_required = max(
                0, trajectory.first_stamp_ns - int(requested.min())
            )
            if leading_required > maximum:
                if leading_required > startup_maximum:
                    raise ValueError(
                        "trajectory request precedes the available poses by "
                        f"{leading_required} ns, exceeding both "
                        f"max_extrapolation_ns={maximum} and "
                        f"max_startup_hold_ns={startup_maximum}"
                    )
                if not trajectory.has_stationary_start():
                    raise ValueError(
                        "trajectory request needs the startup pose hold, but "
                        "the first two FastLIO poses are not stationary"
                    )
                held = requested < trajectory.first_stamp_ns
                requested = requested.copy()
                requested[held] = trajectory.first_stamp_ns
        trajectory._validate_stamps(requested, maximum)
        return requested, held

    # Validate all acquisition poses and the re-expression pose before doing
    # the relatively expensive point transformation. A separately bounded
    # stationary hold covers only FastLIO's pre-trajectory bootstrap interval.
    sampled_acquisition_ns, startup_held = sampling_stamps(
        selected_acquisition_ns
    )
    sampled_reference_ns, startup_reference_held_mask = sampling_stamps(
        np.asarray((int(reference_stamp_ns),), dtype=np.int64)
    )
    points_body = body_from_sensor.apply(selected_xyz)
    points_map = trajectory.transform_points(
        points_body, sampled_acquisition_ns, maximum
    )
    map_from_body_reference = trajectory.sample_pose(
        int(sampled_reference_ns[0]), maximum
    )
    map_from_sensor_reference = map_from_body_reference.compose(body_from_sensor)
    points_reference = map_from_sensor_reference.inverse().apply(points_map)

    points_xyzi = np.empty((len(points_reference), 4), dtype=np.float32)
    points_xyzi[:, :3] = points_reference
    points_xyzi[:, 3] = selected_intensity
    extrapolated_points = int(
        np.count_nonzero(
            (selected_acquisition_ns < trajectory.first_stamp_ns)
            | (selected_acquisition_ns > trajectory.last_stamp_ns)
        )
    )
    reference_extrapolated = not (
        trajectory.first_stamp_ns
        <= int(reference_stamp_ns)
        <= trajectory.last_stamp_ns
    )
    startup_hold_depths = (
        trajectory.first_stamp_ns - selected_acquisition_ns[startup_held]
    )
    startup_reference_held = bool(startup_reference_held_mask[0])
    startup_hold_max_ns = max(
        int(startup_hold_depths.max()) if startup_hold_depths.size else 0,
        (
            trajectory.first_stamp_ns - int(reference_stamp_ns)
            if startup_reference_held
            else 0
        ),
    )
    return DeskewedPointCloud(
        points_xyzi=points_xyzi,
        world_from_reference=map_from_sensor_reference,
        reference_stamp_ns=int(reference_stamp_ns),
        scan_start_ns=scan_start_ns,
        scan_end_ns=scan_end_ns,
        scan_span_ns=scan_span_ns,
        input_point_count=count,
        output_point_count=len(points_xyzi),
        nonfinite_point_count=int(count - len(points_xyzi)),
        extrapolated_point_count=extrapolated_points,
        reference_pose_extrapolated=reference_extrapolated,
        startup_held_point_count=int(np.count_nonzero(startup_held)),
        startup_reference_held=startup_reference_held,
        startup_hold_max_ns=startup_hold_max_ns,
    )
