import math
from types import SimpleNamespace
import unittest

import numpy as np

from lidar_deskew import (
    LIDAR_DESKEW_METHOD,
    STARTUP_POSE_HOLD_METHOD,
    PoseTrajectory,
    RigidTransform,
    deskew_pointcloud_to_reference,
)


NANOSECOND = 1_000_000_000


def _yaw_quaternion(yaw: float) -> np.ndarray:
    return np.asarray((0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)))


def _trajectory(
    translations=((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
    quaternions=((0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0)),
) -> PoseTrajectory:
    return PoseTrajectory(
        stamps_ns=np.asarray((NANOSECOND, NANOSECOND + 100_000_000)),
        translations=np.asarray(translations, dtype=np.float64),
        quaternions_xyzw=np.asarray(quaternions, dtype=np.float64),
    )


def _cloud(
    offsets_ns,
    points,
    intensities=None,
    *,
    stamp_ns=NANOSECOND,
    time_datatype=6,
    bigendian=False,
):
    offsets = np.asarray(offsets_ns, dtype=np.uint32)
    points = np.asarray(points, dtype=np.float32)
    if intensities is None:
        intensities = np.arange(len(points), dtype=np.uint8) + 10
    intensities = np.asarray(intensities, dtype=np.uint8)
    dtype = np.dtype(
        {
            "names": ("x", "y", "z", "intensity", "time_stamp"),
            "formats": ("<f4", "<f4", "<f4", "u1", "<u4"),
            "offsets": (0, 4, 8, 12, 16),
            "itemsize": 20,
        }
    )
    records = np.zeros(len(points), dtype=dtype)
    records["x"] = points[:, 0]
    records["y"] = points[:, 1]
    records["z"] = points[:, 2]
    records["intensity"] = intensities
    records["time_stamp"] = offsets
    fields = [
        SimpleNamespace(name="x", offset=0, datatype=7, count=1),
        SimpleNamespace(name="y", offset=4, datatype=7, count=1),
        SimpleNamespace(name="z", offset=8, datatype=7, count=1),
        SimpleNamespace(name="intensity", offset=12, datatype=2, count=1),
        SimpleNamespace(
            name="time_stamp", offset=16, datatype=time_datatype, count=1
        ),
    ]
    return SimpleNamespace(
        header=SimpleNamespace(
            stamp=SimpleNamespace(
                sec=int(stamp_ns // NANOSECOND),
                nanosec=int(stamp_ns % NANOSECOND),
            ),
            frame_id="lidar_top",
        ),
        height=1,
        width=len(points),
        fields=fields,
        is_bigendian=bigendian,
        point_step=dtype.itemsize,
        row_step=len(points) * dtype.itemsize,
        data=records.tobytes(),
    )


class TestRigidTransform(unittest.TestCase):
    def test_compose_inverse_and_apply(self):
        first = RigidTransform((1.0, 2.0, 0.0), _yaw_quaternion(math.pi / 2.0))
        second = RigidTransform((2.0, 0.0, 0.0), (0.0, 0.0, 0.0, 2.0))
        point = np.asarray((1.0, 0.0, 0.0), dtype=np.float32)

        transformed = first.compose(second).apply(point)

        np.testing.assert_allclose(transformed, (1.0, 5.0, 0.0), atol=1e-6)
        np.testing.assert_allclose(
            first.compose(second).inverse().apply(transformed), point, atol=1e-6
        )


class TestPoseTrajectory(unittest.TestCase):
    def test_shortest_path_rotation(self):
        trajectory = _trajectory(
            quaternions=(
                _yaw_quaternion(math.radians(170.0)),
                _yaw_quaternion(math.radians(-170.0)),
            )
        )

        point = trajectory.transform_points(
            np.asarray(((1.0, 0.0, 0.0),), dtype=np.float32),
            np.asarray((NANOSECOND + 50_000_000,), dtype=np.int64),
        )

        np.testing.assert_allclose(point, ((-1.0, 0.0, 0.0),), atol=1e-6)

    def test_constant_motion_extrapolation_before_and_after(self):
        trajectory = _trajectory(translations=((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)))

        before = trajectory.sample_pose(NANOSECOND - 50_000_000, 50_000_000)
        after = trajectory.sample_pose(NANOSECOND + 150_000_000, 50_000_000)

        np.testing.assert_allclose(before.translation, (-0.5, 0.0, 0.0), atol=1e-6)
        np.testing.assert_allclose(after.translation, (1.5, 0.0, 0.0), atol=1e-6)
        with self.assertRaisesRegex(ValueError, "precedes"):
            trajectory.sample_pose(NANOSECOND - 50_000_001, 50_000_000)
        with self.assertRaisesRegex(ValueError, "follows"):
            trajectory.sample_pose(NANOSECOND + 150_000_001, 50_000_000)


class TestDeskewPointcloud(unittest.TestCase):
    def test_translation_is_reexpressed_at_reference_time(self):
        message = _cloud(
            (0, 50_000_000, 100_000_000),
            ((1.0, 0.0, 0.0),) * 3,
            intensities=(1, 2, 3),
        )
        trajectory = _trajectory(translations=((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)))

        result = deskew_pointcloud_to_reference(
            message, RigidTransform.identity(), trajectory, NANOSECOND, 0
        )

        self.assertEqual(LIDAR_DESKEW_METHOD, "fastlio_per_point_deskew_v2")
        self.assertEqual(
            STARTUP_POSE_HOLD_METHOD,
            "stationary_fastlio_bootstrap_hold_v1",
        )
        np.testing.assert_allclose(
            result.points_xyzi,
            ((1.0, 0.0, 0.0, 1.0), (1.5, 0.0, 0.0, 2.0), (2.0, 0.0, 0.0, 3.0)),
            atol=1e-6,
        )
        self.assertEqual(result.scan_span_ns, 100_000_000)
        self.assertEqual(result.extrapolated_point_count, 0)

    def test_nonidentity_sensor_extrinsic(self):
        message = _cloud(
            (0, 100_000_000),
            ((1.0, 0.0, 0.0), (1.0, 0.0, 0.0)),
            intensities=(8, 9),
        )
        trajectory = _trajectory(
            quaternions=(
                _yaw_quaternion(0.0),
                _yaw_quaternion(math.pi / 2.0),
            )
        )
        body_from_sensor = RigidTransform(
            (1.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)
        )

        result = deskew_pointcloud_to_reference(
            message, body_from_sensor, trajectory, NANOSECOND, 0
        )

        np.testing.assert_allclose(result.points_xyzi[0], (1.0, 0.0, 0.0, 8.0), atol=1e-6)
        np.testing.assert_allclose(result.points_xyzi[1], (-1.0, 2.0, 0.0, 9.0), atol=1e-6)
        np.testing.assert_allclose(
            result.world_from_reference.apply(result.points_xyzi[:, :3]),
            ((2.0, 0.0, 0.0), (0.0, 2.0, 0.0)),
            atol=1e-6,
        )

    def test_signed_uint32_wrap_is_a_small_negative_offset(self):
        message = _cloud(
            (np.uint32(0xFFFFFDD5), np.uint32(1), np.uint32(1000)),
            ((0.0, 0.0, 0.0),) * 3,
        )

        result = deskew_pointcloud_to_reference(
            message,
            RigidTransform.identity(),
            _trajectory(),
            NANOSECOND,
            1_000,
        )

        self.assertEqual(result.scan_start_ns, NANOSECOND)
        self.assertEqual(result.scan_end_ns, NANOSECOND + 1555)
        self.assertEqual(result.scan_span_ns, 1555)

    def test_filters_only_nonfinite_xyz_and_preserves_intensity_as_float32(self):
        message = _cloud(
            (0, 10, 20),
            ((1.0, 2.0, 3.0), (math.nan, 4.0, 5.0), (6.0, 7.0, 8.0)),
            intensities=(17, 99, 255),
        )

        result = deskew_pointcloud_to_reference(
            message, RigidTransform.identity(), _trajectory(), NANOSECOND, 0
        )

        self.assertEqual(result.input_point_count, 3)
        self.assertEqual(result.output_point_count, 2)
        self.assertEqual(result.nonfinite_point_count, 1)
        self.assertEqual(result.points_xyzi.dtype, np.dtype(np.float32))
        np.testing.assert_array_equal(result.points_xyzi[:, 3], (17.0, 255.0))

    def test_reports_permitted_point_and_reference_extrapolation(self):
        message = _cloud(
            (0, 100_000_000),
            ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
            stamp_ns=NANOSECOND - 50_000_000,
        )
        trajectory = _trajectory(translations=((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)))

        result = deskew_pointcloud_to_reference(
            message,
            RigidTransform.identity(),
            trajectory,
            NANOSECOND - 50_000_000,
            50_000_000,
        )

        self.assertEqual(result.extrapolated_point_count, 1)
        self.assertTrue(result.reference_pose_extrapolated)
        self.assertEqual(result.startup_held_point_count, 0)
        self.assertFalse(result.startup_reference_held)
        self.assertEqual(result.startup_hold_max_ns, 0)
        np.testing.assert_allclose(
            result.points_xyzi[:, :3], ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)), atol=1e-6
        )
        with self.assertRaisesRegex(ValueError, "precedes"):
            deskew_pointcloud_to_reference(
                message,
                RigidTransform.identity(),
                trajectory,
                NANOSECOND - 50_000_000,
                49_999_999,
            )

    def test_holds_only_stationary_fastlio_startup_beyond_normal_limit(self):
        message = _cloud(
            (0, 100_000_000),
            ((1.0, 0.0, 0.0), (2.0, 0.0, 0.0)),
            stamp_ns=NANOSECOND - 128_000_000,
        )

        result = deskew_pointcloud_to_reference(
            message,
            RigidTransform.identity(),
            _trajectory(),
            NANOSECOND - 128_000_000,
            110_000_000,
            max_startup_hold_ns=150_000_000,
        )

        np.testing.assert_allclose(
            result.points_xyzi[:, :3],
            ((1.0, 0.0, 0.0), (2.0, 0.0, 0.0)),
            atol=1e-6,
        )
        self.assertEqual(result.extrapolated_point_count, 2)
        self.assertEqual(result.startup_held_point_count, 2)
        self.assertTrue(result.startup_reference_held)
        self.assertEqual(result.startup_hold_max_ns, 128_000_000)

    def test_rejects_startup_hold_beyond_its_separate_limit(self):
        message = _cloud(
            (0, 100_000_000),
            ((0.0, 0.0, 0.0),) * 2,
            stamp_ns=NANOSECOND - 128_000_000,
        )
        with self.assertRaisesRegex(ValueError, "max_startup_hold_ns=127999999"):
            deskew_pointcloud_to_reference(
                message,
                RigidTransform.identity(),
                _trajectory(),
                NANOSECOND - 128_000_000,
                110_000_000,
                max_startup_hold_ns=127_999_999,
            )

    def test_rejects_startup_hold_when_initial_poses_move(self):
        message = _cloud(
            (0, 100_000_000),
            ((0.0, 0.0, 0.0),) * 2,
            stamp_ns=NANOSECOND - 128_000_000,
        )
        trajectory = _trajectory(
            translations=((0.0, 0.0, 0.0), (0.01, 0.0, 0.0))
        )
        with self.assertRaisesRegex(ValueError, "first two FastLIO poses are not stationary"):
            deskew_pointcloud_to_reference(
                message,
                RigidTransform.identity(),
                trajectory,
                NANOSECOND - 128_000_000,
                110_000_000,
                max_startup_hold_ns=150_000_000,
            )

    def test_startup_hold_does_not_relax_trailing_extrapolation(self):
        message = _cloud(
            (0, 120_000_000),
            ((0.0, 0.0, 0.0),) * 2,
            stamp_ns=NANOSECOND + 100_000_000,
        )
        with self.assertRaisesRegex(ValueError, "follows.*120000000 ns"):
            deskew_pointcloud_to_reference(
                message,
                RigidTransform.identity(),
                _trajectory(),
                NANOSECOND + 100_000_000,
                110_000_000,
                max_startup_hold_ns=150_000_000,
            )

    def test_rejects_scan_span_and_unsupported_layout(self):
        message = _cloud(
            (0, 200_000_000),
            ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        )
        with self.assertRaisesRegex(ValueError, "scan span"):
            deskew_pointcloud_to_reference(
                message,
                RigidTransform.identity(),
                _trajectory(),
                NANOSECOND,
                100_000_000,
            )

        unsupported = _cloud((0,), ((0.0, 0.0, 0.0),), time_datatype=7)
        with self.assertRaisesRegex(ValueError, "time_stamp.*datatype"):
            deskew_pointcloud_to_reference(
                unsupported,
                RigidTransform.identity(),
                _trajectory(),
                NANOSECOND,
                0,
            )


if __name__ == "__main__":
    unittest.main()
