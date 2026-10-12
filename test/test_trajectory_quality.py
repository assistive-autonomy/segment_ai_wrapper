import math
import unittest

import numpy as np

from lidar_deskew import PoseTrajectory
from trajectory_quality import validate_gyro_motion


NS = 1_000_000_000
EPOCH = 1_784_901_314_000_000_000


def yaw_quaternions(yaws):
    return np.column_stack((
        np.zeros(len(yaws)), np.zeros(len(yaws)),
        np.sin(np.asarray(yaws) / 2), np.cos(np.asarray(yaws) / 2),
    ))


def trajectory(times, quaternions):
    return PoseTrajectory(
        EPOCH + np.rint(np.asarray(times) * NS).astype(np.int64),
        np.column_stack((np.asarray(times) * 6, np.zeros(len(times)), np.zeros(len(times)))),
        quaternions,
    )


class TestTrajectoryQuality(unittest.TestCase):
    def test_moving_turn_is_accepted_without_absolute_heading_alignment(self):
        times = np.arange(0, 8.01, 0.1)
        imu_times = np.arange(0, 8.001, 0.005)
        omega = 0.35
        poses = trajectory(times, yaw_quaternions(1.2 + omega * times))
        metrics = validate_gyro_motion(
            poses, EPOCH + np.rint(imu_times * NS).astype(np.int64),
            np.tile((0, 0, omega), (len(imu_times), 1)),
        )
        self.assertTrue(metrics["checked"])
        self.assertLess(metrics["maximum_rotation_disagreement_degrees"], 1e-4)

    def test_bias_induced_artificial_turn_is_rejected(self):
        times = np.arange(0, 25.01, 0.1)
        imu_times = np.arange(0, 25.001, 0.005)
        poses = trajectory(times, yaw_quaternions(np.radians(300) * times / 25))
        with self.assertRaisesRegex(ValueError, "rerun SLAM with moving-start initialization"):
            validate_gyro_motion(
                poses, EPOCH + np.rint(imu_times * NS).astype(np.int64),
                np.zeros((len(imu_times), 3)),
            )

    def test_full_turn_cannot_hide_behind_matching_endpoints(self):
        times = np.arange(0, 4.51, 0.1)
        # Pose is fixed through bootstrap, then wrongly makes a complete turn.
        yaw = np.maximum(times - 0.5, 0) * (2 * math.pi / 4)
        poses = trajectory(times, yaw_quaternions(yaw))
        imu_times = np.arange(0, 4.501, 0.01)
        with self.assertRaisesRegex(ValueError, "FAST_LIO trajectory disagrees"):
            validate_gyro_motion(
                poses, EPOCH + np.rint(imu_times * NS).astype(np.int64),
                np.zeros((len(imu_times), 3)),
            )

    def test_large_legitimate_turn_is_accepted(self):
        times = np.arange(0, 10.01, 0.1)
        imu_times = np.arange(0, 10.001, 0.01)
        omega = 2 * math.pi / 5
        metrics = validate_gyro_motion(
            trajectory(times, yaw_quaternions(omega * times)),
            EPOCH + np.rint(imu_times * NS).astype(np.int64),
            np.tile((0, 0, omega), (len(imu_times), 1)),
        )
        self.assertTrue(metrics["checked"])
        self.assertLess(metrics["maximum_rotation_disagreement_degrees"], 1e-4)

    def test_long_recording_with_small_factory_gyro_bias_is_accepted(self):
        times = np.arange(0, 120.01, 0.1)
        imu_times = np.arange(0, 120.001, 0.01)
        true_rate = 0.15
        gyro_bias = 0.003
        # Over the whole recording this bias exceeds 20 degrees; each bounded
        # motion window disagrees by at most 1.72 degrees.
        metrics = validate_gyro_motion(
            trajectory(times, yaw_quaternions(true_rate * times)),
            EPOCH + np.rint(imu_times * NS).astype(np.int64),
            np.tile((0, 0, true_rate + gyro_bias), (len(imu_times), 1)),
            max_disagreement_degrees=15,
        )
        self.assertTrue(metrics["checked"])
        self.assertEqual(metrics["comparison_window_limit_ns"], 10 * NS)
        self.assertLessEqual(metrics["maximum_comparison_window_ns"], 10 * NS)
        self.assertLessEqual(
            metrics["maximum_rotation_disagreement_degrees"],
            math.degrees(gyro_bias * 10) + 1e-4,
        )

    def test_irregular_pose_times_never_exceed_window_duration_limit(self):
        times = np.arange(0, 24.1, 0.13)
        imu_times = np.arange(0, 24.001, 0.01)
        metrics = validate_gyro_motion(
            trajectory(times, yaw_quaternions(times * 0.2)),
            EPOCH + np.rint(imu_times * NS).astype(np.int64),
            np.tile((0, 0, 0.2), (len(imu_times), 1)),
        )
        self.assertTrue(metrics["checked"])
        self.assertLessEqual(metrics["maximum_comparison_window_ns"], 10 * NS)
        self.assertLess(metrics["maximum_rotation_disagreement_degrees"], 1e-4)

    def test_missing_and_short_overlap_are_reported_unchecked(self):
        times = np.arange(0, 4.01, 0.1)
        poses = trajectory(times, yaw_quaternions(times * 0))
        missing = validate_gyro_motion(poses, [], [])
        self.assertFalse(missing["checked"])
        self.assertIn("no recorded IMU", missing["reason_not_checked"])
        short = validate_gyro_motion(
            poses, EPOCH + np.array((0, NS)), np.zeros((2, 3)),
        )
        self.assertFalse(short["checked"])
        self.assertIn("less than 2 s", short["reason_not_checked"])
        no_overlap = validate_gyro_motion(
            poses, EPOCH + np.array((10 * NS, 11 * NS)), np.zeros((2, 3)),
        )
        self.assertFalse(no_overlap["checked"])

    def test_sparse_imu_gap_is_not_interpreted_as_motion(self):
        times = np.arange(0, 4.01, 0.1)
        poses = trajectory(times, yaw_quaternions(times * 0))
        imu_times = np.concatenate((np.arange(0, 1.001, 0.01), np.arange(1.2, 4.001, 0.01)))
        metrics = validate_gyro_motion(
            poses, EPOCH + np.rint(imu_times * NS).astype(np.int64),
            np.zeros((len(imu_times), 3)),
        )
        self.assertFalse(metrics["checked"])
        self.assertEqual(metrics["maximum_imu_gap_ns"], 200_000_000)

    def test_sorting_and_identical_duplicates_preserve_motion(self):
        times = np.arange(0, 4.01, 0.1)
        imu_times = np.arange(0, 4.001, 0.01)
        stamps = EPOCH + np.rint(imu_times * NS).astype(np.int64)
        rates = np.tile((0, 0, 0.3), (len(stamps), 1))
        stamps = np.r_[stamps[::-1], stamps[20]]
        rates = np.concatenate((rates[::-1], rates[20:21]))
        metrics = validate_gyro_motion(
            trajectory(times, yaw_quaternions(times * 0.3)), stamps, rates,
        )
        self.assertTrue(metrics["checked"])
        self.assertLess(metrics["maximum_rotation_disagreement_degrees"], 1e-4)

    def test_conflicting_duplicate_timestamp_is_rejected(self):
        times = np.arange(0, 4.01, 0.1)
        with self.assertRaisesRegex(ValueError, "conflicting duplicate IMU timestamp"):
            validate_gyro_motion(
                trajectory(times, yaw_quaternions(times * 0)),
                EPOCH + np.array((0, NS, NS, 4 * NS)),
                np.array(((0, 0, 0), (0, 0, 0), (0, 0, 1), (0, 0, 0))),
            )

    def test_noncommuting_body_rotations_use_right_increments(self):
        # Independent matrix integration supplies poses for a varying-axis
        # gyroscope. A left-increment implementation does not match these poses.
        imu_times = np.arange(0, 5.001, 0.005)
        rates = np.column_stack((
            0.7 * np.cos(imu_times * 0.8),
            0.6 * np.sin(imu_times * 0.9),
            0.5 * np.cos(imu_times * 0.4),
        ))
        rotations = [np.eye(3)]
        for index in range(1, len(imu_times)):
            v = (rates[index - 1] + rates[index]) * 0.0025
            angle = np.linalg.norm(v)
            axis = v / angle
            x, y, z = axis
            skew = np.array(((0, -z, y), (z, 0, -x), (-y, x, 0)))
            increment = np.eye(3) + math.sin(angle) * skew + (1 - math.cos(angle)) * (skew @ skew)
            rotations.append(rotations[-1] @ increment)
        # Convert each matrix through an independent, trace-based expression.
        indices = np.arange(0, len(imu_times), 20)
        quaternions = []
        for index in indices:
            matrix = rotations[index]
            eigvals, eigvecs = np.linalg.eigh(np.array((
                (matrix[0, 0] - matrix[1, 1] - matrix[2, 2], matrix[0, 1] + matrix[1, 0], matrix[0, 2] + matrix[2, 0], matrix[2, 1] - matrix[1, 2]),
                (matrix[0, 1] + matrix[1, 0], matrix[1, 1] - matrix[0, 0] - matrix[2, 2], matrix[1, 2] + matrix[2, 1], matrix[0, 2] - matrix[2, 0]),
                (matrix[0, 2] + matrix[2, 0], matrix[1, 2] + matrix[2, 1], matrix[2, 2] - matrix[0, 0] - matrix[1, 1], matrix[1, 0] - matrix[0, 1]),
                (matrix[2, 1] - matrix[1, 2], matrix[0, 2] - matrix[2, 0], matrix[1, 0] - matrix[0, 1], np.trace(matrix)),
            )))
            quaternions.append(eigvecs[:, np.argmax(eigvals)])
        metrics = validate_gyro_motion(
            trajectory(imu_times[indices], np.asarray(quaternions)),
            EPOCH + np.rint(imu_times * NS).astype(np.int64), rates,
        )
        self.assertTrue(metrics["checked"])
        self.assertLess(metrics["maximum_rotation_disagreement_degrees"], 1e-4)


if __name__ == "__main__":
    unittest.main()
