import math
import unittest

import numpy as np

from camera_motion import (
    ScanPhase, fit_scan_phase, capture_offsets_from_scan_phase,
    build_camera_motion, capture_stamp_ns, pose_at_exposure,
    exposure_extrinsics, transform_from_dict,
)
from lidar_deskew import PoseTrajectory, RigidTransform


def camera_at_azimuth(angle):
    # Rotate camera z-forward onto the requested horizontal LiDAR direction.
    q_y = RigidTransform(np.zeros(3), [0, math.sqrt(.5), 0, math.sqrt(.5)])
    q_z = RigidTransform(np.zeros(3), [0, 0, math.sin(angle/2), math.cos(angle/2)])
    return q_z.compose(q_y)


class TestScanPhase(unittest.TestCase):
    def test_signed_normalized_times_seam_both_directions_and_shuffled_records(self):
        t = np.linspace(0, 102_000_000, 20000)
        for sign in [-1, 1]:
            angle = 3.0 + sign * 2 * np.pi * t / 100_000_000
            xyz = np.column_stack([20*np.cos(angle), 20*np.sin(angle), np.ones(len(t))])
            order = np.random.default_rng(41).permutation(len(t))
            model = fit_scan_phase(xyz[order], t[order])
            self.assertAlmostEqual(model.period_ns / 1e6, 100., places=5)
            self.assertLess(model.rms_error_radians, 1e-6)

    def test_front_and_rear_cycle_without_hardcoded_twenty_ms(self):
        model = ScanPhase(math.pi, -2 * math.pi / 100_000_000, 0.)
        transforms = {"front": camera_at_azimuth(0), "rear": camera_at_azimuth(math.pi)}
        for bias in [12_000_000, 20_000_000, -5_000_000]:
            offsets, summary = capture_offsets_from_scan_phase(
                [model], transforms, {"front": 50_000_000+bias, "rear": bias})
            self.assertAlmostEqual(offsets["front"], 50_000_000, delta=2)
            self.assertAlmostEqual(offsets["rear"], 0, delta=2)
            self.assertAlmostEqual(summary["observed_common_header_bias_ns"], bias, delta=2)

    def test_phase_near_boundary_does_not_jump_one_rotation(self):
        models = [ScanPhase(math.pi + delta, -2 * math.pi / 100_000_000, 0.)
                  for delta in [-.005, .005]]
        offsets, _ = capture_offsets_from_scan_phase(
            models, {"rear": camera_at_azimuth(math.pi)}, {"rear": 20_000_000})
        self.assertLess(abs(offsets["rear"]), 2)

    def test_invalid_scan_and_wrong_association_model_rejected(self):
        with self.assertRaises(ValueError):
            fit_scan_phase(np.ones((1000, 3)), np.arange(1000)*100000)
        with self.assertRaises(ValueError):
            capture_offsets_from_scan_phase(
                [ScanPhase(0., 2*math.pi/100_000_000, 0.)],
                {"front": camera_at_azimuth(0), "rear": camera_at_azimuth(math.pi)},
                {"front": 0, "rear": 0})


class TestCameraMotion(unittest.TestCase):
    def test_moving_rig_projection_matches_world_point_for_all_sensors(self):
        # The old static extrinsic omits motion between scan reference/exposure.
        for lidar in range(4):
            body_from_lidar = RigidTransform([lidar*.3, .2, .1], [0, 0, 0, 1])
            for camera in range(8):
                body_from_camera = camera_at_azimuth(camera*math.pi/4)
                reference = RigidTransform.identity()
                exposure = RigidTransform([.4, .1, 0], [0, 0, math.sin(.02), math.cos(.02)])
                world_camera = exposure.compose(body_from_camera)
                world_lidar = reference.compose(body_from_lidar)
                world_point = world_camera.apply([1, .5, 20])
                deskewed_point = world_lidar.inverse().apply(world_point)
                corrected = transform_from_dict(exposure_extrinsics(
                    world_lidar, exposure, body_from_camera))
                np.testing.assert_allclose(corrected.inverse().apply(deskewed_point),
                                           [1, .5, 20], atol=1e-5)
                static = body_from_lidar.inverse().compose(body_from_camera)
                self.assertGreater(np.linalg.norm(static.inverse().apply(deskewed_point)-[1,.5,20]), .1)

    def test_first_three_stationary_fourth_moving(self):
        camera = RigidTransform.identity()
        for index in range(4):
            pose = RigidTransform([0 if index < 3 else .5, 0, 0], [0,0,0,1])
            actual = transform_from_dict(exposure_extrinsics(RigidTransform.identity(), pose, camera))
            self.assertEqual(float(actual.translation[0]), 0 if index < 3 else .5)

    def test_reused_image_has_identical_exposure_pose(self):
        trajectory = PoseTrajectory(np.array([0, 1_000_000_000]),
                                    np.array([[0,0,0], [10,0,0]]),
                                    np.array([[0,0,0,1], [0,0,0,1]]))
        motion = build_camera_motion(
            [ScanPhase(math.pi, -2*math.pi/100_000_000, 0)],
            {"front": camera_at_azimuth(0)}, {"front": 70_000_000},
            {"front": [170_000_000, 170_000_000, 270_000_000]},
            RigidTransform.identity(), trajectory, 110_000_000, 150_000_000)
        data = motion["cameras"]["front"]
        self.assertEqual(data["map_from_camera"][0], data["map_from_camera"][1])
        self.assertAlmostEqual(data["exposure_timestamps_ns"][0], 150_000_000, delta=2)
        self.assertEqual(capture_stamp_ns(170_000_000, 70_000_000, 50_000_000), 150_000_000)

    def test_pose_bounds_and_stationary_startup_only(self):
        for stationary in [True, False]:
            trajectory = PoseTrajectory(np.array([200_000_000, 300_000_000]),
                np.array([[0,0,0], [0 if stationary else 1,0,0]]),
                np.array([[0,0,0,1], [0,0,0,1]]))
            if stationary:
                _, held = pose_at_exposure(trajectory, 60_000_000, 110_000_000, 150_000_000)
                self.assertTrue(held)
            else:
                with self.assertRaises(ValueError):
                    pose_at_exposure(trajectory, 60_000_000, 110_000_000, 150_000_000)
            for stamp in [0, 411_000_000]:
                with self.assertRaises(ValueError):
                    pose_at_exposure(trajectory, stamp, 110_000_000, 150_000_000)


if __name__ == "__main__":
    unittest.main()
