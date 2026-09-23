import dataclasses
import math
from types import SimpleNamespace
import unittest

from upload_segments_multisensor import (
    CAMERA_GEOMETRY_METHOD,
    CameraCalibration,
    GroupFrame,
    calibrated_images_for_group,
    camera_info_to_rectified_calibration,
    rectified_camera_extrinsics,
    source_index_groups,
)
from upload_segments_ros2_mcap import TfBuffer


CAMERA_TOPIC = "/sensor/camera/test/camera_info"
CAMERA_IMAGE_TOPIC = "/sensor/camera/test/image_rect_color/compressed"
LIDAR_TOPIC = "/sensor/lidar/top/points"


def camera_info(*, rectification: tuple[float, ...] | None = None) -> SimpleNamespace:
    """Return a CameraInfo-shaped value with deliberately different K and P."""

    return SimpleNamespace(
        header=SimpleNamespace(frame_id="/camera_test_optical"),
        width=2400,
        height=1200,
        distortion_model="plumb_bob",
        d=(-0.10, 0.02, 0.003, -0.004, 0.005),
        k=(
            900.0,
            0.0,
            400.0,
            0.0,
            901.0,
            300.0,
            0.0,
            0.0,
            1.0,
        ),
        r=rectification
        or (
            1.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            1.0,
        ),
        p=(
            1450.0,
            0.0,
            1200.0,
            0.0,
            0.0,
            1451.0,
            600.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
        ),
    )


def group(group_id: int, camera_index: int, lidar_index: int) -> GroupFrame:
    timestamp_ns = 1_000_000_000 + group_id
    return GroupFrame(
        group_id=group_id,
        timestamp_ns=timestamp_ns,
        lidar_source_indices={LIDAR_TOPIC: lidar_index},
        lidar_timestamps_ns={LIDAR_TOPIC: timestamp_ns},
        camera_source_indices={CAMERA_IMAGE_TOPIC: camera_index},
        camera_timestamps_ns={CAMERA_IMAGE_TOPIC: timestamp_ns},
    )


def assert_quaternion_equivalent(
    case: unittest.TestCase,
    actual: tuple[float, float, float, float],
    expected: tuple[float, float, float, float],
) -> None:
    dot = sum(left * right for left, right in zip(actual, expected))
    case.assertAlmostEqual(abs(dot), 1.0, places=12)


class TestCameraInfoCalibration(unittest.TestCase):
    def test_rectified_intrinsics_use_p_not_k_and_omit_raw_distortion(self) -> None:
        calibration = camera_info_to_rectified_calibration(
            camera_info(), CAMERA_TOPIC
        )

        self.assertIsInstance(calibration, CameraCalibration)
        self.assertEqual(CAMERA_GEOMETRY_METHOD, "ros_rectified_camera_info_tf_scan_phase_v2")
        self.assertEqual(calibration.frame_id, "camera_test_optical")
        self.assertEqual((calibration.width, calibration.height), (2400, 1200))
        self.assertEqual(
            calibration.intrinsic_matrix,
            (
                (1450.0, 0.0, 1200.0),
                (0.0, 1451.0, 600.0),
                (0.0, 0.0, 1.0),
            ),
        )
        self.assertNotEqual(
            calibration.intrinsic_matrix,
            ((900.0, 0.0, 400.0), (0.0, 901.0, 300.0), (0.0, 0.0, 1.0)),
        )

        # The source model and coefficients remain available for audit metadata,
        # but a rectified image must not be distorted again in the Segments payload.
        self.assertEqual(calibration.source_distortion_model, "plumb_bob")
        self.assertEqual(
            calibration.source_distortion_coefficients,
            (-0.10, 0.02, 0.003, -0.004, 0.005),
        )
        self.assertNotIn("distortion", dataclasses.asdict(calibration))

    def test_nonidentity_rectification_is_inverted_before_tf_composition(self) -> None:
        # CameraInfo.R maps raw optical coordinates to rectified coordinates.
        # Therefore the pose of the rectified camera is raw_from_rectified=R^-1.
        rectification = (
            0.0,
            -1.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
        )
        calibration = camera_info_to_rectified_calibration(
            camera_info(rectification=rectification), CAMERA_TOPIC
        )
        half_sqrt = math.sqrt(0.5)
        self.assertEqual(calibration.raw_from_rectified_translation, (0.0, 0.0, 0.0))
        assert_quaternion_equivalent(
            self,
            calibration.raw_from_rectified_rotation,
            (0.0, 0.0, -half_sqrt, half_sqrt),
        )

        # lidar_from_raw is +90 degrees around Z. Composing raw_from_rectified
        # (-90 degrees) must yield identity, not the erroneous 180-degree result.
        lidar_from_raw = SimpleNamespace(
            translation=(1.0, 2.0, 3.0),
            rotation=(0.0, 0.0, half_sqrt, half_sqrt),
            is_static=True,
        )
        extrinsics = rectified_camera_extrinsics(lidar_from_raw, calibration)

        self.assertEqual(
            extrinsics["translation"], {"x": 1.0, "y": 2.0, "z": 3.0}
        )
        rotation = extrinsics["rotation"]
        assert_quaternion_equivalent(
            self,
            (
                rotation["qx"],
                rotation["qy"],
                rotation["qz"],
                rotation["qw"],
            ),
            (0.0, 0.0, 0.0, 1.0),
        )

    def test_tf_lookup_direction_is_lidar_from_camera(self) -> None:
        def transform(parent: str, child: str, xyz: tuple[float, float, float]):
            return SimpleNamespace(
                header=SimpleNamespace(
                    frame_id=parent,
                    stamp=SimpleNamespace(sec=1, nanosec=0),
                ),
                child_frame_id=child,
                transform=SimpleNamespace(
                    translation=SimpleNamespace(x=xyz[0], y=xyz[1], z=xyz[2]),
                    rotation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
                ),
            )

        buffer = TfBuffer()
        buffer.add_message(
            "/tf_static",
            SimpleNamespace(
                transforms=[
                    transform("body", "lidar", (10.0, 0.0, 0.0)),
                    transform("body", "camera_optical", (0.0, 2.0, 0.0)),
                ]
            ),
            1_000_000_000,
        )
        buffer.sort()

        lidar_from_camera = buffer.lookup_pose(
            "lidar", "camera_optical", 1_000_000_000, 0
        )

        self.assertIsNotNone(lidar_from_camera)
        self.assertTrue(lidar_from_camera.is_static)
        self.assertEqual(lidar_from_camera.translation, (-10.0, 2.0, 0.0))


class TestAssociationSourceSelection(unittest.TestCase):
    def setUp(self) -> None:
        # Camera source index 1 is skipped and index 2 is reused. LiDAR source
        # index 11 is likewise reused, proving both source kinds share the rule.
        self.groups = [
            group(0, camera_index=0, lidar_index=10),
            group(1, camera_index=2, lidar_index=11),
            group(2, camera_index=2, lidar_index=11),
            group(3, camera_index=5, lidar_index=14),
        ]

    def test_camera_selection_preserves_skipped_and_reused_source_indices(self) -> None:
        self.assertEqual(
            source_index_groups(self.groups, CAMERA_IMAGE_TOPIC, "camera"),
            {0: [0], 2: [1, 2], 5: [3]},
        )

    def test_lidar_selection_uses_the_same_source_index_contract(self) -> None:
        self.assertEqual(
            source_index_groups(self.groups, LIDAR_TOPIC, "lidar"),
            {10: [0], 11: [1, 2], 14: [3]},
        )

    def test_rejects_unknown_source_kind(self) -> None:
        with self.assertRaisesRegex(ValueError, "source_kind"):
            source_index_groups(self.groups, CAMERA_IMAGE_TOPIC, "radar")


class TestCalibratedImagePayload(unittest.TestCase):
    def test_exact_eight_camera_grid_and_geometry_contract(self) -> None:
        calibration = camera_info_to_rectified_calibration(
            camera_info(), CAMERA_TOPIC
        )
        camera_layout = (
            ("camera_fsp_l", 0, 1),
            ("camera_fsp_r", 0, 2),
            ("camera_rsp_l", 1, 1),
            ("camera_rsp_r", 1, 2),
            ("camera_lspf_r", 0, 0),
            ("camera_lspr_l", 1, 0),
            ("camera_rspf_l", 0, 3),
            ("camera_rspr_r", 1, 3),
        )
        cameras = tuple(
            SimpleNamespace(name=name, row=row, col=col)
            for name, row, col in camera_layout
        )
        extrinsics = {
            name: {
                "translation": {"x": float(index), "y": 0.0, "z": 1.0},
                "rotation": {"qx": 0.0, "qy": 0.0, "qz": 0.0, "qw": 1.0},
            }
            for index, (name, _row, _col) in enumerate(camera_layout)
        }
        result = SimpleNamespace(
            lidar_frames={"lidar_top": [SimpleNamespace(ego_pose={
                "position": {"x": 0., "y": 0., "z": 0.},
                "heading": {"qx": 0., "qy": 0., "qz": 0., "qw": 1.},
            })]},
            camera_motion={"cameras": {
                name: {"map_from_camera": [extrinsic]}
                for name, extrinsic in extrinsics.items()
            }},
            camera_frames={
                name: [
                    SimpleNamespace(
                        url=f"https://assets.invalid/{name}.jpg",
                        asset_key=f"camera_original/{name}/source_000000.jpg",
                    )
                ]
                for name, _row, _col in camera_layout
            },
            camera_calibrations={name: calibration for name, _row, _col in camera_layout},
            camera_extrinsics={"lidar_top": extrinsics},
        )

        images = calibrated_images_for_group(
            SimpleNamespace(cameras=cameras), result, "lidar_top", 0
        )

        self.assertEqual([image["name"] for image in images], [item[0] for item in camera_layout])
        self.assertEqual(
            [(image["row"], image["col"]) for image in images],
            [(item[1], item[2]) for item in camera_layout],
        )
        self.assertEqual(
            {(image["row"], image["col"]) for image in images},
            {(row, col) for row in range(2) for col in range(4)},
        )
        for image, (name, _row, _col) in zip(images, camera_layout):
            self.assertEqual(image["url"], f"https://assets.invalid/{name}.jpg")
            self.assertEqual(image["camera_convention"], "OpenCV")
            self.assertEqual(
                image["intrinsics"]["intrinsic_matrix"],
                [
                    [1450.0, 0.0, 1200.0],
                    [0.0, 1451.0, 600.0],
                    [0.0, 0.0, 1.0],
                ],
            )
            self.assertEqual(image["extrinsics"], extrinsics[name])
            self.assertNotIn("distortion", image)


if __name__ == "__main__":
    unittest.main()
