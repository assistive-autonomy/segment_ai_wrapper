#!/usr/bin/env python3
"""Prepare/review/apply an exact-sample camera repair; never delete or upload assets.

Preparation is read-only remotely. Applying requires a saved candidate, the exact
dataset AND UUID, and an unchanged remote sample. Original payload and label are
saved with mode 600. Labels are never sent to an update endpoint.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

import upload_segments_multisensor as u
from camera_motion import (
    build_camera_motion, camera_extrinsic_at_frame, scan_phase_from_message,
    transform_from_dict, pose_at_exposure,
)
from lidar_deskew import LIDAR_DESKEW_METHOD, RigidTransform


def private_json(path, data):
    # Exclusive creation: never overwrite a rollback snapshot.
    with path.open("x", encoding="utf-8") as stream:
        os.chmod(path, 0o600)
        json.dump(data, stream, allow_nan=False)


def settings_from_sample(sample):
    meta = sample["metadata"]
    contract = meta["camera_geometry_contract"]
    names = meta["sensor_order"]
    lidars = tuple(u.Sensor(n, t) for n, t in zip(names, meta["lidar_topics"]))
    cameras = tuple(u.Sensor(n, contract["cameras"][n]["image_topic"],
                            contract["cameras"][n]["camera_info_topic"],
                            contract["cameras"][n]["row"], contract["cameras"][n]["col"])
                    for n in names[len(lidars):])
    return SimpleNamespace(
        lidars=lidars, cameras=cameras,
        association_topic=meta["association_topic"], tf_topics=tuple(meta["tf_topics"]),
        world_frame=meta["world_frame"], body_frame=meta["lidar_motion_frame"],
        max_tf_delta_ns=500_000_000,
        max_pose_extrapolation_ns=int(meta["lidar_pose_extrapolation_limit_ns"]),
        max_startup_pose_hold_ns=int(meta["lidar_startup_pose_hold_limit_ns"]),
    )


def unchanged_non_geometry(before, after):
    left, right = copy.deepcopy(before), copy.deepcopy(after)
    for attributes in (left, right):
        for sensor in attributes["sensors"]:
            for frame in sensor["attributes"]["frames"]:
                for image in frame.get("images", []):
                    image.pop("extrinsics", None)
    if left != right:
        raise RuntimeError("repair would change assets, sensor ordering, timestamps or other attributes")


RAW_PROFILE = "slam_segment_ai_raw_multisensor_v1"


def is_raw_sample(sample):
    meta = sample["metadata"]
    if meta.get("upload_profile") == RAW_PROFILE:
        if (meta.get("data_status") != "raw_data" or meta.get("contains_labels") is not False
                or any(k.startswith("tracking_") for k in meta)):
            raise RuntimeError("raw repair requires an unlabeled raw_data metadata contract")
        return True
    if meta.get("upload_profile") not in (
        "associated_multisensor_original_8camera_v4", u.UPLOAD_PROFILE
    ):
        raise RuntimeError("unsupported sample upload profile for geometry repair")
    return False


def verify_candidate(sample):
    is_raw_sample(sample)
    settings = settings_from_sample(sample)
    # The geometry contract is identical for raw and pre-labelled samples.
    # Validate it under the shared verifier's profile WITHOUT changing the
    # actual sample's raw/pre-labelled status or metadata.
    meta = dict(sample["metadata"], upload_profile=u.UPLOAD_PROFILE)
    u.verify_remote_camera_geometry(settings, sample["name"],
        sample["attributes"]["sensors"], meta, meta["association_group_count"])


def prepare(sample, out):
    raw = is_raw_sample(sample)
    old_contract = sample["metadata"]["camera_geometry_contract"]
    if sample["metadata"].get("camera_geometry_sha256") != u.canonical_sha256(old_contract):
        raise RuntimeError("existing camera geometry contract digest mismatch")
    if sample["metadata"].get("camera_geometry") != "ros_rectified_camera_info_tf_v1":
        raise RuntimeError("repair requires the exact legacy static-camera geometry version")
    if sample["metadata"]["lidar_geometry"] != LIDAR_DESKEW_METHOD:
        raise RuntimeError("repair requires unchanged, versioned FastLIO-deskewed clouds")
    settings = settings_from_sample(sample)
    mcap = Path(sample["metadata"]["source_mcap"])
    u.validate_remote_source(SimpleNamespace(name=sample["name"], metadata=sample["metadata"]), mcap)
    reader = u._reader(mcap)
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    del reader
    groups = u.read_association_groups(settings, mcap, types)
    sensors = {s["name"]: s["attributes"]["frames"] for s in sample["attributes"]["sensors"]}
    for sensor in (*settings.lidars, *settings.cameras):
        frames = sensors[sensor.name]
        if len(frames) != len(groups):
            raise RuntimeError("remote/source association group count differs")
        for index, frame in enumerate(frames):
            group = groups[index]
            stamp = {**group.lidar_timestamps_ns, **group.camera_timestamps_ns}[sensor.topic]
            if int(frame["timestamp"]) != stamp:
                raise RuntimeError(f"source association mismatch: {sensor.name}, {index}")
    if any(g.reference_lidar_topic != "/sensor/lidar/top/points" or
           g.camera_header_offsets_ns != groups[0].camera_header_offsets_ns for g in groups):
        raise RuntimeError("inconsistent association reference/offsets")
    print("Reading source trajectory and top-LiDAR phases only (no asset export).", flush=True)
    trajectory, tf = u.read_deskew_geometry(settings, mcap, types)
    top = next(s for s in settings.lidars if s.topic == groups[0].reference_lidar_topic)
    selected = {g.lidar_source_indices[top.topic] for g in groups}
    reader = u._reader(mcap)
    reader.set_filter(rosbag2_py.StorageFilter(topics=[top.topic]))
    cls = get_message(types[top.topic])
    phases, source_index, top_frame_id = [], 0, None
    while reader.has_next():
        _, data, _ = reader.read_next()
        if source_index in selected:
            message = deserialize_message(data, cls)
            frame = u.normalize_frame_id(message.header.frame_id)
            if top_frame_id is not None and top_frame_id != frame:
                raise RuntimeError("top LiDAR changes coordinate frame")
            top_frame_id = frame
            phases.append(scan_phase_from_message(message))
        source_index += 1
    del reader
    if len(phases) != len(selected):
        raise RuntimeError("missing selected top-LiDAR source records")
    static = tf.lookup_pose(settings.body_frame, top_frame_id, groups[0].timestamp_ns, settings.max_tf_delta_ns)
    if static is None or not static.is_static:
        raise RuntimeError("missing static body<-top extrinsic")
    body_from_top = RigidTransform(np.asarray(static.translation), np.asarray(static.rotation))
    # Validate the unchanged uploaded reference poses against this source trajectory.
    for lidar in settings.lidars:
        frame_id = sample["metadata"]["camera_geometry_contract"]["lidars"][lidar.name]["reference_frame"]
        rig = tf.lookup_pose(settings.body_frame, frame_id, groups[0].timestamp_ns, settings.max_tf_delta_ns)
        if rig is None or not rig.is_static:
            raise RuntimeError("missing static LiDAR rig calibration")
        body_from_lidar = RigidTransform(np.asarray(rig.translation), np.asarray(rig.rotation))
        for frame in sensors[lidar.name]:
            pose, _ = pose_at_exposure(trajectory, int(frame["timestamp"]),
                settings.max_pose_extrapolation_ns, settings.max_startup_pose_hold_ns)
            expected = u.rigid_ego_pose(pose.compose(body_from_lidar))
            u._assert_numeric_structure_close(frame["ego_pose"], expected, "source_ego_pose")
    candidate = copy.deepcopy(sample)
    contract = candidate["metadata"]["camera_geometry_contract"]
    motion = build_camera_motion(
        phases, {n: transform_from_dict(v) for n, v in contract["lidars"][top.name]["cameras"].items()},
        {c.name: groups[0].camera_header_offsets_ns[c.topic] for c in settings.cameras},
        {c.name: [int(f["timestamp"]) for f in sensors[c.name]] for c in settings.cameras},
        body_from_top, trajectory, settings.max_pose_extrapolation_ns, settings.max_startup_pose_hold_ns)
    for sensor in candidate["attributes"]["sensors"][:len(settings.lidars)]:
        for index, frame in enumerate(sensor["attributes"]["frames"]):
            for image in frame["images"]:
                image["extrinsics"] = camera_extrinsic_at_frame(frame["ego_pose"], motion, image["name"], index)
    unchanged_non_geometry(sample["attributes"], candidate["attributes"])
    contract["version"] = u.CAMERA_GEOMETRY_METHOD
    contract["camera_motion"] = motion
    contract["calibration_source"] = "ROS CameraInfo.P/R, static rig TF, top-LiDAR scan phase and FastLIO poses"
    meta = candidate["metadata"]
    if not raw:
        meta["upload_profile"] = u.UPLOAD_PROFILE
    meta["camera_geometry"] = u.CAMERA_GEOMETRY_METHOD
    meta["camera_geometry_sha256"] = u.canonical_sha256(contract)
    verify_candidate(candidate)
    from pydantic import TypeAdapter
    from segments.typing import SampleAttributes
    TypeAdapter(SampleAttributes).validate_python(candidate["attributes"])
    private_json(out / "original.json", sample)
    private_json(out / "candidate.json", candidate)
    print(json.dumps({k: v for k, v in motion.items() if k != "cameras"}, indent=2))
    print(f"Prepared {len(groups)} groups; assets, timestamps, source records unchanged. No remote write.")


def read_ground_truth(client, uuid):
    from segments.exceptions import NotFoundError
    try:
        return u.plain(client.get_label(uuid, "ground-truth"))
    except NotFoundError:
        return None


def apply_candidate(client, uuid, dataset, work_dir):
    """Apply only a reviewed/prepared exact-sample geometry delta, label-safe."""
    original = json.loads((work_dir / "original.json").read_text())
    candidate = json.loads((work_dir / "candidate.json").read_text())
    current = u.plain(client.get_sample(uuid))
    for item in (original, candidate, current):
        if item["uuid"] != uuid or item["dataset_full_name"] != dataset:
            raise RuntimeError("exact dataset/UUID scope mismatch")
    for key in ("name", "attributes", "metadata"):
        if current[key] != original[key]:
            raise RuntimeError("remote sample changed since preparation; refusing stale update")
    if candidate["name"] != original["name"]:
        raise RuntimeError("repair must not rename a sample")
    unchanged_non_geometry(original["attributes"], candidate["attributes"])
    allowed = {"upload_profile", "camera_geometry", "camera_geometry_contract", "camera_geometry_sha256"}
    for key in set(original["metadata"]) | set(candidate["metadata"]):
        if key not in allowed and original["metadata"].get(key) != candidate["metadata"].get(key):
            raise RuntimeError(f"repair would change non-geometry metadata: {key}")
    raw = is_raw_sample(original)
    if is_raw_sample(candidate) != raw:
        raise RuntimeError("repair must not change raw/pre-labelled status")
    verify_candidate(candidate)
    before_label = read_ground_truth(client, uuid)
    if raw and before_label is not None:
        raise RuntimeError("refusing automatic raw repair of a sample that now has a label")
    private_json(work_dir / "label_before.json", before_label)
    client.update_sample(uuid, attributes=candidate["attributes"], metadata=candidate["metadata"])
    after_object = client.get_sample(uuid)
    after = u.plain(after_object)
    private_json(work_dir / "after.json", after)
    for key in ("attributes", "metadata"):
        if after[key] != candidate[key]:
            raise RuntimeError(f"remote {key} differs after repair; rollback snapshot retained")
    after_label = read_ground_truth(client, uuid)
    private_json(work_dir / "label_after.json", after_label)
    if before_label != after_label:
        raise RuntimeError("label changed during repair; snapshots retained, no label overwrite attempted")
    print(f"Repaired exactly {uuid}; UUID, assets, timestamps and label state unchanged.")
    return after_object


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--sample-uuid", required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--api-key-file", type=Path)
    parser.add_argument("--snapshot", type=Path, help="offline preparation from a saved GET response")
    parser.add_argument("--apply", action="store_true", help="apply the saved, reviewed candidate only")
    args = parser.parse_args()
    os.umask(0o077)
    args.work_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    client = u.make_client(args.api_key_file.read_text().strip()) if args.api_key_file else None
    if args.apply:
        if client is None or args.snapshot:
            parser.error("--apply requires --api-key-file and no --snapshot")
        apply_candidate(client, args.sample_uuid, args.dataset, args.work_dir)
        return
    if args.snapshot:
        sample = json.loads(args.snapshot.read_text())
    elif client:
        sample = u.plain(client.get_sample(args.sample_uuid))
    else:
        parser.error("preparation requires --snapshot or --api-key-file")
    if sample["uuid"] != args.sample_uuid or sample["dataset_full_name"] != args.dataset:
        raise RuntimeError("exact dataset/UUID scope mismatch")
    prepare(sample, args.work_dir)


if __name__ == "__main__":
    main()
