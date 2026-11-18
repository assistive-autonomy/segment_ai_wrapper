# Camera timing after LiDAR deskew

The rig triggers cameras when the top LiDAR passes their viewing directions.
Association offsets select the original records; they are not assumed to be
exposure times. The uploader fits native top-LiDAR azimuth against signed
per-point time (normalized exactly as in the existing deskewer), and derives
the camera trigger phases from the calibrated optical directions. It does not
hard-code/subtract 20 ms or alter any original timestamp or association.

The camera pose used for a cloud is:

```text
lidar(reference)_from_camera(exposure)
  = inverse(map_from_lidar(reference)) * map_from_camera(exposure)
```

Exposure time is `image_header - association_offset + measured_capture_phase`.
This retains source residuals and gives a reused image one consistent pose.
Association offsets resolve the rear-camera scan-cycle ambiguity. Phase fitting
rejects inconsistent/nonrotating/incomplete scans (1 degree RMS, 2 ms phase
stability, 3 ms relative header/phase consistency). The 110 ms trajectory
extrapolation and bounded stationary startup policy remain unchanged.

Metadata records `camera_geometry=ros_rectified_camera_info_tf_scan_phase_v2`
and `camera_motion.method=fastlio_camera_scan_phase_v1` inside its geometry
contract, including measured phases and every exposure pose. Verification checks
each embedded camera transform against its cloud ego pose and that contract.
The LiDAR geometry version is unchanged. This assumes the described
direction-triggered rig; it is not a generic hardware clock calibration. It
compensates ego motion, not independently moving objects or rolling shutter.
The rear view straddles the spinning scan boundary; raw-cloud overlay agreement
there is not a valid full-view timing ground truth.

## Existing samples: repair, do not delete

Run `repair_camera_geometry.py` in the uploader/ROS environment. It requires
`--dataset OWNER/NAME --sample-uuid UUID --api-key-file KEY --work-dir NEW_DIR`.
Without `--apply`, it only reads the source bag and remote sample and writes
private `original.json` and `candidate.json` snapshots. Review them first.
Repeat the same command with `--apply` to update that exact sample's camera
extrinsics and geometry metadata only. The UUID, assets, timestamps and labels
are preserved; stale remote state is rejected. Ground-truth label snapshots
are compared before/after. Never commit these snapshots or upload state.

The updated `auto_upload_tartan_dataset` launcher uses this same corrected image.
On rerun it automatically repairs only the selected legacy raw sample in place,
with private rollback snapshots under the dataset's upload-state directory.
Raw samples must remain unlabeled; a sample with a human label is not migrated
automatically. Already corrected raw samples are verified and skipped.

To roll back, use the SDK `update_sample` with that snapshot's exact UUID,
`attributes` and `metadata` from `original.json`, only after checking that the
remote sample still matches `after.json`. Do not delete/recreate the sample or
send labels to an update endpoint.

Both portable launchers use the validated `run-all-segments-uploader:local`
image, including camera timing corrections and the trajectory motion guard.
The maintainer-only `build_uploader_image.sh` rebuilds just the Python layer
and runs unit tests in a separate `:candidate` image before promotion to `:local`.
No FAST_LIO, association, BEVFusion, tracker, TensorRT or orchestrator rebuild
is needed for uploader-only updates.
