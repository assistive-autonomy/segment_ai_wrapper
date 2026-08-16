# segment_ai_wrapper

Batch uploader for the EIDF automatic-annotation output bags. One command discovers every completed bag under `/mnt/data/test_data/output/segment_samples`, aligns its sensors by association group, and creates one prelabelled multisensor sequence in [UniversityofEdinburgh/segment_samples](https://app.segments.ai/UniversityofEdinburgh/segment_samples).

Each bag directory becomes one Segments.ai sample. For example:

```text
/mnt/data/test_data/output/segment_samples/
  2026_07_24-14_42_17_deanvillage_standrewsq_0_fastlio_associated_bev_tracked/
  2026_07_24-14_42_17_deanvillage_standrewsq_1_fastlio_associated_bev_tracked/
```

creates two samples named after those directories. Re-running the uploader resumes incomplete asset uploads and does not create duplicate samples.

## Uploaded data contract

The dataset task type is `multisensor-sequence`. Every sequence uses `/multi_lidar_cam_association/groups` as its frame index and synchronization contract. LiDAR records are resolved by the association source indices, each rendered camera timestamp is checked against its raw-camera association entry, and the tracking sequence is accepted only when its producer offset from the association timeline remains stable. The uploader does not independently zip or nearest-time-match sensor messages.

Four `pointcloud-cuboid-sequence` sensors are uploaded:

- `lidar_top`: `/sensor/lidar/top/points`
- `lidar_front`: `/sensor/lidar/front/points`
- `lidar_left`: `/sensor/lidar/left/points`
- `lidar_right`: `/sensor/lidar/right/points`

Every raw LiDAR sweep is motion-compensated point by point before upload. The
uploader reads the signed nanosecond offsets carried in each point's
`time_stamp`, interpolates the recorded FastLIO `map -> body` trajectory, and
rebases the corrected points into the LiDAR frame at the original message
timestamp. The matching [Segments.ai `ego_pose`](https://docs.segments.ai/reference/sample-types#ego-pose)
therefore reconstructs the same map-frame
geometry used by the tracking cuboids, without changing association order or
source timestamps. A bounded 110 ms constant-motion extrapolation covers only
the trajectory boundaries at the start or end of a bag; it is recorded in the
sample metadata together with input/output point counts and scan spans.

Six `image-vector-sequence` sensors are uploaded:

- `camera_fsp_l_bev_detections`: `/bevfusion/cameras/fsp_l/detections/compressed`
- `camera_rsp_l_bev_detections`: `/bevfusion/cameras/rsp_l/detections/compressed`
- `camera_lspf_r_bev_detections`: `/bevfusion/cameras/lspf_r/detections/compressed`
- `camera_lspr_l_bev_detections`: `/bevfusion/cameras/lspr_l/detections/compressed`
- `camera_rspf_l_bev_detections`: `/bevfusion/cameras/rspf_l/detections/compressed`
- `camera_rspr_r_bev_detections`: `/bevfusion/cameras/rspr_r/detections/compressed`

These JPEGs already have the BEV detections projected and rendered into the pixels. The bags do not contain separate machine-readable 2D detections, so the camera label frames are intentionally empty; the visible camera boxes remain part of each uploaded image.

The editable prelabels are map-frame 3D tracking cuboids from `/bevfusion/tracks`. Labels are added to the configured `ground-truth` labelset with Segments.ai status `PRELABELED`. Track IDs, full cuboid quaternions, yaw, dimensions, and the mapping back to the original tracking objects are preserved. The configured taxonomy is deliberately one-to-one with the producer classes:

| Category ID | Class |
| ---: | --- |
| 1 | `car` |
| 2 | `truck` |
| 3 | `construction_vehicle` |
| 4 | `bus` |
| 5 | `trailer` |
| 6 | `barrier` |
| 7 | `motorcycle` |
| 8 | `bicycle` |
| 9 | `pedestrian` |
| 10 | `traffic_cone` |

An unconfigured class is an error; it is never silently collapsed into an `unknown` category.

The uploader reads every transform from `/tf` and `/tf_static`. It resolves `map` to each LiDAR frame for the corresponding point-cloud `ego_pose`. It also serializes every dynamic and static transform record to a normalized, gzipped JSONL sidecar, uploads those bytes with Segments.ai's permitted `.bin` asset suffix, and records its URL, encoding, counts, and frame-edge inventory in the sample metadata. Segments.ai does not expose TF as a native visual sensor, so the sidecar is the complete semantic representation of the bag transforms.

## Configuration

The checked-in [segments_upload.yaml](config/segments_upload.yaml) contains the
shared dataset, topics, taxonomy, validation policy, and EIDF-compatible
defaults. Machine-specific overrides belong in the ignored
`config/segments_upload.local.env`, never in `upload.sh`. Create it once on
each machine:

```bash
cp config/segments_upload.local.env.example \
  config/segments_upload.local.env
```

Set these five machine-local values in that file:

```bash
MULTI_LIDAR_CAM_ASSOCIATION_ROOT=/absolute/path/to/multi_lidar_cam_association
SEGMENTS_AI_API_KEY_FILE=/absolute/path/to/segments_ai_api_key
SEGMENTS_BAG_ROOT=/absolute/path/to/segment_samples
SEGMENTS_ROS_BASE_IMAGE=offline-adas-ros-jazzy:local
SEGMENTS_UPLOAD_IMAGE=segment-ai-ros-jazzy:local
```

The EIDF paths and image names remain the defaults when the local file is
absent. Each checkout can keep its own paths and Docker image in the ignored
local file. Both machines therefore run the same tracked `./upload.sh` without
conflicting on their local settings.

The API-key file must contain one unquoted line and remain private:

```bash
chmod 600 /absolute/path/to/segments_ai_api_key
```

Do not put the key itself in YAML, logs, shell history, or Git. Explicit
environment variables still override defaults from the local file because the
example uses shell `:=` default assignments.

## One-command upload

Prerequisites are Docker access, the ROS Jazzy base image selected in the local
settings, the association package checkout, and network access for the first
wrapper-image build and Segments.ai upload. The Dockerfile installs the pinned
Segments.ai SDK; use `upload.sh`, not a direct `ros2 run` invocation.

From this repository:

```bash
./upload.sh
```

`upload.sh` builds or reuses the small ROS Jazzy wrapper image, builds the association message package needed to deserialize `AssociationGroup`, and runs the complete batch. It does not rebuild or modify the DeepStream/TensorRT A100 image.

The uploader processes bag directories one at a time. For each sample it validates association groups, required topics, frame counts, TF resolution, and class mappings before publishing the sample and its `PRELABELED` label. Successfully uploaded asset URLs are retained under the ignored local state directory, so an interrupted run can continue without re-uploading completed assets.

If a sample with the same name is already present, the uploader verifies it instead of creating another sample. A completed run checks that every discovered bag has exactly one corresponding sample and a prelabelled label in `UniversityofEdinburgh/segment_samples`.

## Validation commands

Validate every local bag, including every selected point's deskew geometry,
and build the upload payloads without contacting Segments.ai or uploading
assets:

```bash
./upload.sh --preflight-only
```

Verify the remote dataset, expected sample names, and `PRELABELED` labels without uploading:

```bash
./upload.sh --verify-only
```

The normal upload is safe to repeat after either command:

```bash
./upload.sh
```

## Safe sample and dataset deletion

Use the Docker-backed `delete.sh`; it uses the same configured dataset and private API-key file as `upload.sh`. No destructive action is implicit: you must select `--sample`, `--sample-uuid`, or `--delete-dataset`, and the command asks for an exact typed confirmation unless `--yes` is deliberately supplied.

List the current samples without deleting anything:

```bash
./delete.sh --list-samples
```

Delete exactly one sample by exact name:

```bash
./delete.sh --sample 'EXACT_SAMPLE_NAME'
```

You can instead select an already-verified UUID:

```bash
./delete.sh --sample-uuid 'EXACT_SAMPLE_UUID'
```

Deleting the complete configured dataset is a separate explicit action:

```bash
./delete.sh --delete-dataset
```

Pass an `owner/name` positional argument before the action to administer another dataset. The helper resolves and displays the exact remote target before confirmation, scopes sample deletion to that dataset, and verifies that exactly one object disappeared. It never deletes local bags or `.segments_upload_state`. Consequently, running `./upload.sh` after remote deletion will recreate any sample still selected by `bag_glob`, and it will recreate the configured dataset if that dataset was removed.

## Legacy helpers

`upload_segments_ros2_mcap.py` remains available for the older single-LiDAR workflow. The new multisensor uploader also imports its TF and quaternion helpers, so the file is still required and must not be removed yet. `delete_segments_dataset.py` is the Python implementation behind `delete.sh` and remains installed for ROS-package users. The automatic multisensor batch workflow is `upload.sh`; do not use the legacy single-bag uploader for the `segment_samples` dataset.
