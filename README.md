# segment_ai_wrapper

ROS 2 package for uploading ROS 2 MCAP lidar bags to Segments.ai.

The package provides two executable nodes:

```bash
ros2 run segment_ai_wrapper upload_segments_ros2_mcap.py
ros2 run segment_ai_wrapper delete_segments_dataset.py <owner/dataset_name>
```

## 1. Install dependencies

```bash
sudo apt update
sudo apt install \
  ros-$ROS_DISTRO-rosbag2-storage-mcap \
  ros-$ROS_DISTRO-sensor-msgs-py \
  ros-$ROS_DISTRO-visualization-msgs \
  ros-$ROS_DISTRO-rosidl-runtime-py

python3 -m pip install --user --upgrade segments-ai "numpy<2" PyYAML
```

## 2. Build the package

From the workspace root:

```bash
cd ~/segmentAiWrapper_ws
colcon build --symlink-install --packages-select segment_ai_wrapper
source install/setup.bash
```

Check that the nodes are available:

```bash
ros2 run segment_ai_wrapper upload_segments_ros2_mcap.py --help
ros2 run segment_ai_wrapper delete_segments_dataset.py --help
```

## 3. Store the Segments.ai API key in a text file

Do not put the API key directly in `segments_upload.yaml`.

Create a private text file with exactly one non-empty line: the key itself. Do not add quotes, comments, or YAML formatting.

```bash
nano ~/.segments_ai_api_key
chmod 600 ~/.segments_ai_api_key
```

Example file content:

```text
YOUR_SEGMENTS_API_KEY
```

The upload and delete nodes read this path from:

```yaml
segments_ai:
  api_key_file: "~/.segments_ai_api_key"
```

There is no `api_key` field in YAML anymore. The nodes do not read a key from YAML.

You can also override the key-file path from the command line:

```bash
ros2 run segment_ai_wrapper upload_segments_ros2_mcap.py --api-key-file ~/.segments_ai_api_key
```

## 4. Configure upload YAML for the new bag

Edit:

```bash
nano ~/segmentAiWrapper_ws/src/segment_ai_wrapper/config/segments_upload.yaml
```

Current new-bag config:

```yaml
segments_ai:
  api_key_file: "~/.segments_ai_api_key"

  dataset: "dean_village_fastlio_map_tracks_2026_02_25"
  sample_name: "fastlio_map_output_fix_verify_lidar_top_result_tracks"
  labelset: "ground-truth"

  create_dataset: true
  organization: "UniversityofEdinburgh"
  dataset_description: "Dean Village FAST-LIO map-frame MCAP upload with lidar-top point clouds, result track boxes, and TF-derived ego poses"

rosbag:
  bag: "~/ros2_ws/bags/fastlio_map_output_fix_verify"
  cloud_topic: "/sensor/lidar/top/points"
  boxes_topic: "/result_tracks_boxes3d"
  class_source_topic: "/result_boxes3d"

  # Used only when upload.add_ego_pose is true.
  # If sensor_frame is empty, the PointCloud2 header.frame_id is used.
  tf_topics:
    - "/tf"
    - "/tf_static"
  world_frame: "map"
  sensor_frame:

upload:
  stride: 1
  max_frames:
  include_bounds: true
  upload_labels: true
  dry_run: false
  max_label_delta_ms: 100.0
  max_class_match_distance_m: 3.0

  # Adds per-frame Segments ego_pose from /tf and /tf_static.
  # If the cloud frame_id is already map, this becomes an identity pose.
  add_ego_pose: true
  max_tf_delta_ms: 250.0

  fallback_category_id: 14

  # Detector class convention:
  # 0 car, 1 truck, 2 construction_vehicle, 3 bus, 4 trailer,
  # 5 barrier, 6 motorcycle, 7 bicycle, 8 pedestrian, 9 traffic_cone
  class_map:
    0: 2     # vehicle_car
    1: 6     # vehicle_truck
    2: 14    # unknown: construction_vehicle
    3: 1     # vehicle_bus
    4: 14    # unknown: trailer
    5: 14    # unknown: barrier
    6: 13    # vehicle_motorbike
    7: 9     # vru_bicycle
    8: 10    # vru_pedestrian
    9: 14    # unknown: traffic_cone
```

Important topics in the new bag:

- Point cloud: `/sensor/lidar/top/points`
- Tracking boxes: `/result_tracks_boxes3d`
- TF: `/tf` and `/tf_static`
- Map/world frame: `map`

The wrapper assumes the lidar points and marker boxes are already in compatible coordinates. With this bag, both lidar and `/result_tracks_boxes3d` are expected to be based on the `map` TF link.

## 5. Dry run without uploading

Use this first to test bag reading, topic compatibility, TF, and label generation:

```bash
cd ~/segmentAiWrapper_ws
source install/setup.bash

ros2 run segment_ai_wrapper upload_segments_ros2_mcap.py \
  --config ~/segmentAiWrapper_ws/src/segment_ai_wrapper/config/segments_upload.yaml \
  --dry-run \
  --max-frames 5
```

Dry run does not upload assets, samples, or labels. It will print:

- configured topic compatibility results
- PointCloud2 `frame_id` values
- MarkerArray `frame_id` values
- first MarkerArray namespace/type/text summary
- TF message counts when `add_ego_pose: true`
- prepared cuboid annotation counts

If `~/.segments_ai_api_key` does not exist yet, dry run continues with a warning because uploading is disabled.

## 6. Upload the bag

```bash
cd ~/segmentAiWrapper_ws
source install/setup.bash

ros2 run segment_ai_wrapper upload_segments_ros2_mcap.py \
  --config ~/segmentAiWrapper_ws/src/segment_ai_wrapper/config/segments_upload.yaml
```

Use a new `sample_name` if you upload the same bag more than once.

## 7. Delete a Segments.ai dataset

The delete helper also reads only the key-file path from the config. It does not read a raw key from YAML.

Interactive safe delete:

```bash
ros2 run segment_ai_wrapper delete_segments_dataset.py \
  UniversityofEdinburgh/dean_village_fastlio_map_tracks_2026_02_25 \
  --config ~/segmentAiWrapper_ws/src/segment_ai_wrapper/config/segments_upload.yaml
```

You must type the full dataset name exactly when prompted.

Non-interactive delete:

```bash
ros2 run segment_ai_wrapper delete_segments_dataset.py \
  UniversityofEdinburgh/dean_village_fastlio_map_tracks_2026_02_25 \
  --config ~/segmentAiWrapper_ws/src/segment_ai_wrapper/config/segments_upload.yaml \
  --yes
```

## 8. Notes

When `create_dataset: true`, use dataset name only plus organization:

```yaml
dataset: "dean_village_fastlio_map_tracks_2026_02_25"
organization: "UniversityofEdinburgh"
```

When `create_dataset: false`, use the full dataset identifier:

```yaml
dataset: "UniversityofEdinburgh/existing_dataset_name"
```

The wrapper does not intentionally overwrite existing Segments.ai samples. Use a new `sample_name` or delete the old dataset/sample first.

Do not commit real API keys. If a key is exposed, rotate it in Segments.ai.
