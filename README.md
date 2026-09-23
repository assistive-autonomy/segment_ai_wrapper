# segment_ai_wrapper

Configure the dataset and tracked-bag name pattern in
`config/segments_upload.yaml`. Set `SEGMENTS_BAG_ROOT` in the ignored
`config/segments_upload.local.env`; every matching directory anywhere below
that root is uploaded. Keep the API key private:

```bash
chmod 600 /path/to/segments_ai_api_key
```

Each association group uploads four deskewed LiDARs and the exact eight selected
original JPEGs. Every LiDAR frame carries CameraInfo/TF calibration for those
images; the complete original `/tf` and `/tf_static` tree is also retained.
Camera overlays compensate ego motion between the deskew reference and each
camera's top-LiDAR trigger phase, without changing associations or timestamps.
See [camera timing and existing-sample repair](docs/camera_motion.md).
Motion extrapolation stays capped at 110 ms. A separately bounded 150 ms hold
is allowed only before the first FAST_LIO pose when its first two poses are
stationary; the uploader reports the affected points explicitly.

## Upload samples

```bash
./upload.sh --preflight-only  # validate locally; uploads nothing
./upload.sh                   # upload or resume all selected bags
./upload.sh --verify-only     # verify the remote sample set and prelabels
```

The image is built only when missing. Force a rebuild when needed with
`SEGMENTS_REBUILD_IMAGE=1 ./upload.sh --preflight-only`.

## Delete samples

```bash
./delete.sh --list-samples
./delete.sh --sample EXACT_SAMPLE_NAME
./delete.sh --sample-uuid EXACT_UUID
```

Deletion requires typing the full UUID. To use another dataset:

```bash
./delete.sh UniversityofEdinburgh/another_dataset --list-samples
./delete.sh UniversityofEdinburgh/another_dataset --sample EXACT_SAMPLE_NAME
```

Local bags and upload state remain, so a selected deleted sample is recreated
by the next `./upload.sh`.

## Delete a dataset

```bash
./delete.sh --delete-dataset
./delete.sh UniversityofEdinburgh/another_dataset --delete-dataset
```

Dataset deletion requires typing the full `owner/name`. A later upload will
recreate it when `segments_ai.create_dataset` is `true`.
