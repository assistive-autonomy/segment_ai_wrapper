#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
readonly PROJECT_ROOT

LOCAL_ENV_FILE=$(realpath -m -- "${SEGMENTS_UPLOAD_LOCAL_ENV:-${PROJECT_ROOT}/config/segments_upload.local.env}")
readonly LOCAL_ENV_FILE
if [[ -e "${LOCAL_ENV_FILE}" ]]; then
  if [[ ! -f "${LOCAL_ENV_FILE}" || ! -r "${LOCAL_ENV_FILE}" ]]; then
    echo "ERROR: local settings are not a readable file: ${LOCAL_ENV_FILE}" >&2
    exit 1
  fi
  set -a
  # shellcheck source=/dev/null
  source "${LOCAL_ENV_FILE}"
  set +a
fi

CONFIG_FILE=$(realpath -m -- "${SEGMENTS_UPLOAD_CONFIG:-${PROJECT_ROOT}/config/segments_upload.yaml}")
readonly CONFIG_FILE
ASSOCIATION_SOURCE=$(realpath -m -- "${MULTI_LIDAR_CAM_ASSOCIATION_ROOT:-/absolute/path/to/multi_lidar_cam_association}")
readonly ASSOCIATION_SOURCE
API_KEY_FILE=$(realpath -m -- "${SEGMENTS_AI_API_KEY_FILE:-/absolute/path/to/segments_ai_api_key}")
readonly API_KEY_FILE
BAG_ROOT=$(realpath -m -- "${SEGMENTS_BAG_ROOT:-/absolute/path/to/annotation_output_root}")
readonly BAG_ROOT
readonly ROS_BASE_IMAGE="${SEGMENTS_ROS_BASE_IMAGE:-offline-adas-ros-jazzy:local}"
readonly UPLOAD_IMAGE="${SEGMENTS_UPLOAD_IMAGE:-segment-ai-ros-jazzy:local}"
readonly ROS_WORKSPACE="${PROJECT_ROOT}/.ros_ws"
readonly UPLOADER="${PROJECT_ROOT}/upload_segments_multisensor.py"

fail() {
  echo "ERROR: $*" >&2
  exit 1
}

command -v docker >/dev/null 2>&1 || fail "docker is required"
[[ -r "${CONFIG_FILE}" ]] || fail "upload config is not readable: ${CONFIG_FILE}"
[[ -r "${UPLOADER}" ]] || fail "multisensor uploader is not readable: ${UPLOADER}"
[[ -d "${ASSOCIATION_SOURCE}" ]] || fail "association package is missing: ${ASSOCIATION_SOURCE}"
[[ -r "${ASSOCIATION_SOURCE}/package.xml" ]] || fail "association package.xml is not readable"
[[ -d "${BAG_ROOT}" ]] || fail "bag root is missing: ${BAG_ROOT}"

PREFLIGHT_ONLY=false
for argument in "$@"; do
  if [[ "${argument}" == "--api-key-file" || "${argument}" == --api-key-file=* ]]; then
    fail "do not pass --api-key-file to upload.sh; set SEGMENTS_AI_API_KEY_FILE instead"
  fi
  if [[ "${argument}" == "--preflight-only" ]]; then
    PREFLIGHT_ONLY=true
  fi
done
if [[ "${PREFLIGHT_ONLY}" == false ]]; then
  [[ -r "${API_KEY_FILE}" ]] || fail "Segments.ai API-key file is not readable: ${API_KEY_FILE}"
fi

mkdir -p -- "${ROS_WORKSPACE}/src" "${PROJECT_ROOT}/.segments_upload_state" "${PROJECT_ROOT}/.segments_upload_work"

readonly ASSOCIATION_LINK="${ROS_WORKSPACE}/src/multi_lidar_cam_association"
if [[ -L "${ASSOCIATION_LINK}" ]]; then
  CURRENT_TARGET=$(readlink -- "${ASSOCIATION_LINK}")
  if [[ "${CURRENT_TARGET}" != "${ASSOCIATION_SOURCE}" ]]; then
    unlink -- "${ASSOCIATION_LINK}"
    ln -s -- "${ASSOCIATION_SOURCE}" "${ASSOCIATION_LINK}"
  fi
elif [[ -e "${ASSOCIATION_LINK}" ]]; then
  fail "expected an association-package symlink at ${ASSOCIATION_LINK}"
else
  ln -s -- "${ASSOCIATION_SOURCE}" "${ASSOCIATION_LINK}"
fi

echo "Upload config:       ${CONFIG_FILE}"
if [[ -f "${LOCAL_ENV_FILE}" ]]; then
  echo "Local settings:      ${LOCAL_ENV_FILE}"
fi
echo "Association package: ${ASSOCIATION_SOURCE}"
echo "Bag root:            ${BAG_ROOT}"
echo "Container image:     ${UPLOAD_IMAGE}"

case "${SEGMENTS_REBUILD_IMAGE:-0}" in
  0)
    if docker image inspect "${UPLOAD_IMAGE}" >/dev/null 2>&1; then
      echo "Reusing container image: ${UPLOAD_IMAGE}"
    else
      echo "Container image is missing; building it once: ${UPLOAD_IMAGE}"
      docker build \
        --build-arg "ROS_BASE_IMAGE=${ROS_BASE_IMAGE}" \
        --tag "${UPLOAD_IMAGE}" \
        "${PROJECT_ROOT}"
    fi
    ;;
  1)
    echo "Rebuilding container image: ${UPLOAD_IMAGE}"
    docker build \
      --build-arg "ROS_BASE_IMAGE=${ROS_BASE_IMAGE}" \
      --tag "${UPLOAD_IMAGE}" \
      "${PROJECT_ROOT}"
    ;;
  *)
    fail "SEGMENTS_REBUILD_IMAGE must be 0 or 1"
    ;;
esac

CONTAINER_SCRIPT='
set -Eeuo pipefail
project_root=$1
ros_workspace=$2
config_file=$3
api_key_file=$4
bag_root=$5
shift 5

export HOME=/tmp/segment-ai-wrapper-home
mkdir -p "${HOME}"

set +u
source /opt/ros/jazzy/setup.bash
set -u

cd "${ros_workspace}"
colcon build \
  --symlink-install \
  --packages-select multi_lidar_cam_association \
  --cmake-args -DCMAKE_BUILD_TYPE=Release

set +u
source "${ros_workspace}/install/setup.bash"
set -u

cd "${project_root}"
exec /opt/segments-venv/bin/python \
  "${project_root}/upload_segments_multisensor.py" \
  --config "${config_file}" \
  --api-key-file "${api_key_file}" \
  --bag-root "${bag_root}" \
  "$@"
'

DOCKER_ARGUMENTS=(
  --rm
  --init
  --user "$(id -u):$(id -g)"
  --volume "${PROJECT_ROOT}:${PROJECT_ROOT}"
  --volume "${ASSOCIATION_SOURCE}:${ASSOCIATION_SOURCE}:ro"
  --volume "${BAG_ROOT}:${BAG_ROOT}:ro"
  --volume "${CONFIG_FILE}:${CONFIG_FILE}:ro"
  --workdir "${PROJECT_ROOT}"
)
if [[ "${PREFLIGHT_ONLY}" == false ]]; then
  DOCKER_ARGUMENTS+=(--volume "${API_KEY_FILE}:${API_KEY_FILE}:ro")
fi

docker run "${DOCKER_ARGUMENTS[@]}" \
  "${UPLOAD_IMAGE}" \
  bash -lc "${CONTAINER_SCRIPT}" bash \
  "${PROJECT_ROOT}" "${ROS_WORKSPACE}" "${CONFIG_FILE}" "${API_KEY_FILE}" \
  "${BAG_ROOT}" "$@"
