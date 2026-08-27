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
API_KEY_FILE=$(realpath -m -- "${SEGMENTS_AI_API_KEY_FILE:-/absolute/path/to/segments_ai_api_key}")
readonly API_KEY_FILE
readonly ROS_BASE_IMAGE="${SEGMENTS_ROS_BASE_IMAGE:-offline-adas-ros-jazzy:local}"
readonly ADMIN_IMAGE="${SEGMENTS_UPLOAD_IMAGE:-segment-ai-ros-jazzy:local}"
readonly DELETE_HELPER="${PROJECT_ROOT}/delete_segments_dataset.py"

fail() {
  echo "ERROR: $*" >&2
  exit 1
}

command -v docker >/dev/null 2>&1 || fail "docker is required"
[[ -r "${CONFIG_FILE}" ]] || fail "Segments.ai config is not readable: ${CONFIG_FILE}"
[[ -r "${DELETE_HELPER}" ]] || fail "deletion helper is not readable: ${DELETE_HELPER}"

HELP_ONLY=false
for argument in "$@"; do
  if [[ "${argument}" == "--config" || "${argument}" == --config=* ]]; then
    fail "do not pass --config to delete.sh; set SEGMENTS_UPLOAD_CONFIG instead"
  fi
  if [[ "${argument}" == "--api-key-file" || "${argument}" == --api-key-file=* ]]; then
    fail "do not pass --api-key-file to delete.sh; set SEGMENTS_AI_API_KEY_FILE instead"
  fi
  if [[ "${argument}" == "--help" || "${argument}" == "-h" ]]; then
    HELP_ONLY=true
  fi
done

if [[ "${HELP_ONLY}" == false ]]; then
  [[ -r "${API_KEY_FILE}" ]] || fail "Segments.ai API-key file is not readable: ${API_KEY_FILE}"
fi

case "${SEGMENTS_REBUILD_IMAGE:-0}" in
  0)
    if docker image inspect "${ADMIN_IMAGE}" >/dev/null 2>&1; then
      echo "Reusing container image: ${ADMIN_IMAGE}"
    else
      echo "Container image is missing; building it once: ${ADMIN_IMAGE}"
      docker build \
        --build-arg "ROS_BASE_IMAGE=${ROS_BASE_IMAGE}" \
        --tag "${ADMIN_IMAGE}" \
        "${PROJECT_ROOT}"
    fi
    ;;
  1)
    echo "Rebuilding container image: ${ADMIN_IMAGE}"
    docker build \
      --build-arg "ROS_BASE_IMAGE=${ROS_BASE_IMAGE}" \
      --tag "${ADMIN_IMAGE}" \
      "${PROJECT_ROOT}"
    ;;
  *)
    fail "SEGMENTS_REBUILD_IMAGE must be 0 or 1"
    ;;
esac

DOCKER_ARGUMENTS=(
  --rm
  --init
  --interactive
  --user "$(id -u):$(id -g)"
  --volume "${PROJECT_ROOT}:${PROJECT_ROOT}:ro"
  --volume "${CONFIG_FILE}:${CONFIG_FILE}:ro"
  --workdir "${PROJECT_ROOT}"
)
if [[ "${HELP_ONLY}" == false ]]; then
  DOCKER_ARGUMENTS+=(--volume "${API_KEY_FILE}:${API_KEY_FILE}:ro")
fi

docker run "${DOCKER_ARGUMENTS[@]}" \
  "${ADMIN_IMAGE}" \
  /opt/segments-venv/bin/python \
  "${DELETE_HELPER}" \
  --config "${CONFIG_FILE}" \
  --api-key-file "${API_KEY_FILE}" \
  "$@"
