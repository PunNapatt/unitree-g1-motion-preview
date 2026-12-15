#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
mkdir -p data
export APP_UID="$(id -u)" APP_GID="$(id -g)"
if [[ "${DOCKER_SUDO:-0}" == "1" ]]; then
  exec sudo env "APP_UID=$APP_UID" "APP_GID=$APP_GID" "PREVIEW_PORT=${PREVIEW_PORT:-8003}"     "MUJOCO_GL=${MUJOCO_GL:-egl}" docker compose up --build
fi
exec docker compose up --build
