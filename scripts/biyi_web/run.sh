#!/usr/bin/env bash
set -euo pipefail

BIYIVLA_WEB_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$BIYIVLA_WEB_ROOT"
exec "${BIYIVLA_WEB_PYTHON:-/home/khan/miniconda3/envs/avp_sg100/bin/python}" \
  -m scripts.biyi_web.server "$@"
