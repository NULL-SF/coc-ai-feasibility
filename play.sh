#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
if [[ ! -x .venv/bin/python ]]; then
  echo '还未安装运行环境。先执行 bash install.sh（或 bash install.sh --mode model）。' >&2
  exit 1
fi
exec .venv/bin/python tools/experience.py "$@"
