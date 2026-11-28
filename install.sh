#!/usr/bin/env bash
# Public bootstrap: curl -fsSL .../install.sh | bash
set -euo pipefail
for arg in "$@"; do
  if [[ "$arg" == --help || "$arg" == -h ]]; then
    echo '用法: bash install.sh [--mode player|model|showcase] [--no-launch] [--plan] [--skip-system-packages]'
    echo '默认 player：安装并启动真实战斗界面。安装目录可用 COC_INSTALL_DIR 设置。'
    exit 0
  fi
done
local_root=''
if [[ -n "${BASH_SOURCE[0]:-}" && -f "${BASH_SOURCE[0]}" ]]; then
  candidate="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  [[ -f "$candidate/tools/install_experience.py" ]] && local_root="$candidate"
fi
if [[ -z "$local_root" && -f ./tools/install_experience.py ]]; then local_root="$PWD"; fi
if [[ -z "$local_root" ]]; then
  for tool in git python3; do
    if ! command -v "$tool" >/dev/null 2>&1; then
      echo '安装获取源码需要的 git、python3、curl（可能要求本机管理员密码）……'
      if [[ "$(id -u)" == 0 ]]; then
        apt-get update
        apt-get install -y git python3 curl
      else
        sudo apt-get update
        sudo apt-get install -y git python3 curl
      fi
      break
    fi
  done
  local_root="${COC_INSTALL_DIR:-$HOME/coc-offline-lab}"
  if [[ -e "$local_root" && ! -f "$local_root/tools/install_experience.py" ]]; then
    echo "安装目录已存在且不是本项目，拒绝覆盖：$local_root" >&2; exit 1
  fi
  if [[ ! -e "$local_root" ]]; then
    git -c http.version=HTTP/1.1 -c http.lowSpeedLimit=1024 -c http.lowSpeedTime=60 clone https://github.com/NULL-SF/coc-ai-feasibility.git "$local_root"
  fi
fi
cd "$local_root"
exec python3 tools/install_experience.py "$@"
