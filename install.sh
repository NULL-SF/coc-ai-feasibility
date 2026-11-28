#!/usr/bin/env bash
# Public bootstrap: download this file, then bash it. Uses official GitHub source.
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
  for tool in python3 curl tar; do
    if ! command -v "$tool" >/dev/null 2>&1; then
      echo '安装获取源码需要的 python3、curl、tar（可能要求本机管理员密码）……'
      if [[ "$(id -u)" == 0 ]]; then
        apt-get update
        apt-get install -y python3 curl tar
      else
        sudo apt-get update
        sudo apt-get install -y python3 curl tar
      fi
      break
    fi
  done
  local_root="${COC_INSTALL_DIR:-$HOME/coc-offline-lab}"
  if [[ -e "$local_root" && ! -f "$local_root/tools/install_experience.py" ]]; then
    echo "安装目录已存在且不是本项目，拒绝覆盖：$local_root" >&2; exit 1
  fi
  if [[ ! -e "$local_root" ]]; then
    # Players need current source/data, not Git history or GitHub credentials.
    source_staging="$(mktemp -d "${TMPDIR:-/tmp}/coc-source.XXXXXX")"
    trap 'rm -rf "$source_staging"' EXIT
    curl -fL --retry 3 --connect-timeout 15 --speed-limit 1024 --speed-time 60 \
      https://api.github.com/repos/NULL-SF/coc-ai-feasibility/tarball/main \
      -o "$source_staging/source.tar.gz"
    mkdir "$source_staging/tree"
    tar -xzf "$source_staging/source.tar.gz" --strip-components=1 -C "$source_staging/tree"
    [[ -f "$source_staging/tree/tools/install_experience.py" ]] || { echo '源码包缺少安装入口' >&2; exit 1; }
    mkdir -p "$(dirname "$local_root")"
    mv "$source_staging/tree" "$local_root"
    rm -rf "$source_staging"
    trap - EXIT
  fi
fi
cd "$local_root"
exec python3 tools/install_experience.py "$@"
