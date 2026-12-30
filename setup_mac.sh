#!/bin/bash
# Private installer for the independent CorridorKey Mac wrapper. No system changes.
set -euo pipefail
ROOT="${1:?Usage: setup_mac.sh /path/to/runtime}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$ROOT"
ROOT="$(cd "$ROOT" && pwd)"
OS_VERSION="$(/usr/bin/sw_vers -productVersion)"
OS_MAJOR="${OS_VERSION%%.*}"
if [ "$OS_MAJOR" -lt 14 ]; then
  echo "The pinned runtime requires macOS 14 or newer; the app shell alone supports macOS 12." >&2; exit 1
fi
ARCH="$(uname -m)"
case "$ARCH" in
  arm64) SUB="osx-arm64"; SHA="9288bb5412a65b1f71ee0651292750fe53c91bd49561707a5d4d164d6afdeb6f"; BACKEND=all;;
  x86_64) SUB="osx-64"; SHA="535116f6c9ef426f43ca9500615954951fc6f0664f98d43f0d20bc02d6ee8acf"; BACKEND=mps;;
  *) echo "Unsupported architecture: $ARCH" >&2; exit 1;;
esac
# Runtime is intentionally assembled from the public publishers; this wrapper
# never includes CorridorKey weights or underlying engine in its app bundle.
# Never download to the user's global package cache.
export MAMBA_ROOT_PREFIX="$ROOT/mamba-root"
export UV_CACHE_DIR="$ROOT/uv-cache"
export HF_HOME="$ROOT/hf-cache"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export PIP_CACHE_DIR="$ROOT/pip-cache"
if [ ! -x "$ROOT/.venv/bin/python" ]; then
  free_kb=$(/bin/df -Pk "$ROOT" | /usr/bin/awk 'NR==2 {print $4}')
  if [ "$free_kb" -lt 15728640 ]; then echo "A fresh runtime needs about 15 GiB of free disk for assets and caches." >&2; exit 1; fi
fi
MAMBA="$ROOT/micromamba"
if [ ! -x "$MAMBA" ]; then
  tmp="$(mktemp "$ROOT/.micromamba.XXXXXX")"
  /usr/bin/curl --fail --location --retry 3 --output "$tmp" "https://conda.anaconda.org/conda-forge/$SUB/micromamba-2.10.0-1.tar.bz2"
  actual="$(/usr/bin/shasum -a 256 "$tmp" | awk '{print $1}')"
  if [ "$actual" != "$SHA" ]; then echo "Micromamba download checksum mismatch; refusing to execute." >&2; exit 1; fi
  /usr/bin/tar -xjOf "$tmp" bin/micromamba > "$MAMBA"
  chmod +x "$MAMBA"
  rm -f "$tmp" # only our newly downloaded temporary archive
fi
BOOT="$ROOT/.bootstrap"
if [ ! -x "$BOOT/bin/python3.12" ] || [ ! -x "$BOOT/bin/ffmpeg" ] || [ ! -x "$BOOT/bin/git" ]; then
  "$MAMBA" --no-rc create -y --platform "$SUB" -p "$BOOT" -c conda-forge --strict-channel-priority python=3.12 pip git ffmpeg
fi
export PATH="$BOOT/bin:/usr/bin:/bin:/usr/sbin:/sbin"
"$BOOT/bin/python3.12" "$SCRIPT_DIR/setup_runtime.py" --runtime "$ROOT" --backend "$BACKEND"
echo "Runtime installed. Ready to key clips locally."
