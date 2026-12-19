#!/usr/bin/env bash
set -euo pipefail

required_pkg_config=(
  wayland-client
  xkbcommon
  libpipewire-0.3
  egl
  gbm
  libdrm
  xcb-randr
)
missing=()

if ! command -v pkg-config >/dev/null 2>&1; then
  missing+=("pkg-config")
else
  for library in "${required_pkg_config[@]}"; do
    if ! pkg-config --exists "$library"; then
      missing+=("$library")
    fi
  done
fi

for tool in clang; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    missing+=("$tool")
  fi
done

if ! command -v ldconfig >/dev/null 2>&1 \
  || ! ldconfig -p 2>/dev/null | grep -Eq 'libclang(-[0-9]+)?\.so'; then
  if ! find /usr/lib /usr/local/lib -name 'libclang.so*' -print -quit 2>/dev/null | grep -q .; then
    missing+=("libclang")
  fi
fi

if ((${#missing[@]} == 0)); then
  echo "Linux computer-control build dependencies are already installed."
  exit 0
fi

printf 'Missing dependencies: %s\n' "$(IFS=', '; echo "${missing[*]}")"
if [[ ! -t 0 ]]; then
  echo "Run this script in an interactive terminal to approve installation." >&2
  exit 1
fi

read -r -p "Install the missing Linux computer-control dependencies? [y/N] " answer
case "$answer" in
  y|Y|yes|YES) ;;
  *)
    echo "Installation cancelled; no system changes were made."
    exit 1
    ;;
esac

if ! command -v apt-get >/dev/null 2>&1; then
  echo "Automatic installation currently supports Debian and Ubuntu (apt-get) only." >&2
  exit 1
fi

packages=(
  clang
  libclang-dev
  libdrm-dev
  libegl-dev
  libgbm-dev
  libpipewire-0.3-dev
  libwayland-dev
  libxcb-randr0-dev
  libxkbcommon-dev
  pkg-config
)

if ((EUID == 0)); then
  apt-get update
  apt-get install -y "${packages[@]}"
else
  if ! command -v sudo >/dev/null 2>&1; then
    echo "sudo is required to install packages; install them manually or rerun as root." >&2
    exit 1
  fi
  sudo apt-get update
  sudo apt-get install -y "${packages[@]}"
fi

exec "$0"
