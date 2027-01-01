#!/usr/bin/env bash
# Builds and tests the Linux release binary in a container with glibc 2.28, so that it also starts on
# older systems (RHEL 8, Debian 10, Ubuntu 20.04 and newer). Needs Docker and a Rust toolchain on the host.
#
# Usage, from the root of the source tree:
#   scripts/build_linux.sh build                         builds target/x86_64-unknown-linux-gnu/release/picgrep
#   scripts/build_linux.sh smoke <archive> [<version>]   checks and starts a packed archive
set -euo pipefail

MAX_GLIBC="2.28"
TARGET="x86_64-unknown-linux-gnu"
# manylinux_2_28 of 2026-12-31, pinned by digest
IMAGE="quay.io/pypa/manylinux_2_28_x86_64@sha256:25f75f7332e4b98ba5076ee23a4214d7e4234a558dd926fc547dac0b6f7400be"
SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

container() {
  local attempt
  for attempt in 1 2 3; do
    docker image inspect "$IMAGE" > /dev/null 2>&1 && break
    docker pull --quiet "$IMAGE" || sleep $((attempt * 10))
  done
  docker run --rm --network none --user "$(id -u):$(id -g)" -e HOME=/tmp "$@"
}

# Fails when a file needs a newer glibc than the one we promise.
check_glibc() {
  local file newest
  for file in "$@"; do
    newest="$(objdump -T "$file" | grep -oE 'GLIBC_[0-9.]+' | sed 's/GLIBC_//' | sort -Vu | tail -n 1)"
    echo "$(basename "$file") needs glibc ${newest:?no glibc symbols found}"
    if [ "$(printf '%s\n' "$newest" "$MAX_GLIBC" | sort -V | tail -n 1)" != "$MAX_GLIBC" ]; then
      echo "::error::$(basename "$file") needs glibc ${newest}, the limit is ${MAX_GLIBC}"
      return 1
    fi
  done
}

build() {
  local sysroot cargo_home target_dir
  sysroot="$(rustc --print sysroot)"
  cargo_home="${CARGO_HOME:-$HOME/.cargo}"
  target_dir="${CARGO_TARGET_DIR:-$PWD/target}"
  mkdir -p "$target_dir"
  # Crates come from the host, the build itself runs without the network.
  cargo fetch --locked --target "$TARGET"
  # shellcheck disable=SC2016  # $1 and $2 belong to the inner shell
  container \
    -v "$PWD:$PWD" -v "$target_dir:$target_dir" -v "$cargo_home:$cargo_home" -v "$sysroot:$sysroot:ro" -w "$PWD" \
    -e CARGO_HOME="$cargo_home" -e CARGO_TARGET_DIR="$target_dir" -e CARGO_TERM_COLOR="${CARGO_TERM_COLOR:-auto}" \
    "$IMAGE" bash -c 'PATH="$1/bin:$PATH" cargo build --release --locked --offline -p picgrep-cli --target "$2"' \
    build "$sysroot" "$TARGET"
  check_glibc "$target_dir/$TARGET/release/picgrep"
}

smoke() {
  local archive="$1" version="${2:-}" unpacked
  archive="$(cd "$(dirname "$archive")" && pwd)/$(basename "$archive")"
  unpacked="$(mktemp -d)"
  trap 'rm -rf "${unpacked:?}"' RETURN
  tar -xzf "$archive" -C "$unpacked"
  check_glibc "$unpacked/picgrep" "$unpacked/libonnxruntime.so"
  container -v "$archive:/in/$(basename "$archive"):ro" -v "$SCRIPTS:/scripts:ro" \
    "$IMAGE" /usr/libexec/platform-python /scripts/smoke_archive.py "/in/$(basename "$archive")" --version "$version"
}

case "${1:-}" in
  build) build ;;
  smoke) smoke "${2:?archive}" "${3:-}" ;;
  *) echo "usage: $0 build | smoke <archive> [<version>]" >&2; exit 2 ;;
esac
