#!/usr/bin/env bash
# Runs website/install.sh against a local server with stub archives. Nothing outside a temporary folder changes.
# PICGREP_TEST_ARCHIVE=<archive> also installs a real archive of this platform.
# shellcheck disable=SC2016,SC2329  # the stub expands later, the predicates run through check()
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORK="$(mktemp -d)"
FAILED=0
CASES=0

case "$(uname -s)-$(uname -m)" in
  Linux-x86_64) ARCHIVE="picgrep-x86_64-unknown-linux-gnu.tar.gz"; LIBRARY="libonnxruntime.so" ;;
  Darwin-arm64) ARCHIVE="picgrep-aarch64-apple-darwin.tar.gz"; LIBRARY="libonnxruntime.dylib" ;;
  Darwin-x86_64) ARCHIVE="picgrep-x86_64-apple-darwin.tar.gz"; LIBRARY="libonnxruntime.dylib" ;;
  *) echo "unsupported test platform"; exit 2 ;;
esac

hash_file() {
  if command -v sha256sum > /dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | awk '{print $1}'
}

SITE="$WORK/site"
RELEASE="$SITE/sunmodza/picgrep/releases/download/v9.9.9"
mkdir -p "$RELEASE" "$SITE/repos/sunmodza/picgrep/releases"
echo '{ "tag_name": "v9.9.9", "draft": false }' > "$SITE/repos/sunmodza/picgrep/releases/latest"
node "$REPO/scripts/tests/serve.mjs" "$SITE" > "$WORK/url" &
SERVER=$!
trap 'kill "$SERVER"; rm -rf "${WORK:?}"' EXIT
for _ in $(seq 100); do [ -s "$WORK/url" ] && break; sleep 0.1; done
URL="$(cat "$WORK/url")"
sed "s#https://api\.github\.com#$URL#g; s#https://github\.com/\${REPO}#$URL/\${REPO}#g" "$REPO/website/install.sh" > "$WORK/install.sh"
[ "$(grep -c "$URL" "$WORK/install.sh")" = 5 ] || { echo "FAIL the test does not redirect every download"; exit 1; }

# A picgrep that records its arguments. $1: version, $2: exit code of --version
stub() {
  printf '#!/bin/sh\nif [ "$1" = --version ]; then echo "picgrep %s"; exit %s; fi\necho "$*" >> "$STUB_LOG"\n' "$1" "$2"
}

# release <version> <exit code>: publishes a stub archive with a correct checksum
release() {
  CASES=$((CASES + 1))
  CASE="$WORK/case-$CASES"
  mkdir -p "$CASE/pack" "$CASE/home"
  stub "$1" "$2" > "$CASE/pack/picgrep"
  echo library > "$CASE/pack/$LIBRARY"
  tar -C "$CASE/pack" -czf "$RELEASE/$ARCHIVE" .
  echo "$(hash_file "$RELEASE/$ARCHIVE")  $ARCHIVE" > "$RELEASE/SHA256SUMS.txt"
  BIN="$CASE/bin/picgrep"
}

install_old() {
  mkdir -p "$CASE/bin"
  stub 1.0.0 0 > "$BIN"
  chmod +x "$BIN"
}

run() {
  STATUS=0
  touch "$CASE/args"
  env "$@" HOME="$CASE/home" PICGREP_HOME="$CASE/home/.picgrep" PICGREP_INSTALL_DIR="$CASE/bin" STUB_LOG="$CASE/args" \
    sh "$WORK/install.sh" > "$CASE/log" 2>&1 || STATUS=$?
}

check() {
  local name="$1"
  shift
  if "$@"; then
    echo "ok   $name"
  else
    echo "FAIL $name (status $STATUS)"
    sed 's/^/     /' "$CASE/log"
    FAILED=1
  fi
}

ok() { [ "$STATUS" = 0 ]; }
refused() { [ "$STATUS" != 0 ] && ! grep -q 'Ready!' "$CASE/log"; }
says() { grep -qF "$1" "$CASE/log"; }
version_is() { [ "$("$BIN" --version)" = "picgrep $1" ]; }
only_old_binary() { [ "$(ls "$CASE/bin")" = picgrep ] && version_is 1.0.0; }
nothing_installed() { [ ! -e "$CASE/bin" ] || [ -z "$(ls "$CASE/bin")" ]; }
starter_installed() { grep -qxF 'install @bundle/starter' "$CASE/args"; }
not() { ! "$@"; }

release 9.9.9 0
run A=1
check "fresh install" ok
check "installs the released version" version_is 9.9.9
check "says that the checksum was verified" says "Verified SHA-256 checksum."
check "installs the runtime library" test -f "$CASE/home/.picgrep/runtime/$LIBRARY"
check "installs the starter packs" starter_installed
check "suggests the invoice query without person" not says "person text:"
run A=1
check "second run changes nothing" says "already installed and up to date"

release 9.9.9 0
install_old
mkdir -p "$CASE/home/.picgrep/packages/yolo/coco" "$CASE/home/.picgrep/packages/ocr/rapid"
touch "$CASE/home/.picgrep/packages/yolo/coco/manifest.yaml" "$CASE/home/.picgrep/packages/ocr/rapid/manifest.yaml"
run A=1
check "update" ok
check "replaces the old version" version_is 9.9.9
check "sees the installed starter packs" says "Starter packs already installed"
check "does not install them again" not starter_installed

release 9.9.9 0
run PICGREP_NO_STARTER=1 PICGREP_VERSION=9.9.9
check "pinned version without starter packs" ok
check "leaves the starter packs out" not starter_installed

release 9.9.9 0
install_old
rm "$RELEASE/SHA256SUMS.txt"
run A=1
check "missing SHA256SUMS.txt is refused" refused
check "and the old binary stays" only_old_binary

release 9.9.9 0
echo "$(hash_file "$RELEASE/$ARCHIVE")  other.tar.gz" > "$RELEASE/SHA256SUMS.txt"
run A=1
check "an archive without a checksum is refused" refused
check "and nothing is installed" nothing_installed

release 9.9.9 0
echo "0000000000000000000000000000000000000000000000000000000000000000  $ARCHIVE" > "$RELEASE/SHA256SUMS.txt"
run A=1
check "a wrong checksum is refused" refused
check "and nothing is installed" nothing_installed

release 9.9.9 0
mkdir "$CASE/tools"
for tool in sh curl uname sed head awk mktemp grep rm mkdir tar gzip find cp chmod mv basename cat; do
  ln -s "$(command -v "$tool")" "$CASE/tools/$tool"
done
run PATH="$CASE/tools"
check "a system without a SHA-256 tool is refused" refused
check "with the reason" says "is needed to verify the download"

release "9.9.9: version GLIBC_2.99 not found" 1
install_old
run A=1
check "a binary that does not start is refused" refused
check "with its own message" says "GLIBC_2.99 not found"
check "and the old binary stays" only_old_binary

if [ -n "${PICGREP_TEST_ARCHIVE:-}" ]; then
  release 9.9.9 0
  cp "$PICGREP_TEST_ARCHIVE" "$RELEASE/$ARCHIVE"
  echo "$(hash_file "$RELEASE/$ARCHIVE")  $ARCHIVE" > "$RELEASE/SHA256SUMS.txt"
  run PICGREP_NO_STARTER=1
  check "real archive" ok
  PICGREP_HOME="$CASE/home/.picgrep" ORT_DYLIB_PATH="" "$BIN" doctor > "$CASE/log"
  check "finds the installed runtime" says "$CASE/home/.picgrep/runtime/$LIBRARY"
  check "and loads it" says "ONNX Runtime init: OK"
fi

exit "$FAILED"
