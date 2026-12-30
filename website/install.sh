#!/usr/bin/env sh
# picgrep one-line installer & updater for macOS & Linux
# Usage: curl -fsSL https://sunmodza.github.io/picgrep/install.sh | sh
# Optional env vars:
#   PICGREP_VERSION=v0.2.1  (pin a specific release tag)
#   PICGREP_FORCE=1         (reinstall even if already up to date)
#   PICGREP_NO_STARTER=1    (skip downloading @bundle/starter models)
set -eu

REPO="sunmodza/picgrep"
INSTALL_DIR="${PICGREP_INSTALL_DIR:-$HOME/.local/bin}"
PICGREP_HOME_DIR="${PICGREP_HOME:-$HOME/.picgrep}"
BIN_PATH="$INSTALL_DIR/picgrep"

OS="$(uname -s)"
ARCH="$(uname -m)"

case "$OS" in
  Linux)
    case "$ARCH" in
      x86_64|amd64) TARGET="x86_64-unknown-linux-gnu" ;;
      *) echo "picgrep: unsupported Linux arch '$ARCH'. Install via Cargo: cargo install --git https://github.com/$REPO picgrep-cli" >&2; exit 1 ;;
    esac
    ;;
  Darwin)
    case "$ARCH" in
      arm64|aarch64) TARGET="aarch64-apple-darwin" ;;
      x86_64)        TARGET="x86_64-apple-darwin" ;;
      *) echo "picgrep: unsupported macOS arch '$ARCH'." >&2; exit 1 ;;
    esac
    ;;
  *)
    echo "picgrep: unsupported OS '$OS'. On Windows use: irm https://sunmodza.github.io/picgrep/install.ps1 | iex" >&2
    exit 1
    ;;
esac

TAG="${PICGREP_VERSION:-}"
if [ -n "$TAG" ] && [ "${TAG#v}" = "$TAG" ]; then
  TAG="v$TAG"
fi
if [ -z "$TAG" ]; then
  TAG="$(curl -fsSL -H "User-Agent: picgrep-installer" "https://api.github.com/repos/${REPO}/releases/latest" 2>/dev/null \
    | sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -n 1 || true)"
  [ -z "$TAG" ] && TAG="latest"
fi

CURRENT_VER=""
if [ -x "$BIN_PATH" ]; then
  CURRENT_VER="$("$BIN_PATH" --version 2>/dev/null | head -n 1 | awk '{print $2}' || true)"
fi
TARGET_VER="${TAG#v}"

if [ -n "$CURRENT_VER" ] && [ "$TAG" != "latest" ] && [ "$CURRENT_VER" = "$TARGET_VER" ] && [ "${PICGREP_FORCE:-0}" != "1" ]; then
  echo "picgrep ${CURRENT_VER} is already installed and up to date (${BIN_PATH})."
  echo "Tip: run 'picgrep update --force' or set PICGREP_FORCE=1 to reinstall."
  exit 0
fi

if [ -n "$CURRENT_VER" ]; then
  echo "Updating picgrep (${CURRENT_VER} -> ${TAG}, ${TARGET})..."
else
  echo "Installing picgrep (${TARGET})..."
fi

ARCHIVE="picgrep-${TARGET}.tar.gz"
if [ "$TAG" = "latest" ]; then
  URL="https://github.com/${REPO}/releases/latest/download/${ARCHIVE}"
  SUMS_URL="https://github.com/${REPO}/releases/latest/download/SHA256SUMS.txt"
else
  URL="https://github.com/${REPO}/releases/download/${TAG}/${ARCHIVE}"
  SUMS_URL="https://github.com/${REPO}/releases/download/${TAG}/SHA256SUMS.txt"
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

if ! curl -fsSL "$URL" -o "$TMP_DIR/$ARCHIVE"; then
  echo "picgrep: could not download prebuilt binary from $URL" >&2
  echo "Fallback (Rust Cargo): cargo install --git https://github.com/$REPO picgrep-cli" >&2
  exit 1
fi

# Verify SHA-256 checksum when SHA256SUMS.txt is available
if curl -fsSL "$SUMS_URL" -o "$TMP_DIR/SHA256SUMS.txt" 2>/dev/null; then
  EXPECTED="$(grep " ${ARCHIVE}\$" "$TMP_DIR/SHA256SUMS.txt" | awk '{print $1}' | head -n 1 || true)"
  if [ -n "$EXPECTED" ]; then
    if command -v sha256sum >/dev/null 2>&1; then
      ACTUAL="$(sha256sum "$TMP_DIR/$ARCHIVE" | awk '{print $1}')"
    elif command -v shasum >/dev/null 2>&1; then
      ACTUAL="$(shasum -a 256 "$TMP_DIR/$ARCHIVE" | awk '{print $1}')"
    else
      ACTUAL=""
    fi
    if [ -n "$ACTUAL" ] && [ "$ACTUAL" != "$EXPECTED" ]; then
      echo "picgrep: SHA-256 mismatch for $ARCHIVE (expected $EXPECTED, got $ACTUAL)" >&2
      exit 1
    fi
  fi
fi

tar -xzf "$TMP_DIR/$ARCHIVE" -C "$TMP_DIR"
mkdir -p "$INSTALL_DIR"
BIN_SRC="$(find "$TMP_DIR" -name "picgrep" -type f | head -n 1)"
# Atomic swap avoids ETXTBSY if picgrep is currently running
cp "$BIN_SRC" "$BIN_PATH.tmp.$$"
chmod 755 "$BIN_PATH.tmp.$$"
mv -f "$BIN_PATH.tmp.$$" "$BIN_PATH"
echo "Installed picgrep to $BIN_PATH"

# Install bundled ONNX Runtime shared library into ~/.picgrep/runtime/
mkdir -p "$PICGREP_HOME_DIR/runtime"
for lib in $(find "$TMP_DIR" -maxdepth 2 \( -name "libonnxruntime*.so*" -o -name "libonnxruntime*.dylib" \) -type f); do
  base="$(basename "$lib")"
  cp "$lib" "$PICGREP_HOME_DIR/runtime/$base.tmp.$$"
  mv -f "$PICGREP_HOME_DIR/runtime/$base.tmp.$$" "$PICGREP_HOME_DIR/runtime/$base"
  echo "Installed bundled ONNX Runtime: $PICGREP_HOME_DIR/runtime/$base"
done

STARTER_PRESENT=0
if [ -f "$PICGREP_HOME_DIR/packs/yolo/coco/manifest.yaml" ] && [ -f "$PICGREP_HOME_DIR/packs/ocr/rapid/manifest.yaml" ]; then
  STARTER_PRESENT=1
fi

if [ "${PICGREP_NO_STARTER:-0}" != "1" ] && { [ "$STARTER_PRESENT" = "0" ] || [ "${PICGREP_FORCE:-0}" = "1" ]; }; then
  echo ""
  echo "Installing verified @bundle/starter packs (core/quality, core/color, YOLOX-S, RapidOCR)..."
  if ! "$BIN_PATH" install @bundle/starter; then
    echo "Warning: starter pack download failed (offline or blocked). Binary is ready; models will auto-install on first query." >&2
  fi
elif [ "$STARTER_PRESENT" = "1" ]; then
  echo "Starter packs already installed (skipped re-download)."
fi

case ":${PATH}:" in
  *":${INSTALL_DIR}:"*) ;;
  *)
    echo ""
    echo "Add picgrep to your PATH:"
    echo "  export PATH=\"$INSTALL_DIR:\$PATH\""
    ;;
esac

echo ""
echo "Ready! Update anytime with: picgrep update"
echo "  picgrep -r \"cat{2} on sofa -dog\" ./photos"
echo "  picgrep -r \"-blur person text:/INV-\\d+/\" ./docs"
echo "  picgrep -r --similar ./ref.jpg --top 10 ./photos"
