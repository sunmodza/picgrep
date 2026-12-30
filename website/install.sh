#!/usr/bin/env sh
# picgrep one-line installer for macOS & Linux (includes @bundle/starter packs)
# Usage: curl -fsSL https://sunmodza.github.io/picgrep/install.sh | sh
# Set PICGREP_NO_STARTER=1 to skip downloading starter ONNX models.
set -eu

REPO="sunmodza/picgrep"
INSTALL_DIR="${PICGREP_INSTALL_DIR:-$HOME/.local/bin}"
RUNTIME_DIR="${PICGREP_HOME:-$HOME/.picgrep}/runtime"

# ONNX Runtime runs the detector, OCR and other model packs. picgrep needs 1.17 or newer.
# 1.23.2 is pinned because later releases have no Intel Mac build.
ORT_VERSION="1.23.2"

OS="$(uname -s)"
ARCH="$(uname -m)"

case "$OS" in
  Linux)
    case "$ARCH" in
      x86_64|amd64)
        TARGET="x86_64-unknown-linux-gnu"
        ORT_NAME="onnxruntime-linux-x64-${ORT_VERSION}"
        ORT_SHA256="1fa4dcaef22f6f7d5cd81b28c2800414350c10116f5fdd46a2160082551c5f9b"
        ORT_FILE="libonnxruntime.so.${ORT_VERSION}"
        ORT_LIB="libonnxruntime.so"
        ;;
      *) echo "picgrep: unsupported Linux arch '$ARCH'. Install via Cargo: cargo install --git https://github.com/$REPO picgrep-cli" >&2; exit 1 ;;
    esac
    ;;
  Darwin)
    case "$ARCH" in
      arm64|aarch64)
        TARGET="aarch64-apple-darwin"
        ORT_NAME="onnxruntime-osx-arm64-${ORT_VERSION}"
        ORT_SHA256="b4d513ab2b26f088c66891dbbc1408166708773d7cc4163de7bdca0e9bbb7856"
        ;;
      x86_64)
        TARGET="x86_64-apple-darwin"
        ORT_NAME="onnxruntime-osx-x86_64-${ORT_VERSION}"
        ORT_SHA256="d10359e16347b57d9959f7e80a225a5b4a66ed7d7e007274a15cae86836485a6"
        ;;
      *) echo "picgrep: unsupported macOS arch '$ARCH'." >&2; exit 1 ;;
    esac
    ORT_FILE="libonnxruntime.${ORT_VERSION}.dylib"
    ORT_LIB="libonnxruntime.dylib"
    ;;
  *)
    echo "picgrep: unsupported OS '$OS'. On Windows use: irm https://sunmodza.github.io/picgrep/install.ps1 | iex" >&2
    exit 1
    ;;
esac

ARCHIVE="picgrep-${TARGET}.tar.gz"
URL="https://github.com/${REPO}/releases/latest/download/${ARCHIVE}"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "Installing picgrep (${TARGET})..."
if ! curl -fsSL "$URL" -o "$TMP_DIR/$ARCHIVE"; then
  echo "picgrep: could not download prebuilt binary from $URL" >&2
  echo "Fallback (Rust Cargo): cargo install --git https://github.com/$REPO picgrep-cli" >&2
  exit 1
fi

tar -xzf "$TMP_DIR/$ARCHIVE" -C "$TMP_DIR"
mkdir -p "$INSTALL_DIR"
install -m 755 "$TMP_DIR/picgrep" "$INSTALL_DIR/picgrep"
echo "Installed picgrep to $INSTALL_DIR/picgrep"

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | cut -d ' ' -f 1
  else
    shasum -a 256 "$1" | cut -d ' ' -f 1
  fi
}

install_runtime() {
  ORT_URL="https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/${ORT_NAME}.tgz"
  echo "Installing ONNX Runtime ${ORT_VERSION}..."
  curl -fsSL "$ORT_URL" -o "$TMP_DIR/ort.tgz" || return 1
  if [ "$(sha256_of "$TMP_DIR/ort.tgz")" != "$ORT_SHA256" ]; then
    echo "picgrep: checksum mismatch for $ORT_URL" >&2
    return 1
  fi
  mkdir -p "$TMP_DIR/ort" "$RUNTIME_DIR" || return 1
  tar -xzf "$TMP_DIR/ort.tgz" -C "$TMP_DIR/ort" || return 1
  install -m 755 "$TMP_DIR/ort/$ORT_NAME/lib/$ORT_FILE" "$RUNTIME_DIR/$ORT_LIB" || return 1
  echo "Installed ONNX Runtime to $RUNTIME_DIR/$ORT_LIB"
}

if [ -n "${ORT_DYLIB_PATH:-}" ]; then
  echo "Using ONNX Runtime from ORT_DYLIB_PATH ($ORT_DYLIB_PATH)"
elif [ -f "$RUNTIME_DIR/$ORT_LIB" ]; then
  echo "Keeping the ONNX Runtime already in $RUNTIME_DIR"
elif ! install_runtime; then
  echo "picgrep: ONNX Runtime was not installed. Object and text queries need it." >&2
  echo "See https://github.com/$REPO#onnx-runtime" >&2
fi

if [ "${PICGREP_NO_STARTER:-0}" != "1" ]; then
  echo ""
  echo "Installing verified @bundle/starter packs (core/quality, core/color, YOLOX-S, RapidOCR)..."
  if ! "$INSTALL_DIR/picgrep" install @bundle/starter; then
    echo "Warning: starter pack download failed (offline or blocked). Binary is ready; models will auto-install on first query." >&2
  fi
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
echo "Ready! Try:"
echo "  picgrep -r \"cat{2} on sofa -dog\" ./photos"
echo "  picgrep -r \"-blur person text:/INV-\\d+/\" ./docs"
