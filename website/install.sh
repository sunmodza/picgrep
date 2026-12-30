#!/usr/bin/env sh
# picgrep one-line installer for macOS & Linux (includes @bundle/starter packs)
# Usage: curl -fsSL https://sunmodza.github.io/picgrep/install.sh | sh
# Set PICGREP_NO_STARTER=1 to skip downloading starter ONNX models.
set -eu

REPO="sunmodza/picgrep"
INSTALL_DIR="${PICGREP_INSTALL_DIR:-$HOME/.local/bin}"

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
