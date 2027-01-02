#!/usr/bin/env bash
# Downloads a pinned Linux x86_64 tool, checks its SHA-256 and unpacks it.
# Usage: scripts/fetch_tool.sh actionlint|shellcheck|mcp-publisher <folder>
set -euo pipefail

GITHUB="https://github.com"
case "${1:-}" in
  actionlint)
    URL="$GITHUB/rhysd/actionlint/releases/download/v1.7.12/actionlint_1.7.12_linux_amd64.tar.gz"
    SHA256="8aca8db96f1b94770f1b0d72b6dddcb1ebb8123cb3712530b08cc387b349a3d8"
    ;;
  shellcheck)
    URL="$GITHUB/koalaman/shellcheck/releases/download/v0.11.0/shellcheck-v0.11.0.linux.x86_64.tar.gz"
    SHA256="b7af85e41cc99489dcc21d66c6d5f3685138f06d34651e6d34b42ec6d54fe6f6"
    ;;
  mcp-publisher)
    URL="$GITHUB/modelcontextprotocol/registry/releases/download/v1.8.67/mcp-publisher_linux_amd64.tar.gz"
    SHA256="0ea14738603d1994eab5652888c788f6306a1907ea41b350ae49eaf0d07dfc16"
    ;;
  *) echo "usage: $0 actionlint|shellcheck|mcp-publisher <folder>" >&2; exit 2 ;;
esac

DEST="${2:?folder}"
TMP="$(mktemp -d)"
trap 'rm -rf "${TMP:?}"' EXIT
curl -fsSL --retry 5 "$URL" -o "$TMP/tool.tar.gz"
echo "$SHA256  $TMP/tool.tar.gz" | sha256sum -c -
tar -xzf "$TMP/tool.tar.gz" -C "$TMP"
mkdir -p "$DEST"
install -m 0755 "$(find "$TMP" -name "$1" -type f | head -n 1)" "$DEST/$1"
