#!/usr/bin/env bash
# Runs publish_aur.sh against a local repository instead of the AUR.
set -euo pipefail

SCRIPT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/publish_aur.sh"
WORK="$(mktemp -d)"
trap 'rm -rf "${WORK:?}"' EXIT
export GIT_CONFIG_GLOBAL="$WORK/gitconfig" GIT_CONFIG_NOSYSTEM=1 AUR_REMOTE="$WORK/aur.git"
git config --global core.autocrlf false
git init -q --bare --initial-branch=master "$AUR_REMOTE"
mkdir "$WORK/files"

package() {
  printf 'pkgver=%s\n' "$1" > "$WORK/files/PKGBUILD"
  printf 'pkgbase = picgrep-bin\n\tpkgver = %s\n\tpkgrel = 1\n' "$1" > "$WORK/files/.SRCINFO"
}

expect() {
  local commits
  commits="$(git -C "$AUR_REMOTE" rev-list --count --all)"
  [ "$commits" = "$1" ] || { echo "FAIL: $2: expected $1 commits, found $commits"; exit 1; }
  echo "ok: $2"
}

package 1.0.0
AUR_SSH_PRIVATE_KEY="" bash "$SCRIPT" "$WORK/files"
expect 0 "nothing is published without a key"

export AUR_SSH_PRIVATE_KEY="test"
bash "$SCRIPT" "$WORK/files"
expect 1 "the first push creates the package"
bash "$SCRIPT" "$WORK/files"
expect 1 "the same version is not pushed twice"
package 1.0.1
bash "$SCRIPT" "$WORK/files"
expect 2 "a new version is pushed"
[ "$(git -C "$AUR_REMOTE" show master:PKGBUILD)" = "pkgver=1.0.1" ]
[ "$(git -C "$AUR_REMOTE" log -1 --format=%s master)" = "Update to 1.0.1-1" ]
[ "$(git -C "$AUR_REMOTE" ls-tree --name-only master | sort | tr '\n' ' ')" = ".SRCINFO PKGBUILD " ]
echo "ok: the AUR has the new files"
