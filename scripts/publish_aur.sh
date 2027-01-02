#!/usr/bin/env bash
# Pushes the PKGBUILD and its .SRCINFO to the AUR, when they differ from what is there.
#
# Usage: publish_aur.sh <folder with PKGBUILD and .SRCINFO>
# Input (environment):
#   AUR_SSH_PRIVATE_KEY  key of the AUR account; without it nothing is published
#   AUR_REMOTE           another repository, for the test
set -euo pipefail

FILES="$(cd "${1:?folder with PKGBUILD and .SRCINFO}" && pwd)"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REMOTE="${AUR_REMOTE:-ssh://aur@aur.archlinux.org/picgrep-bin.git}"

if [ -z "${AUR_SSH_PRIVATE_KEY:-}" ]; then
  echo "::notice::AUR_SSH_PRIVATE_KEY is not set, so nothing was published on the AUR."
  exit 0
fi

WORK="$(mktemp -d)"
trap 'rm -rf "${WORK:?}"' EXIT
(umask 077 && printf '%s\n' "$AUR_SSH_PRIVATE_KEY" | tr -d '\r' > "$WORK/key")
# known_hosts holds the Ed25519 key that https://aur.archlinux.org/ publishes.
export GIT_SSH_COMMAND="ssh -i '$WORK/key' -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes -o UserKnownHostsFile='$REPO/packaging/aur/known_hosts'"

# A package that does not exist yet is an empty repository. The first push creates it.
git clone -q "$REMOTE" "$WORK/aur"
cp "$FILES/PKGBUILD" "$FILES/.SRCINFO" "$WORK/aur/"
cd "$WORK/aur"
git add PKGBUILD .SRCINFO
if git diff --cached --quiet; then
  echo "The AUR is already up to date."
  exit 0
fi
version="$(sed -n 's/^\tpkgver = //p' .SRCINFO)-$(sed -n 's/^\tpkgrel = //p' .SRCINFO)"
git config user.name "github-actions[bot]"
git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
git commit -q -m "Update to ${version}"
# The AUR accepts only this branch.
git push -q origin HEAD:master
echo "Published picgrep-bin ${version} on the AUR."
