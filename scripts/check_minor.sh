#!/usr/bin/env bash
# Fails when a pull request would raise the version by 0.1 without a change of the maturity levels.
#
# resolve_release.sh raises the version by 0.1 when a commit title on main contains [minor]. That title can come
# from the pull request (squash) or from its commits (rebase), so both are checked.
#
# Input (environment):
#   PR_TITLE  title of the pull request
#   BASE_SHA  commit on main that the pull request starts from or is compared with
#   HEAD_SHA  last commit of the pull request
set -euo pipefail

PR_TITLE="${PR_TITLE?}"
BASE_SHA="${BASE_SHA:?}"
HEAD_SHA="${HEAD_SHA:?}"
ROADMAP="docs/ROADMAP.md"

titles="$(git log --pretty=%s "${BASE_SHA}..${HEAD_SHA}")"
if [[ "$PR_TITLE"$'\n'"$titles" != *"[minor]"* ]]; then
  echo "No [minor] mark: this pull request does not raise the version by 0.1."
  exit 0
fi

# The line that says which level each area has reached.
today() {
  git show "$1:$ROADMAP" | grep -F '**Today (' || true
}

before="$(today "$(git merge-base "$BASE_SHA" "$HEAD_SHA")")"
after="$(today "$HEAD_SHA")"
if [ -n "$after" ] && [ "$before" != "$after" ]; then
  echo "The levels in $ROADMAP changed, so [minor] is allowed."
  exit 0
fi

echo "::error::[minor] raises the version by 0.1, which needs an area that reached the next level."
echo "Not a maintainer? Just remove [minor] from the title and the commits. Features do not need it."
echo "Maintainer? Update the line that starts with '**Today (' in $ROADMAP and link the evidence."
exit 1
