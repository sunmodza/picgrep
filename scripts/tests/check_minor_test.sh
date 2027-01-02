#!/usr/bin/env bash
# Runs check_minor.sh on pull requests in a throwaway repository.
set -euo pipefail

SCRIPT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/check_minor.sh"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
cd "$WORK"
FAILED=0

commit() {
  git add -A
  git -c user.name=test -c user.email=test@example.com -c commit.gpgsign=false commit -q --allow-empty -m "$1"
}

# expect <name> <exit status> <pull request title>
expect() {
  local status=0
  PR_TITLE="$3" BASE_SHA="$(git rev-parse main)" HEAD_SHA="$(git rev-parse HEAD)" \
    bash "$SCRIPT" > log 2>&1 || status=$?
  if [ "$status" = "$2" ]; then
    echo "ok: $1"
  else
    echo "FAILED: $1 (exit $status, expected $2)"
    cat log
    FAILED=1
  fi
  rm -f log
}

branch() {
  git checkout -q -B pr main
}

git init -q
git checkout -q -b main
mkdir docs
# shellcheck disable=SC2016 # the backticks are Markdown
printf '# Roadmap\n\n**Today (`v0.3.7`):** every area is at level 1.\n\nIdeas\n' > docs/ROADMAP.md
commit "docs: roadmap"

branch
commit "feat: ten new features"
expect "a feature without the mark passes" 0 "Ten new features"
expect "the mark in the title needs a new level" 1 "Ten new features [minor]"
# shellcheck disable=SC2016 # must stay text
expect "a title is never run as a command" 0 '$(exit 7) `exit 7` "; exit 7'

branch
commit "feat: hidden [minor]"
commit "docs: on top"
expect "the mark in a commit needs a new level" 1 "Harmless title"

branch
echo "More ideas" >> docs/ROADMAP.md
commit "docs: ideas [minor]"
expect "another change of the roadmap is not enough" 1 "Ideas"

branch
sed -i.bak 's/every area is at level 1/Reliability is at level 2/' docs/ROADMAP.md
rm docs/ROADMAP.md.bak
commit "docs: reliability is measured [minor]"
expect "a new level allows the mark" 0 "Reliability is measured [minor]"

branch
git rm -q docs/ROADMAP.md
commit "docs: no roadmap [minor]"
expect "removing the roadmap does not allow the mark" 1 "No roadmap"

branch
commit "feat: old branch [minor]"
git checkout -q main
sed -i.bak 's/every area is at level 1/Safety is at level 2/' docs/ROADMAP.md
rm docs/ROADMAP.md.bak
commit "docs: safety is measured"
git checkout -q pr
expect "a new level on main does not count for an older branch" 1 "Old branch"

exit "$FAILED"
