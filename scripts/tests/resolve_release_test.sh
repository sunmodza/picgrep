#!/usr/bin/env bash
# Runs resolve_release.sh in throwaway clones of a small repository, once per event.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORK="$(mktemp -d)"
trap 'rm -rf "${WORK:?}"' EXIT
cd "$WORK"
export GIT_CONFIG_GLOBAL="$WORK/gitconfig" GIT_CONFIG_NOSYSTEM=1
git config --global user.name test
git config --global user.email test@example.invalid
git config --global init.defaultBranch main
git config --global core.autocrlf false
git config --global advice.detachedHead false
FAILED=0
CASES=0
RUNS=0

# A copy of the real version files, so the bump runs on the lines it meets in a release.
new_origin() {
  CASES=$((CASES + 1))
  CASE="$WORK/case-$CASES"
  ORIGIN="$CASE/origin.git"
  DEV="$CASE/dev"
  mkdir "$CASE"
  git init -q --bare "$ORIGIN"
  git clone -q "$ORIGIN" "$DEV" 2> /dev/null
  cd "$DEV"
  (cd "$REPO" && tar -cf - Cargo.toml Cargo.lock Dockerfile CITATION.cff server.json package.json gemini-extension.json \
    .claude-plugin claude-plugin/.claude-plugin website/data/catalog.js website/*.html Formula packaging/scoop .github/ISSUE_TEMPLATE) | tar -xf -
  set_version 0.3.5
  commit crates/picgrep-core/lib.rs "feat: old"
  git tag v0.3.5
  set_version 0.3.6
  commit crates/picgrep-core/lib.rs "chore(release): bump version to v0.3.6 [skip ci]"
  git tag v0.3.6
  git push -q origin main --tags
}

set_version() {
  python3 "$REPO/scripts/sync_version.py" --root "$DEV" --set "$1" > /dev/null
}

commit() {
  mkdir -p "$(dirname "$1")"
  echo "$2 $RANDOM" >> "$1"
  git add -A
  git commit -q -m "$2"
}

# run <event> <git ref> <tag> <tested sha>: checks out what release.yml checks out and runs the script.
run() {
  RUNS=$((RUNS + 1))
  git clone -q "$ORIGIN" "$CASE/runner-$RUNS"
  cd "$CASE/runner-$RUNS"
  git checkout -q "${2#refs/heads/}" 2> /dev/null || git checkout -q "$2"
  : > "$CASE/out"
  STATUS=0
  EVENT_NAME="$1" GIT_REF="$2" INPUT_TAG="$3" HEAD_SHA="$4" GITHUB_OUTPUT="$CASE/out" \
    bash "$REPO/scripts/resolve_release.sh" > "$CASE/log" 2>&1 || STATUS=$?
  cd "$DEV"
  git fetch -q origin
}

# expect <name> <status> [key=value...]
expect() {
  local name="$1" status="$2" pair ok=1
  shift 2
  [ "$STATUS" = "$status" ] || ok=0
  for pair in "$@"; do grep -qxF "$pair" "$CASE/out" || ok=0; done
  if [ "$ok" = 1 ]; then
    echo "ok   $name"
  else
    echo "FAIL $name (status $STATUS, expected $status $*)"
    sed 's/^/     /' "$CASE/log"
    FAILED=1
  fi
}

same() {
  if [ "$2" = "$3" ]; then echo "ok   $1"; else echo "FAIL $1: '$2' is not '$3'"; FAILED=1; fi
}

sha() { git -C "$DEV" rev-parse "$1"; }

new_origin
run workflow_run refs/heads/main "" "$(sha main)"
expect "CI on an already released commit releases nothing" 0 should_release=false

commit crates/picgrep-core/lib.rs "fix: code"
git push -q origin main
run workflow_run refs/heads/main "" "$(sha main)"
expect "code change gives the next patch version" 0 should_release=true tag=v0.3.7 version=0.3.7 is_latest=true prerelease=false
expect "the release builds the pushed bump commit" 0 "ref=$(sha origin/main)"
same "the bump sits on the tested commit" "$(sha origin/main~1)" "$(sha main)"
same "the bump changes every version file" "$(git show --name-only --pretty= origin/main | sort)" \
  "$(git grep -lF '0.3.6' v0.3.6 -- . ':!Formula' ':!packaging' ':!crates' | sed 's/^v0.3.6://' | sort)"

run workflow_run refs/heads/main "" "$(sha main)"
expect "a bump whose build failed is released by the next run" 0 should_release=true tag=v0.3.7 "ref=$(sha origin/main)"

new_origin
commit registry/packages/pack.yaml "fix(registry): threshold"
git push -q origin main
run workflow_run refs/heads/main "" "$(sha main)"
expect "registry-only change is released" 0 should_release=true tag=v0.3.7

new_origin
commit Cargo.lock "chore: update dependencies"
git push -q origin main
run workflow_run refs/heads/main "" "$(sha main)"
expect "Cargo.lock-only change is released" 0 should_release=true tag=v0.3.7

new_origin
commit docs/a.md "docs: text"
git push -q origin main
run workflow_run refs/heads/main "" "$(sha main)"
expect "docs-only change is not released" 0 should_release=false

new_origin
commit crates/picgrep-core/lib.rs "fix: code"
commit docs/a.md "docs: on top [skip ci]"
git push -q origin main
run workflow_run refs/heads/main "" "$(sha main~1)"
expect "docs commit on top of the tested commit does not lose the release" 0 should_release=true tag=v0.3.7
same "the docs commit is part of it" "$(sha origin/main~1)" "$(sha main)"

new_origin
commit crates/picgrep-core/lib.rs "fix: tested"
commit crates/picgrep-core/lib.rs "fix: not tested yet"
git push -q origin main
run workflow_run refs/heads/main "" "$(sha main~1)"
expect "newer untested code is not released" 0 should_release=false
same "and main is not touched" "$(sha origin/main)" "$(sha main)"

new_origin
commit crates/picgrep-core/lib.rs "fix: tested"
TESTED="$(sha main)"
git push -q origin main:refs/heads/other
git checkout -q -B main v0.3.6
commit crates/picgrep-core/lib.rs "fix: after a force push"
git push -q origin main
run workflow_run refs/heads/main "" "$TESTED"
expect "a tested commit that left main is not released" 0 should_release=false

new_origin
commit crates/picgrep-core/lib.rs "feat: big [minor]"
commit docs/a.md "docs: on top"
git push -q origin main
run workflow_run refs/heads/main "" "$(sha main~1)"
expect "[minor] survives a docs commit on top" 0 should_release=true tag=v0.4.0

new_origin
set_version 0.5.0
commit crates/picgrep-core/lib.rs "chore: prepare 0.5.0"
git push -q origin main
run workflow_run refs/heads/main "" "$(sha main)"
expect "an untagged version in Cargo.toml is released as it is" 0 should_release=true tag=v0.5.0 is_latest=true "ref=$(sha main)"

# The first push of the bump is rejected because somebody else pushed just before it.
race() {
  commit "$1" "$2"
  cat > "$ORIGIN/hooks/pre-receive" << HOOK
#!/bin/sh
[ -e "$CASE/raced" ] && exit 0
touch "$CASE/raced"
unset GIT_DIR GIT_QUARANTINE_PATH GIT_OBJECT_DIRECTORY GIT_ALTERNATE_OBJECT_DIRECTORIES
git -C "$DEV" push -q origin main
exit 1
HOOK
  chmod +x "$ORIGIN/hooks/pre-receive"
}

new_origin
commit crates/picgrep-core/lib.rs "fix: code"
git push -q origin main
TESTED="$(sha main)"
race docs/a.md "docs: pushed during the release"
run workflow_run refs/heads/main "" "$TESTED"
expect "a docs push during the bump is retried" 0 should_release=true tag=v0.3.7
same "on top of the docs commit" "$(sha origin/main~1)" "$(sha main)"

new_origin
commit crates/picgrep-core/lib.rs "fix: code"
git push -q origin main
TESTED="$(sha main)"
race crates/picgrep-core/lib.rs "fix: pushed during the release"
run workflow_run refs/heads/main "" "$TESTED"
expect "a code push during the bump stops the release" 0 should_release=false
same "without a bump" "$(sha origin/main)" "$(sha main)"

new_origin
commit crates/picgrep-core/lib.rs "fix: code"
git push -q origin main
run workflow_dispatch refs/heads/main "" ""
expect "manual run without a tag bumps the patch version" 0 should_release=true tag=v0.3.7

new_origin
run workflow_dispatch refs/heads/main "" ""
expect "manual run without changes releases nothing" 0 should_release=false

git checkout -q -b feature
commit crates/picgrep-core/lib.rs "feat: unreviewed"
git push -q origin feature
run workflow_dispatch refs/heads/feature "" ""
expect "manual run without a tag is refused on another branch" 1
same "and main is not touched" "$(sha origin/main)" "$(sha main)"
git checkout -q main

run workflow_dispatch refs/heads/main v0.3.5 ""
expect "manual run with an old tag builds that tag and is not the latest" 0 \
  should_release=true tag=v0.3.5 version=0.3.5 "ref=$(sha 'v0.3.5^{commit}')" is_latest=false
run workflow_dispatch refs/heads/main 0.3.6 ""
expect "manual run with the newest tag, without the v" 0 should_release=true tag=v0.3.6 is_latest=true "ref=$(sha 'v0.3.6^{commit}')"
run workflow_dispatch refs/heads/main v0.9.0 ""
expect "manual run with a tag that is not in Cargo.toml fails" 1
run workflow_dispatch refs/heads/main 'v1.0.0"; echo pwned' ""
expect "a tag with shell text fails" 1
set_version 0.6.0
commit crates/picgrep-core/lib.rs "chore: prepare 0.6.0"
git push -q origin main
run workflow_dispatch refs/heads/main v0.6.0 ""
expect "manual run with a new tag that matches Cargo.toml" 0 should_release=true tag=v0.6.0 is_latest=true "ref=$(sha main)"

new_origin
set_version 0.4.0-rc.1
commit crates/picgrep-core/lib.rs "chore: 0.4.0-rc.1"
git push -q origin main
run workflow_dispatch refs/heads/main v0.4.0-rc.1 ""
expect "a pre-release never becomes the latest" 0 should_release=true tag=v0.4.0-rc.1 is_latest=false prerelease=true "ref=$(sha main)"
git tag v0.4.0-rc.1
git push -q origin v0.4.0-rc.1
run push refs/tags/v0.4.0-rc.1 "" ""
expect "a pushed tag releases its commit" 0 should_release=true tag=v0.4.0-rc.1 "ref=$(sha main)"
git tag v9.9.9
git push -q origin v9.9.9
run push refs/tags/v9.9.9 "" ""
expect "a pushed tag that differs from Cargo.toml fails" 1

# A published pre-release stays one until Cargo.toml names the next version.
new_origin
set_version 0.4.0-rc.1
commit crates/picgrep-core/lib.rs "chore: 0.4.0-rc.1"
git push -q origin main
run workflow_run refs/heads/main "" "$(sha main)"
expect "an untagged pre-release in Cargo.toml is released as a pre-release" 0 \
  should_release=true tag=v0.4.0-rc.1 is_latest=false prerelease=true "ref=$(sha main)"
git tag v0.4.0-rc.1
git push -q origin v0.4.0-rc.1
run workflow_run refs/heads/main "" "$(sha main)"
expect "CI on a commit that is already tagged as a pre-release releases nothing" 0 should_release=false is_latest=false
commit docs/a.md "docs: after the pre-release"
git push -q origin main
run workflow_run refs/heads/main "" "$(sha main)"
expect "a docs commit after a pre-release releases nothing" 0 should_release=false is_latest=false
commit crates/picgrep-core/lib.rs "fix: after the pre-release"
git push -q origin main
run workflow_run refs/heads/main "" "$(sha main)"
expect "a code commit after a pre-release does not become a stable release" 0 should_release=false is_latest=false
run workflow_dispatch refs/heads/main "" ""
expect "a manual run without a tag after a pre-release asks for the next version" 1
same "and main is not touched" "$(sha origin/main)" "$(sha main)"
set_version 0.4.0-rc.2
commit Cargo.toml "chore: 0.4.0-rc.2"
git push -q origin main
run workflow_run refs/heads/main "" "$(sha main)"
expect "the next pre-release is released when Cargo.toml names it" 0 \
  should_release=true tag=v0.4.0-rc.2 is_latest=false prerelease=true "ref=$(sha main)"
git tag v0.4.0-rc.2
git push -q origin v0.4.0-rc.2
set_version 0.4.0
commit Cargo.toml "chore: 0.4.0"
git push -q origin main
run workflow_run refs/heads/main "" "$(sha main)"
expect "the final version is released when Cargo.toml names it" 0 \
  should_release=true tag=v0.4.0 is_latest=true prerelease=false "ref=$(sha main)"
git tag v0.4.0
git push -q origin v0.4.0
commit crates/picgrep-core/lib.rs "fix: after the final version"
git push -q origin main
run workflow_run refs/heads/main "" "$(sha main)"
expect "automatic patch releases go on after the final version" 0 should_release=true tag=v0.4.1 is_latest=true

new_origin
commit crates/picgrep-core/lib.rs "fix: code"
sed 's/brand-ver">v/brand-ver">version /' website/index.html > "$CASE/index"
cp "$CASE/index" website/index.html
commit docs/a.md "docs: lose the badge"
git push -q origin main
run workflow_run refs/heads/main "" "$(sha main)"
expect "a version line that cannot be found stops the release" 1
same "before anything is pushed" "$(sha origin/main)" "$(sha main)"

exit "$FAILED"
