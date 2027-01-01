#!/usr/bin/env bash
# Decides what release.yml builds and publishes. When main changed since the last tag, it also
# bumps the version and pushes that commit.
#
# Input (environment):
#   EVENT_NAME     workflow_run | workflow_dispatch | push
#   GIT_REF        full ref of the run (refs/heads/main, refs/tags/v1.2.3)
#   INPUT_TAG      tag typed in a manual run, may be empty
#   HEAD_SHA       workflow_run only: the commit that CI tested
#   GITHUB_OUTPUT  file that receives tag, version, ref, should_release, is_latest, prerelease
set -euo pipefail

EVENT_NAME="${EVENT_NAME:?}"
GIT_REF="${GIT_REF:?}"
INPUT_TAG="${INPUT_TAG:-}"
HEAD_SHA="${HEAD_SHA:-}"
SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# What ends up in the binary. registry/ is compiled in, Cargo.lock selects the dependencies.
RELEASE_PATHS=(crates registry Cargo.toml Cargo.lock)

fail() {
  echo "::error::$*"
  exit 1
}

version_at() {
  local manifest
  manifest="$(git show "$1:Cargo.toml")"
  sed -n 's/^version = "\([^"]*\)".*/\1/p' <<< "$manifest" | head -n 1
}

# Highest published version. Pre-releases do not count.
highest_tag() {
  { git tag --list 'v[0-9]*'; printf '%s\n' "$@"; } | grep -E '^v[0-9]+\.[0-9]+\.[0-9]+$' | sort -V | tail -n 1 || true
}

unchanged_since() {
  git diff --quiet "$1" HEAD -- "${RELEASE_PATHS[@]}"
}

# Commits after $1 that change the binary. Version bumps by this script do not count: nothing runs CI
# for them, and when their build failed the next run has to pick the version up again.
newer_code() {
  git log --pretty='%h %s' "$1..HEAD" -- "${RELEASE_PATHS[@]}" | grep -v '^[0-9a-f]* chore(release): bump version to v' || true
}

emit() {
  local tag="$1" ref="$2" should="$3" latest="false" prerelease="false"
  [[ "$tag" == *-* ]] && prerelease="true"
  [ "$(highest_tag "$tag")" = "$tag" ] && latest="true"
  {
    echo "tag=${tag}"
    echo "version=${tag#v}"
    echo "ref=${ref}"
    echo "should_release=${should}"
    echo "is_latest=${latest}"
    echo "prerelease=${prerelease}"
  } | tee -a "${GITHUB_OUTPUT:-/dev/null}"
  exit 0
}

skip() {
  echo "$*"
  emit "v$(version_at HEAD)" "$(git rev-parse HEAD)" false
}

# A tag that somebody typed or pushed: release exactly that commit, or HEAD when the tag is new.
release_tag() {
  local tag="$1" ref version
  [[ "$tag" == v* ]] || tag="v${tag}"
  [[ "$tag" =~ ^v[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?$ ]] || fail "'${tag}' is not a release tag such as v1.2.3."
  ref="$(git rev-parse -q --verify "refs/tags/${tag}^{commit}" || git rev-parse HEAD)"
  version="$(version_at "$ref")"
  # A binary that reports another version than its tag makes `picgrep update` offer the same update for ever.
  [ "$version" = "${tag#v}" ] || fail "${tag} does not match version ${version} in Cargo.toml at ${ref}. Change Cargo.toml first (scripts/sync_version.py --set)."
  emit "$tag" "$ref" true
}

next_version() {
  local major minor patch subjects
  IFS='.' read -r major minor patch <<< "${1%%-*}"
  # All commits since the last tag: a docs commit on top must not hide the [minor] mark.
  subjects="$(git log --first-parent --pretty=%s "${2:+$2..}HEAD")"
  if [[ "$subjects" == *"[minor]"* ]]; then
    echo "${major}.$((minor + 1)).0"
  else
    echo "${major}.${minor}.$((patch + 1))"
  fi
}

release_main() {
  local attempt current latest next hint
  for attempt in 1 2 3; do
    if [ "$EVENT_NAME" = "workflow_run" ]; then
      # Commits on top of the tested one are fine as long as they do not change the binary
      # (docs, packaging). Otherwise stop: the newer commit gets its own CI run and release.
      git merge-base --is-ancestor "${HEAD_SHA:?}" HEAD || skip "${HEAD_SHA} is no longer on main; skipping."
      [ -z "$(newer_code "$HEAD_SHA")" ] || skip "main has newer code than the tested ${HEAD_SHA}; its own CI run releases it."
    fi

    current="$(version_at HEAD)"
    if ! git rev-parse -q --verify "refs/tags/v${current}" > /dev/null; then
      echo "Version ${current} in Cargo.toml has no tag yet; releasing it."
      emit "v${current}" "$(git rev-parse HEAD)" true
    fi
    # After a published pre-release only a person decides what comes next: a bump would turn
    # code that is still being tested into the stable version that everybody gets.
    if [[ "$current" == *-* ]]; then
      hint="v${current} is a published pre-release. To release again, set the next version in Cargo.toml (scripts/sync_version.py --set)."
      [ "$EVENT_NAME" = "workflow_run" ] || fail "$hint"
      skip "::notice::$hint"
    fi
    latest="$(highest_tag)"
    if [ -n "$latest" ] && unchanged_since "$latest"; then
      skip "No change in ${RELEASE_PATHS[*]} since ${latest}; nothing to release."
    fi

    next="$(next_version "$current" "$latest")"
    echo "Bumping ${current} -> ${next} (attempt ${attempt})"
    python3 "$SCRIPTS/sync_version.py" --root "$PWD" --set "$next"
    git add -u
    git -c user.name="github-actions[bot]" -c user.email="41898282+github-actions[bot]@users.noreply.github.com" \
      commit -q -m "chore(release): bump version to v${next} [skip ci]"
    if git push origin HEAD:refs/heads/main; then
      emit "v${next}" "$(git rev-parse HEAD)" true
    fi
    echo "main moved in the meantime; looking again."
    git fetch origin main
    git reset -q --hard FETCH_HEAD
  done
  fail "Could not push the version bump to main."
}

git fetch --tags --force
echo "Event: ${EVENT_NAME} | ref: ${GIT_REF} | HEAD: $(git log -1 --pretty='%h %s')"

if [ -n "$INPUT_TAG" ]; then
  release_tag "$INPUT_TAG"
elif [[ "$GIT_REF" == refs/tags/v* ]]; then
  release_tag "${GIT_REF#refs/tags/}"
elif [ "$GIT_REF" != "refs/heads/main" ]; then
  # The bump is pushed to main, so starting from another branch would push that branch too.
  fail "Without a tag a release must start from main, not from ${GIT_REF}."
else
  release_main
fi
