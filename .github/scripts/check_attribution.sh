#!/usr/bin/env bash
# Rejects a pull request when its title, body, or any commit in base..head
# carries text matching the repository-wide disallowed-attribution pattern.
# The pattern comes from the Actions variable ATTRIBUTION_PATTERN and the
# pull request text arrives through the environment only; an unset pattern
# fails closed.
set -uo pipefail

if [ -z "${ATTRIBUTION_PATTERN:-}" ]; then
  echo "attribution: ATTRIBUTION_PATTERN is empty or unset; failing closed" >&2
  exit 1
fi

if [ -z "${BASE_SHA:-}" ] || [ -z "${HEAD_SHA:-}" ]; then
  echo "attribution: BASE_SHA and HEAD_SHA must both be set" >&2
  exit 1
fi

if ! git cat-file -e "${BASE_SHA}^{commit}" 2>/dev/null; then
  echo "attribution: BASE_SHA is not a commit in this checkout" >&2
  exit 1
fi

if ! git cat-file -e "${HEAD_SHA}^{commit}" 2>/dev/null; then
  echo "attribution: HEAD_SHA is not a commit in this checkout" >&2
  exit 1
fi

if ! commits="$(git log --format=%H "$BASE_SHA..$HEAD_SHA")"; then
  echo "attribution: could not list commits in range" >&2
  exit 1
fi

failed=0

scan() {
  local label="$1"
  local text="$2"
  local rc=0
  printf '%s\n' "$text" | ATTRIBUTION_PATTERN="$ATTRIBUTION_PATTERN" LABEL="$label" perl -ne '
    chomp;
    next if $_ eq "";
    if (/$ENV{ATTRIBUTION_PATTERN}/i) {
      print "attribution: $ENV{LABEL}: $_\n";
      $found = 1;
    }
    END { exit($found ? 1 : 0); }
  ' || rc=$?
  if [ "$rc" -eq 1 ]; then
    failed=1
  elif [ "$rc" -ne 0 ]; then
    echo "attribution: scan failed with status $rc for label: $label" >&2
    exit 2
  fi
}

scan "pull request title" "${PR_TITLE:-}"
scan "pull request body" "${PR_BODY:-}"

while IFS= read -r sha; do
  [ -n "$sha" ] || continue
  scan "commit $sha message" "$(git log -1 --format=%B "$sha")"
  scan "commit $sha author" "$(git log -1 --format='%an <%ae>' "$sha")"
  scan "commit $sha committer" "$(git log -1 --format='%cn <%ce>' "$sha")"
done <<< "$commits"

if [ "$failed" -ne 0 ]; then
  echo "attribution: FAILED"
  exit 1
fi

echo "attribution: OK"
