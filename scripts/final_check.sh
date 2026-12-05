#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "=== 1. Git Revision & Clean Copy ==="
if git -C "$ROOT_DIR" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  COMMIT_SHA="$(git -C "$ROOT_DIR" rev-parse HEAD)"
  echo "git rev-parse HEAD: $COMMIT_SHA"
  git clone --local "$ROOT_DIR" "$TMP_DIR/repo" >/dev/null
else
  echo "git rev-parse HEAD: NOT_A_GIT_REPO (initialize git and commit before submission)"
  mkdir -p "$TMP_DIR/repo"
  tar -C "$ROOT_DIR" \
    --exclude='.venv' \
    --exclude='.git' \
    --exclude='__pycache__' \
    --exclude='.pytest_cache' \
    --exclude='.hypothesis' \
    --exclude='out' \
    -cf - . | tar -C "$TMP_DIR/repo" -xf -
fi

cd "$TMP_DIR/repo"

echo "=== 2. Verify Exact Dependency & Base Image Pins ==="
grep -E '^FROM python:3\.12\.[0-9]+-slim' Dockerfile
! grep -E '^FROM python:3\.12-slim(:latest)?$' Dockerfile
# Ensure every package requirement line uses exact == pinning
if grep -vE '^\s*(#|$)' requirements.txt | grep -vE '=='; then
  echo "ERROR: Unpinned dependency in requirements.txt"
  exit 1
fi
echo "All Dockerfile base image and requirements.txt pins verified."

echo "=== 3. Verify SUBMISSION.md Word Limit (<= 800 words) ==="
WORD_COUNT="$(wc -w < SUBMISSION.md | tr -d ' ')"
echo "SUBMISSION.md word count: $WORD_COUNT"
if [ "$WORD_COUNT" -gt 800 ]; then
  echo "ERROR: SUBMISSION.md exceeds 800 words ($WORD_COUNT)"
  exit 1
fi

echo "=== 4. Verify Cold Docker Build + Offline Tests + Sample Run (< 180s) ==="
T_BUILD_START="$(python3 -c 'import time; print(time.monotonic())')"
docker build --no-cache -t voice-audit:final-check . >/dev/null
T_BUILD_END="$(python3 -c 'import time; print(time.monotonic())')"

T_RUN_START="$(python3 -c 'import time; print(time.monotonic())')"
mkdir -p out && chmod 0777 out && rm -f out/report.html
docker run --rm --network=none -v "$PWD/out:/app/out" voice-audit:final-check >/dev/null
T_RUN_END="$(python3 -c 'import time; print(time.monotonic())')"
test -s out/report.html

docker run --rm --network=none voice-audit:final-check python -m pytest >/dev/null

python3 -c "
b = $T_BUILD_END - $T_BUILD_START
r = $T_RUN_END - $T_RUN_START
tot = b + r
print(f'Cold docker build : {b:.2f}s')
print(f'Container run 10k : {r:.2f}s')
print(f'Total (build+run) : {tot:.2f}s (limit: 180s)')
assert tot < 180.0, f'Exceeded 180s limit: {tot:.2f}s'
"

echo "=== 5. Verify Local make run-local (< 180s) and make test ==="
PYTHON_BIN="${ROOT_DIR}/.venv/bin/python"
if [ ! -x "$PYTHON_BIN" ]; then
  PYTHON_BIN="python3"
fi
if "$PYTHON_BIN" -c "import sys, yaml, numpy, sklearn, pytest, hypothesis; assert sys.version_info >= (3, 12)" >/dev/null 2>&1; then
  T_HOST_RUN_START="$(python3 -c 'import time; print(time.monotonic())')"
  make run-local PYTHON="$PYTHON_BIN"
  T_HOST_RUN_END="$(python3 -c 'import time; print(time.monotonic())')"
  python3 -c "
b = $T_BUILD_END - $T_BUILD_START
r = $T_HOST_RUN_END - $T_HOST_RUN_START
print(f'Local make run-local : {r:.2f}s')
print(f'Cold build+run-local : {b + r:.2f}s (150s threshold / 180s hard limit)')
"
  make test PYTHON="$PYTHON_BIN"
else
  echo "Skipping host .venv run-local/test (no Python 3.12+ with pinned deps on host; container checks passed)."
fi

echo "=== FINAL CHECK PASSED ==="
