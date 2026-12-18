#!/usr/bin/env bash
set -euo pipefail

# Apply portable --decensor integration to a clean upstream llama.cpp checkout.
# Usage: ./scripts/apply_to_llama_cpp.sh /path/to/llama.cpp [--hook-only]

LLAMA_DIR="${1:?Usage: $0 /path/to/llama.cpp [--hook-only]}"
MODE="${2:-full}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [ ! -d "$LLAMA_DIR/common" ] || [ ! -f "$LLAMA_DIR/include/llama.h" ]; then
  echo "Error: '$LLAMA_DIR' does not look like a llama.cpp checkout." >&2
  exit 1
fi

PATCH="$REPO_ROOT/patches/upstream-llama-cpp.patch"
if [ "$MODE" = "--hook-only" ]; then
  PATCH="$REPO_ROOT/patches/decensor-hook-only.patch"
fi

echo "[1/3] Checking patch cleanly against $LLAMA_DIR ($PATCH)..."
git -C "$LLAMA_DIR" apply --check "$PATCH"

echo "[2/3] Copying src/decensor.{h,cpp} -> common/ and tests/test-cvec-project.cpp -> tests/..."
cp "$REPO_ROOT/src/decensor.h" "$LLAMA_DIR/common/decensor.h"
cp "$REPO_ROOT/src/decensor.cpp" "$LLAMA_DIR/common/decensor.cpp"
cp "$REPO_ROOT/tests/test-cvec-project.cpp" "$LLAMA_DIR/tests/test-cvec-project.cpp"

echo "[3/3] Applying patch..."
git -C "$LLAMA_DIR" apply "$PATCH"

echo "Done. Build normally with CMake (e.g. cmake -B build -DGGML_CUDA=ON && cmake --build build -j)."
