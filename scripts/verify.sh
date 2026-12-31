#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -d .github/workflows ]] && find .github/workflows -type f \( -iname '*.yml' -o -iname '*.yaml' \) -print | grep -q .; then
  echo "Hosted workflows are forbidden" >&2
  exit 1
fi
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test --release
cargo build --release
clang -std=c11 -O3 -Wall -Wextra -Werror benchmarks/reference.c -lm -o target/reference
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export UV_CACHE_DIR="$PWD/target/uv"
uv run --with numpy --with scipy python benchmarks/check.py
