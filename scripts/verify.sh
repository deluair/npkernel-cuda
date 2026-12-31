#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -d .github/workflows ]] && [[ -n "$(find .github/workflows -type f \( -iname '*.yml' -o -iname '*.yaml' \) -print)" ]]; then
  echo "Hosted workflows are forbidden" >&2
  exit 1
fi
if git ls-files | grep -E '(^|/)(\.status|\.prompt\.txt|\.runner\.sh|\.run\.log|\.events\.jsonl|\.last\.md|.*\.DONE|.*\.log|.*\.dta|target/.*|__pycache__/.*)$'; then
  echo "Tracked runner or build artifacts" >&2
  exit 1
fi
export RUSTFLAGS="-C target-cpu=native"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
cargo fmt --check
cargo clippy --locked --all-targets --features cv-host-test -- -D warnings
cargo test --locked --release --features cv-host-test
cargo build --locked --release
if [[ "${NPKERNEL_TEST_CUDA:-0}" == 1 ]]; then
  cargo test --locked -p npkernel-core --release --features cuda
fi
case "$(uname -m)" in
  aarch64|arm64) cpu=-mcpu=native ;;
  *) cpu=-march=native ;;
esac
export CFLAGS="-std=c11 -O3 $cpu -pthread -Wall -Wextra -Werror"
clang $CFLAGS benchmarks/reference.c -lm -o target/reference
python="${PYTHON:-/tmp/sota-venv/bin/python}"
if [[ ! -x "$python" ]]; then python=python3; fi
"$python" benchmarks/check.py
"$python" benchmarks/render.py
