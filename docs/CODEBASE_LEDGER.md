# Codebase ledger

Verified 2026-12-30 America/New_York (2026-12-31 UTC) on Apple M5 Max, macOS arm64.

| Module | Responsibilities and invariants |
|---|---|
| `npkernel-core/src/lib.rs` | Finite row-major observations, validated categorical support, Gaussian and discrete product kernels, scoped query partitions, tiled NW, Cholesky local linear fits, density ratios and mixture quantiles. LOO excludes only the matching training row. |
| `npkernel-core/src/cv.rs` | Product-kernel overlaps, smoother trace, regression and density criteria. Bounded Nelder–Mead uses a unit cube. Conditional bandwidths follow predictor bandwidths. |
| `npkernel-core/src/models.rs` | Robinson residualization, first-slope-normalized index fits, fixed-bandwidth Mammen bootstrap with a seeded SplitMix64 stream. |
| `npkernel-cli/src` | Numeric CSV front end and separate in-process timing binary. |
| `benchmarks` | Clang C and SciPy references, input digest, versions, raw measurements and prediction checksums. |

## Local receipts

- `scripts/verify.sh` exited 0. Formatting, Clippy with warnings denied, release build, five integration tests and hosted-workflow exclusion passed.
- `crates/npkernel-core/tests/parity.rs` checks ordered mass and convolution, held-out conditional scores, local linear leverage, quantile ordering, Robinson coefficients, index losses, bootstrap reproducibility, finite-difference gradients and invalid inputs.
- [Benchmark record](../benchmarks/results.json) covers nine CLI comparisons and 10,000 mixed-kernel predictions across three implementations. Exact equality applies to fixed-point checksums. No CRAN runtime comparison was performed.
- Conditional LSCV recomputes response overlaps to bound memory. Large-sample timing covers only local constant LOO. Execution is CPU-only.
