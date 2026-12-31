# Codebase ledger

## 2026-12-31 · SOTA v2

The previous baseline timed a 10,000-row diamonds subsample on another host with single-threaded C. It relied on external downloads, a fixed benchmark shape, rounded checksums and headerless stdin. Cholesky on normal equations rejected aliased columns. The original diamonds test fixture remains for regression coverage. New empirical inputs and all timed sweeps are local.

| Module | Responsibilities and invariants |
|---|---|
| [Input](../crates/npkernel-core/src/input.rs) | Named CSV and JSON projections, optional gzip, complete cases, dropped-row counts and strict numeric conversion. |
| [Core](../crates/npkernel-core/src/lib.rs) | Row-major finite observations, support bounds, mixed kernels, scoped workers, 16 × 256 direct NW tiles, conditional densities and mixture quantiles. |
| [Grid](../crates/npkernel-core/src/grid.rs) | Exact integer lattice, at most two million cells including pooled counts. Compute mismatch × pooled + (match − mismatch) × own category. Use compact column arrays and 256-cell tiles. Cache training queries when the grid is smaller than the sample. LOO removes one observation. |
| [Stability](../crates/npkernel-core/src/stable.rs) | Log weights, shifted normalization and log-sum-exp for CPU tails. Structural zeros remain excluded. |
| [Local](../crates/npkernel-core/src/local.rs) | Retain intercept, pivot continuous slopes, reorthogonalize QR columns twice. Reuse worker scratch. Return numerical rank and hat diagonal in the estimation pass. |
| [CV](../crates/npkernel-core/src/cv.rs) | Analytic overlap, held-out losses, single-pass fitted values and trace for AICc, bounded multistart Nelder–Mead. Conditional response bounds follow predictor bounds. Exact conditional LSCV remains cubic. |
| [CUDA adapter](../crates/npkernel-core/src/cuda.rs) and [kernel](../crates/npkernel-core/src/cv.cu) | Optional double-precision 128-query × 128-row shared-memory tiles for constant regression and unconditional density criteria. Maximum 16 predictors. Synchronous copy per candidate, CPU reduction and search. Host-test feature executes shared arithmetic via Clang++. |
| [Models](../crates/npkernel-core/src/models.rs) | Robinson residualization, first-coefficient-normalized index models, single-variable Mammen significance test with plus-one tail correction. |
| [Inference](../crates/npkernel-core/src/inference.rs) | SVD rank threshold n × ε × largest singular value. Minimum-norm slopes with a reconstruction check. Full-rank residualized inference only. Cluster adjustments use p × p eigenproblems. HAC respects input order. Seeded fixed-design wild bootstrap. |
| [CLI](../crates/npkernel-cli/src/main.rs) | File and stdin commands, summaries and diagnostics. [Timing binary](../crates/npkernel-cli/src/bench.rs) separates parsing from kernel execution. |
| [Harness](../benchmarks/check.py) | SIPP LOO and the 330,603-pair industry panel. SciPy, base R and two pthread Clang implementations. Raw runs and unrounded errors in [results.json](../benchmarks/results.json). [Renderer](../benchmarks/render.py) refreshes README tables. |

## Local verification

Run [scripts/verify.sh](../scripts/verify.sh) from a clean checkout. It checks workflow exclusion, tracked runner artifacts, formatting, Clippy and release tests. It builds the CPU executables and runs seven timed repetitions after one warmup. A change to any input digest, a non-finite prediction, a vector error or a sum error above 1e-10 fails verification.

- [Original tests](../crates/npkernel-core/tests/parity.rs) cover ordered mass, density convolution, conditional scores, bandwidth search, index losses, local leverage, finite-difference gradients and seeded tests.
- [Upgrade tests](../crates/npkernel-core/tests/upgrade.rs) cover CSV/JSON/gzip, disconnected support, tails, aliases, covariance identities, grouped versus direct estimates and AICc, and four tiled CV scores on a partial final block.
- [Independent checks](../benchmarks/parity.py) compare 103 systematically selected SIPP rows against NumPy least squares, SciPy root finding, statsmodels sandwich estimators and explicit cluster-space CRV2/CRV3 matrices. Full-sample Robinson estimates are recorded separately.

The M4 has no CUDA toolkit or NVIDIA device. The C++ host test exercises the Rust ABI and arithmetic. Device compilation, synchronization and throughput require separate verification with NPKERNEL_TEST_CUDA=1 on a CUDA host. The installed R lacks CRAN np. The R timings describe the included base R implementation. The benchmark makes no speed claim for other estimators or general noninteger designs.
