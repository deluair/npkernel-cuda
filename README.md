# npkernel-cuda

Rust library and CLI for mixed-data kernel econometrics. The default backend uses scoped CPU threads. An optional CUDA backend evaluates four cross-validation criteria. [Estimator details](#estimators) · [Data manifest](data/MANIFEST.md) · [Measured results](benchmarks/results.json)

## Empirical results

The SIPP experiment predicts 401(k) participation from age, eligibility and years of education. It uses a Gaussian bandwidth of four years, Aitchison–Aitken smoothing of 0.25 and Wang–van Ryzin smoothing of 0.5. The nonzero fitted participation among ineligible observations shows the cost of smoothing across a structural boundary. Set the eligibility bandwidth to zero to keep the groups separate.

The Robinson model instead puts eligibility and the defined-benefit indicator in the linear stage, with age, marital status and education in the smoother at the same bandwidths. These are descriptive associations. The estimates use equal observation weights and do not account for survey design or establish causal effects.

The second workload pairs each industry’s prior trading-day return in basis points with industry code and weekday (Monday 0) to predict its current decimal return. Bandwidths are 100, 0.25 and 0.5. We train once and hold out October 19–30, 2026, using observed lags throughout. The ten-day holdout tests throughput and numerical agreement. It offers little evidence about forecast quality.

<!-- measured:start -->
### Participation in a 401(k), SIPP 1991

| Eligibility | Observations | Participation | Mean LOO estimate |
|---|---:|---:|---:|
| Ineligible | 6,233 | 0.000% | 11.573% |
| Eligible | 3,682 | 70.451% | 46.467% |
| Overall | 9,915 | 26.162% | 24.531% |

Mean squared leave-one-out error was 0.10856003. The separate Robinson fit gave the following linear coefficients in probability units.

| Regressor | Slope | HC3 SE |
|---|---:|---:|
| 401(k) eligibility | 0.708887 | 0.007597 |
| Defined-benefit plan indicator | -0.036014 | 0.007701 |

### Daily returns, 49 industries

| Training pairs | Held-out pairs | Mean realized | Mean prediction | RMSE |
|---:|---:|---:|---:|---:|
| 330,113 | 490 | 0.09300% | 0.04213% | 1.85212% |

### Same-host CPU performance

Apple M4, 10 logical CPUs, macOS-27.3.1-arm64-arm-64bit. Each median covers 7 timed runs following one warmup.

| Workload | Engine | Median ms | Time / Rust | Sum of predictions | Absolute sum difference | Max absolute difference |
|---|---|---:|---:|---:|---:|---:|
| SIPP | Rust | 0.5242 | 1.00× | 2432.2372527006728 | 0 | 0 |
| SIPP | Clang direct | 21.1260 | 40.30× | 2432.2372527006728 | 0 | 1.89e-15 |
| SIPP | Clang grouped | 1.9960 | 3.81× | 2432.2372527006728 | 0 | 3.33e-16 |
| SIPP | Base R | 1209.0000 | 2306.52× | 2432.2372527006678 | 5e-12 | 1.27e-14 |
| SIPP | NumPy/SciPy | 484.1357 | 923.63× | 2432.2372527006723 | 4.55e-13 | 4.44e-16 |
| FF49 | Rust | 2.6467 | 1.00× | 0.20643023768400262 | 0 | 0 |
| FF49 | Clang direct | 40.1370 | 15.16× | 0.2064302376840009 | 1.72e-15 | 2.56e-16 |
| FF49 | Clang grouped | 2.9500 | 1.11× | 0.20643023768400262 | 0 | 8.67e-19 |
| FF49 | Base R | 1947.0000 | 735.63× | 0.20643023768398416 | 1.85e-14 | 6.56e-16 |
| FF49 | NumPy/SciPy | 925.6342 | 349.73× | 0.20643023768400262 | 0 | 4.34e-18 |
<!-- measured:end -->

All engines time Nadaraya–Watson (NW) in process. Input parsing, process startup and output serialization are excluded. Native timing includes worker launch and construction of distance tables and grouped statistics. Both native implementations target the host CPU. Clang uses `-O3 -mcpu=native` on arm64, Rust uses `-C target-cpu=native`, fat LTO and one codegen unit. Both parallelize queries with up to one thread per logical CPU. The grouped C implementation uses the same pooled and category-specific sums as Rust. Rust also caches repeated training queries on sufficiently compact grids. The direct C reference evaluates all pairs in tiles.

Python uses SciPy distances and blocked NumPy reductions. R uses vectorized base R. BLAS is limited to one thread. These ratios include differences in algorithms and parallelism. CRAN `np` was unavailable on the measurement host. The results cover these two fixed-bandwidth CPU sweeps only. The benchmark checks **every prediction and the unrounded sum** against Rust at absolute tolerance 1e-10. [Raw JSON](benchmarks/results.json) includes seven timings, versions, compiler flags, input and binary output hashes, hexadecimal sums and separate estimator checks.

## Run

Build with stable Rust supporting edition 2024. Run from the repository root.

```sh
cargo build --release
bin=target/release/npkernel
file=data/sipp1991_401k.csv

# One leave-one-out estimate per complete row
"$bin" loo c,u2,o 4,.25,.5 --file "$file" age,e401,educ,p401 > target/participation.txt

# Robinson slopes, covariance, standard errors and diagnostics
"$bin" partial c,u2,o 4,.25,.5 hc3 --file "$file" age,marr,educ,e401,db,p401

# Regression LSCV search with lower and upper bounds
"$bin" select c,u2,o 1,0,.1 10,.5,.9 --file "$file" age,e401,educ,p401

# Headerless numeric CSV is still accepted on stdin
printf '25,0,12,0\n34,1,16,1\n42,1,12,0\n' | "$bin" nw c,u2,o 4,.25,.5
```

Use `--file PATH a,b,y` for headered CSV or a JSON array of records. Both formats accept gzip via a `.gz` suffix. JSON uses the `.json` or `.json.gz` extension. The selected fields must be numeric. Missing keys, null, blank, NA, N/A, NaN and dot drop the entire selected observation and increment a count on stderr. Invalid numbers, infinities and invalid category codes fail. CSV columns outside the selection are ignored. JSON is read into memory. The library exposes `Table::read`, `Table::csv` and `Table::json`.

The syntax is `npkernel OP TYPES BANDWIDTHS [PARAMS] [--file PATH COLUMNS]`. Use `c` for continuous, `uK` for codes 0 through K−1, and `o` for integer ranks. Supply one bandwidth per predictor. Put the response last unless the operation uses predictors alone.

| Operation | Extra parameters and result |
|---|---|
| `nw`, `loo`, `linear` | In-sample NW, leave-one-out NW or local linear estimates |
| `density`, `density-ls`, `kl` | Predictors alone. Joint density, density LSCV or negative mean held-out log density |
| `conditional`, `conditional-ls`, `conditional-kl` | Response bandwidth. Conditional density or CV score |
| `quantile` | Response bandwidth and interior probability |
| `ls`, `aicc` | Constant-fit regression score |
| `select` | Supply lower bounds in place of bandwidths, then upper bounds. Searches NW LSCV |
| `ichimura`, `klein-spady` | Lower and upper bounds on free slopes followed by bandwidth. All columns continuous, first slope fixed to one |
| `partial` | After predictors select linear columns, optional cluster ID, then response. Use `hc0`–`hc3`, `crv1`–`crv3`, `hac LAGS` or `wild REPS SEED` |
| `sig` | Zero-based predictor index, replicate count and seed. Outputs statistic and upper-tail p-value |

## Estimators

The library accepts separate evaluation data, multiple response dimensions for densities and explicit search limits. For example, in a crate with a path dependency on `crates/npkernel-core`, the following fits a conditional median at one evaluation point.

```rust
use npkernel_core::{Data, Kind::*, Table};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let t = Table::read("data/sipp1991_401k.csv", &["age", "marr", "inc"])?;
    let c = &t.columns;
    let rows = (0..c[0].len()).flat_map(|i| [c[0][i], c[1][i]]).collect();
    let x = Data::new(vec![Continuous, Unordered(2)], rows)?;
    let q = Data::new(vec![Continuous, Unordered(2)], vec![40., 1.])?;
    let median = x.smooth(&[4., 0.25])?.quantile(&c[2], 1500., &q, 0.5)?;
    println!("{}", median[0]);
    Ok(())
}
```

- Product weights combine Gaussian φ(d/h)/h, Aitchison–Aitken match weight 1−λ and mismatch λ/(K−1), and Wang–van Ryzin match weight 1−λ and mismatch (1−λ)λ^|d|/2. The unordered upper bound is (K−1)/K. Ordered λ lies in [0,1) on the infinite integer lattice.
- NW normalizes weights. Local linear regression centers and scales continuous columns, keeps the intercept, then pivots and reorthogonalizes the slopes by QR. Aliased slopes are omitted. Check `local_diagnostics` for rank and leverage, particularly for extrapolation. `nw_diagnostics` provides constant-fit leverage. Conditional density averages response kernels, and quantiles invert a Gaussian mixture using the survival function in the upper tail.
- `Data::select` uses bounded multistart Nelder–Mead. Regression LSCV scores held-out MSE. AICc scores log(MSE) + (n + tr S)/(n − tr S − 2). Density LSCV uses analytic kernel convolutions. Conditional LSCV integrates each held-out mixture. KL-CV minimizes negative mean held-out log density. Append response bounds after predictor bounds. Check `converged` and examine boundary solutions.
- Robinson estimation residualizes the response and linear columns by leave-one-out regression and uses a minimum-norm SVD solve. Inference requires full rank and positive residual degrees of freedom. HC2/HC3 adjust for leverage. CRV1 uses G/(G−1) × (n−1)/(n−p), CRV2 uses inverse square-root cluster adjustments, and CRV3 uses inverse adjustments with (G−1)/G scaling around the full estimate. HAC uses Bartlett weights in input order. The seeded Rademacher bootstrap holds the residualized design fixed. These covariances apply only to the linear stage and omit bandwidth uncertainty.
- Ichimura minimizes held-out squared loss. Klein–Spady minimizes binary log loss with probabilities clipped to [1e−12, 1−1e−12]. The Racine-style significance test averages squared slopes or contrasts against the mode. Its null fit holds one column at the median or mode. It uses centered, rescaled residuals, Mammen multipliers, fixed bandwidths and the plus-one p-value including ties.

Method references include [Hayfield and Racine (2008)](https://doi.org/10.18637/jss.v027.i05) and the [np significance implementation](https://github.com/cran/np/blob/master/R/np.sigtest.R). Search defaults, factor encoding and inference can differ from CRAN `np`.

## Verification and limits

Run `./scripts/verify.sh` locally with Cargo, rustfmt, Clippy, Clang/Clang++, ar, NumPy, SciPy, pandas and statsmodels. The script uses `/tmp/sota-venv/bin/python` if available and falls back to `python3`. Set `PYTHON` to an interpreter path to override. R runs when `Rscript` is on PATH. Verification regenerates the JSON and measured tables from the committed inputs. No hosted workflow is used.

The optional Linux CUDA build requires a CUDA toolkit at `CUDA_HOME` (default `/usr/local/cuda`). Use `cargo build --release -p npkernel-core --features cuda`, then `Data::score_cuda` or `Data::select_cuda` for constant-fit LSCV/AICc and unconditional density LSCV/KL with up to 16 predictors. Each evaluation transfers the data and returns per-row losses and leverages. Run `NPKERNEL_TEST_CUDA=1 ./scripts/verify.sh` on an NVIDIA host. The M4 run checked the shared C++ arithmetic and Rust interface in host-test mode. **CUDA compilation and device execution remain unverified.**

Most ungrouped sweeps cost quadratic time. Conditional LSCV costs cubic time. The exact grouped path requires a continuous integer-valued column, an unordered column and an ordered column, in that order, with bounded support. Other inputs use direct evaluation. Log-domain fallback helps with tiny weights on CPU. Zero discrete support, unrepresentable distances or density scales, singular cluster deletions and inadequate degrees of freedom can still prevent estimation. Use appropriately scaled data.
