# npkernel-cuda

Mixed-data kernel econometrics in Rust. The backend runs on CPUs using scoped threads, including on Apple Silicon. It has no CUDA backend or NVIDIA dependency. The core uses the Rust standard library and system `libm`.

## Measured performance

One leave-one-out Nadaraya–Watson sweep predicts price from carat, cut and color for 10,000 observations from [ggplot2 diamonds](https://ggplot2.tidyverse.org/reference/diamonds.html). The benchmark uses every fifth row beginning at row 1, with bandwidths (0.125, 0.25, 0.5).

| Implementation | Median per sweep | Time divided by Rust time |
|---|---:|---:|
| Rust release, scoped threads | 29.604 ms | 1.00× |
| Apple Clang C, single thread, `-O3` | 192.027 ms | 6.49× |
| NumPy/SciPy, blocked, single-thread BLAS | 411.547 ms | 13.90× |

[Raw results and versions](benchmarks/results.json) · Apple M5 Max, macOS arm64, 18 logical CPUs. Each implementation times seven in-process sweeps after one warmup. Rust timing includes thread creation and output allocation. Input parsing, process startup and serialization are excluded. These ratios include parallelism and apply to this sweep only.

Every prediction is compared at relative tolerance 1e-11 and absolute tolerance 1e-9. Rounding each prediction to units of 0.0001 gives the same integer sum (405684213443) and vector SHA-256 across all three implementations. Floating-point sums differ in the last digits.

## Run

Use current stable Rust with edition 2024 support. Input is headerless numeric CSV, one observation per line. Put the response last. This example uses the first three diamonds rows.

```sh
cargo build --release
printf '0.23,4,1,326\n0.21,3,1,326\n0.23,1,1,327\n' |
  target/release/npkernel loo c,u5,o .125,.25,.5
```

`c` denotes a continuous value, `uK` an integer code from 0 through K−1, and `o` an integer rank. Bandwidths follow column order. Predictions use the input rows as evaluation points.

| Operation | Output |
|---|---|
| `nw`, `loo`, `linear` | Local constant, leave-one-out local constant, local linear |
| `density`, `kl` | Joint density or negative mean leave-one-out log density. Omit the response. |
| `conditional`, `quantile` | Append response bandwidth after the bandwidth list. For quantiles append the probability next. |
| `ls`, `aicc` | Local constant regression criterion at the supplied bandwidths |

## Library

Add `npkernel-core` as a path dependency from `crates/npkernel-core`. The library also accepts separate evaluation data, multivariate density responses, model searches and bootstrap settings.

```rust
use npkernel_core::{Data, Fit, Kind::*, Objective, Search};

fn main() -> npkernel_core::Result<()> {
    let x = Data::new(vec![Continuous, Unordered(5), Ordered],
                      vec![0.23, 4., 1., 0.21, 3., 1., 0.23, 1., 1.])?;
    let y = [326., 326., 327.];
    let search = Search {
        bounds: vec![(0.01, 0.3), (0.01, 0.8), (0.01, 0.95)],
        starts: 4, iterations: 120, tolerance: 1e-6,
    };
    let best = x.select(Objective::Lscv(&y, Fit::Constant), &search)?;
    let k = x.smooth(&best.parameters)?;
    println!("{:?}", k.regress(&y, &x, Fit::Constant, false)?);
    Ok(())
}
```

The excerpt demonstrates the API. Use an adequately sized sample for inference. Check `best.converged` before interpreting an optimum.

## Estimators

For each pair, multiply a Gaussian density φ(d/h)/h for each continuous difference d by the following discrete weights.

- Aitchison–Aitken gives 1−λ for a match and λ/(K−1) otherwise, with 0 ≤ λ ≤ (K−1)/K.
- Wang–van Ryzin gives 1−λ for a match and (1−λ)λ^|d|/2 otherwise, with 0 ≤ λ < 1. The support is the integer lattice, including ranks beyond the sample endpoints.

`Kernel::density` averages these products. `regress` returns Σwᵢyᵢ/Σwᵢ or the intercept of weighted least squares on centered, bandwidth-scaled continuous columns. Discrete columns affect weights. `conditional` averages response kernels using normalized predictor weights. `quantile` bisects the continuous Gaussian mixture CDF, using the survival function above the median.

`Data::select` runs deterministic multistart bounded Nelder–Mead. Regression LSCV minimizes leave-one-out MSE. AICc minimizes log(MSE) + (n + tr S)/(n − tr S − 2) for the full smoother S. Density LSCV integrates the squared estimate by kernel convolution and subtracts twice the mean held-out density. Conditional LSCV integrates each held-out conditional estimate separately. KL-CV minimizes negative mean held-out log density. Append response bounds after predictor bounds for conditional searches.

- `Kernel::partial` regresses leave-one-out residuals of the response on residualized linear regressors, then smooths y − Xβ (Robinson).
- `Data::index` fixes β₁ = 1 and jointly searches remaining slopes and one Gaussian bandwidth. Ichimura minimizes held-out squared error. Klein–Spady maximizes held-out binary log likelihood with probabilities clipped to [1e−12, 1−1e−12].
- `Kernel::significance` implements a single-variable, unpivoted Racine-style wild bootstrap. The statistic averages squared slopes or categorical contrasts against the mode. Hold the tested column at its median or mode for the null fit, rescale centered null residuals to the unrestricted residual standard deviation, and apply Mammen multipliers. The upper-tail p-value is (1 + exceedances)/(1 + replicates), counting ties.

Method references include [Hayfield and Racine (2008)](https://doi.org/10.18637/jss.v027.i05) and the [np significance implementation](https://github.com/cran/np/blob/master/R/np.sigtest.R). The Rust API uses fixed bandwidths and explicit numeric encoding. It does not reproduce R defaults or guarantee identical inference to CRAN np.

## Verification and limits

Run `scripts/verify.sh` with Rust, rustfmt, Clippy, Clang and uv. The script checks for hosted workflows, runs release tests and parity checks, and regenerates the JSON. The first run downloads NumPy, SciPy and a [checksum-pinned CSV](https://vincentarelbundock.github.io/Rdatasets/csv/ggplot2/diamonds.csv).

The tiled regression sweep uses 16 queries by 256 training rows without storing an n×n matrix. For fixed dimension most criteria take quadratic time. Exact conditional LSCV takes cubic time and linear scratch space per worker. Narrow bandwidths can underflow. Empty support, singular local designs and invalid AICc degrees of freedom return errors. The search can stop at local minima. Use finite, complete observations and scale continuous columns before fitting ill-conditioned designs.
