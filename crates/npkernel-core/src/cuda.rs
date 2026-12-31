use super::*;
unsafe extern "C" {
    fn np_cv(
        n: i32,
        p: i32,
        mode: i32,
        kind: *const i32,
        h: *const f64,
        data: *const f64,
        out: *mut f64,
    ) -> i32;
}

impl Data {
    /// Double-precision tiled CUDA CV, up to sixteen mixed predictors.
    pub fn score_cuda(&self, h: &[f64], obj: Objective<'_>) -> Result<f64> {
        let n = self.n();
        let p = self.kinds.len();
        if !(2..=100_000_000).contains(&n) || p > 16 {
            return Err("unsupported CUDA dimensions");
        }
        self.smooth(h)?;
        let (mode, y) = match obj {
            Objective::Lscv(y, Fit::Constant) => (0, Some(y)),
            Objective::Aicc(y, Fit::Constant) => (1, Some(y)),
            Objective::DensityKl => (2, None),
            Objective::DensityLs => (3, None),
            _ => return Err("CUDA supports local constant and unconditional density criteria"),
        };
        let kinds = self
            .kinds
            .iter()
            .map(|k| match k {
                Continuous => Ok(0),
                Ordered => Ok(1),
                Unordered(k) => i32::try_from(*k).map_err(|_| "too many levels"),
            })
            .collect::<Result<Vec<_>>>()?;
        let mut data = vec![0.; n * (p + 1)];
        for (k, col) in data.chunks_exact_mut(n).take(p).enumerate() {
            for (v, r) in col.iter_mut().zip(self.rows()) {
                *v = r[k]
            }
        }
        if let Some(y) = y {
            outcome(y, n)?;
            data[n * p..].copy_from_slice(y)
        }
        let mut out = vec![0.; 2 * n];
        // SAFETY: kind and h contain p entries, data is (p+1)*n and out
        // is 2*n. The C ABI copies synchronously and retains no pointers.
        let status = unsafe {
            np_cv(
                n as i32,
                p as i32,
                mode,
                kinds.as_ptr(),
                h.as_ptr(),
                data.as_ptr(),
                out.as_mut_ptr(),
            )
        };
        if status != 0 {
            return Err("CUDA runtime error");
        }
        let mse = out[..n].iter().sum::<f64>() / n as f64;
        if mode != 1 {
            return finite(mse);
        }
        let tr = out[n..].iter().sum::<f64>();
        if tr + 2. >= n as f64 {
            return Err("insufficient AICc degrees of freedom");
        }
        finite(mse.ln() + (n as f64 + tr) / (n as f64 - tr - 2.))
    }
    pub fn select_cuda(&self, obj: Objective<'_>, search: &Search) -> Result<Optimum> {
        minimize(search, |h| self.score_cuda(h, obj))
    }
}
