use super::*;

#[derive(Debug)]
pub struct Partial {
    pub rank: usize,
    pub inference: Option<Inference>,
    pub beta: Vec<f64>,
    pub nonlinear: Vec<f64>,
    pub fitted: Vec<f64>,
}
impl Kernel<'_> {
    /// Robinson residualization with one entry of x per linear regressor.
    pub fn partial(&self, y: &[f64], x: &[&[f64]], fit: Fit) -> Result<Partial> {
        self.partial_impl(y, x, fit, None)
    }
    pub fn partial_inference(
        &self,
        y: &[f64],
        x: &[&[f64]],
        fit: Fit,
        method: Covariance<'_>,
    ) -> Result<Partial> {
        self.partial_impl(y, x, fit, Some(method))
    }
    fn partial_impl(
        &self,
        y: &[f64],
        x: &[&[f64]],
        fit: Fit,
        method: Option<Covariance<'_>>,
    ) -> Result<Partial> {
        let p = x.len();
        if p == 0 {
            return Err("missing linear regressors");
        }
        let residual = |v: &[f64]| -> Result<Vec<f64>> {
            Ok(self
                .regress(v, self.x, fit, true)?
                .iter()
                .zip(v)
                .map(|(m, t)| t - m)
                .collect())
        };
        let ry = residual(y)?;
        let rx = x.iter().map(|v| residual(v)).collect::<Result<Vec<_>>>()?;
        let stage = inference::Stage::new(&rx, &ry)?;
        let inference = method.map(|m| stage.infer(m)).transpose()?;
        let beta = stage.beta;
        let linear: Vec<_> = (0..y.len())
            .map(|i| x.iter().zip(&beta).map(|(v, b)| v[i] * b).sum::<f64>())
            .collect();
        let rem: Vec<_> = y.iter().zip(&linear).map(|(v, m)| v - m).collect();
        let nonlinear = self.regress(&rem, self.x, fit, false)?;
        let fitted = linear
            .iter()
            .zip(&nonlinear)
            .map(|(a, b)| finite(a + b))
            .collect::<Result<_>>()?;
        Ok(Partial {
            rank: stage.rank,
            inference,
            beta,
            nonlinear,
            fitted,
        })
    }

    pub fn significance(
        &self,
        y: &[f64],
        column: usize,
        fit: Fit,
        reps: usize,
        seed: u64,
    ) -> Result<Test> {
        let k = *self.x.kinds.get(column).ok_or("invalid test column")?;
        if reps == 0 {
            return Err("missing bootstrap repetitions");
        }
        let fitted = self.regress(y, self.x, fit, false)?;
        let mut vals: Vec<_> = self.x.rows().map(|r| r[column]).collect();
        vals.sort_by(f64::total_cmp);
        let mut reference = vals[vals.len() / 2];
        if k == Continuous && vals.len().is_multiple_of(2) {
            reference = 0.5 * reference + 0.5 * vals[vals.len() / 2 - 1]
        }
        if k != Continuous {
            let (mut run, mut mode) = (0, 0);
            for i in 0..vals.len() {
                if i == 0 || vals[i] != vals[i - 1] {
                    run = 0
                }
                run += 1;
                if run > mode {
                    mode = run;
                    reference = vals[i]
                }
            }
        }
        let mut null = self.x.clone();
        for row in null.values.chunks_exact_mut(self.x.kinds.len()) {
            row[column] = reference
        }
        null.lattice = None;
        let restricted = self.regress(y, &null, fit, false)?;
        let statistic = |v: &[f64]| -> Result<f64> {
            let effects = if k == Continuous {
                self.predict(v, self.x, fit, false, Some(column))?
            } else {
                self.regress(v, self.x, fit, false)?
                    .iter()
                    .zip(self.regress(v, &null, fit, false)?)
                    .map(|(m, b)| m - b)
                    .collect()
            };
            finite(effects.iter().map(|v| v * v).sum::<f64>() / y.len() as f64)
        };
        let observed = statistic(y)?;
        if observed == 0. {
            return Ok(Test {
                statistic: 0.,
                p_value: 1.,
            });
        }
        let centered = |m: &[f64]| {
            let mut r: Vec<_> = y.iter().zip(m).map(|(a, b)| a - b).collect();
            let avg = r.iter().sum::<f64>() / r.len() as f64;
            for v in &mut r {
                *v -= avg
            }
            r
        };
        let ss = |v: &[f64]| v.iter().map(|a| a * a).sum::<f64>();
        let residual = centered(&restricted);
        let scale = finite((ss(&centered(&fitted)) / ss(&residual)).sqrt())?;
        let mut rng = Random(seed);
        let mut star = vec![0.; y.len()];
        let mut count = 0;
        let s = 5f64.sqrt();
        for _ in 0..reps {
            for i in 0..star.len() {
                let multiplier = if rng.unit() < (s + 1.) / (2. * s) {
                    (1. - s) / 2.
                } else {
                    (1. + s) / 2.
                };
                star[i] = restricted[i] + residual[i] * scale * multiplier
            }
            if statistic(&star)? >= observed {
                count += 1
            }
        }
        Ok(Test {
            statistic: observed,
            p_value: (count as f64 + 1.) / (reps as f64 + 1.),
        })
    }
}
#[derive(Debug, PartialEq)]
pub struct Test {
    pub statistic: f64,
    pub p_value: f64,
}
#[derive(Clone, Copy, PartialEq)]
pub enum Index {
    Ichimura,
    KleinSpady,
}
#[derive(Debug)]
pub struct SingleIndex {
    pub beta: Vec<f64>,
    pub bandwidth: f64,
    pub fitted: Vec<f64>,
    pub optimum: Optimum,
}
impl Data {
    /// First coefficient normalized to one. Last search coordinate is the bandwidth.
    pub fn index(&self, y: &[f64], method: Index, search: &Search) -> Result<SingleIndex> {
        outcome(y, self.n())?;
        if self.kinds.len() != search.bounds.len() || self.kinds.iter().any(|&k| k != Continuous) {
            return Err("expected numeric index columns and p search bounds");
        }
        if method == Index::KleinSpady
            && (!y.contains(&0.) || !y.contains(&1.) || y.iter().any(|&v| v != 0. && v != 1.))
        {
            return Err("expected two binary classes");
        }
        let predict = |params: &[f64], loo: bool| {
            let (&h, beta) = params.split_last().unwrap();
            let z = Self::new(
                vec![Continuous],
                self.rows()
                    .map(|r| r[0] + r[1..].iter().zip(beta).map(|(v, b)| v * b).sum::<f64>())
                    .collect(),
            )?;
            z.smooth(&[h])?.regress(y, &z, Fit::Constant, loo)
        };
        let optimum = minimize(search, |params| {
            let fitted = predict(params, true)?;
            finite(
                fitted
                    .iter()
                    .zip(y)
                    .map(|(&m, &v)| match method {
                        Index::Ichimura => (v - m).powi(2),
                        Index::KleinSpady => {
                            let p = m.clamp(1e-12, 1. - 1e-12);
                            if v == 1. { -p.ln() } else { -(-p).ln_1p() }
                        }
                    })
                    .sum::<f64>()
                    / self.n() as f64,
            )
        })?;
        let fitted = predict(&optimum.parameters, false)?;
        let (&bandwidth, b) = optimum.parameters.split_last().unwrap();
        let mut beta = vec![1.];
        beta.extend_from_slice(b);
        Ok(SingleIndex {
            beta,
            bandwidth,
            fitted,
            optimum,
        })
    }
}
