use super::*;
use nalgebra::{DMatrix as Matrix, DVector as Vector};
use std::collections::BTreeMap;

/// Covariance of the residualized linear stage, conditional on its design.
#[derive(Clone, Copy, Debug)]
pub enum Covariance<'a> {
    Hc0,
    Hc1,
    Hc2,
    Hc3,
    Crv1(&'a [i64]),
    Crv2(&'a [i64]),
    Crv3(&'a [i64]),
    /// Bartlett weights, in input order. Lag zero is HC0.
    Hac(usize),
    /// Fixed-design Rademacher wild bootstrap.
    Wild {
        reps: usize,
        seed: u64,
    },
}

#[derive(Debug)]
pub struct Inference {
    pub standard_errors: Vec<f64>,
    /// Symmetric p by p matrix in row order.
    pub covariance: Vec<f64>,
    pub leverage: Vec<f64>,
    pub rss: f64,
    pub condition_number: f64,
}

pub(super) struct Stage {
    pub beta: Vec<f64>,
    pub rank: usize,
    u: Matrix<f64>,
    transform: Matrix<f64>,
    residual: Vector<f64>,
    condition: f64,
}

impl Stage {
    pub fn new(x: &[Vec<f64>], y: &[f64]) -> Result<Self> {
        let (n, p) = (y.len(), x.len());
        if n < p {
            return Err("underdetermined linear stage");
        }
        let a = Matrix::from_fn(n, p, |i, j| x[j][i]);
        let b = Vector::from_column_slice(y);
        if !a.iter().chain(b.iter()).all(|v| v.is_finite()) {
            return Err("invalid residuals");
        }
        let svd = a
            .clone()
            .try_svd(true, true, 5. * f64::EPSILON, 1000)
            .ok_or("SVD failed")?;
        let s = svd.singular_values;
        let tol = s[0] * n as f64 * f64::EPSILON;
        let rank = s.iter().filter(|&&v| v > tol).count();
        if rank == 0 {
            return Err("no identified regressor");
        }
        let u = svd.u.unwrap();
        let mut transform = svd.v_t.unwrap().transpose();
        // Reject a failed decomposition before reporting minimum-norm slopes.
        let error = (&u * Matrix::from_diagonal(&s) * transform.transpose() - &a).amax();
        if !error.is_finite() || error > 100. * tol {
            return Err("unstable SVD reconstruction");
        }
        for j in 0..p {
            transform
                .column_mut(j)
                .scale_mut(if j < rank { 1. / s[j] } else { 0. });
        }
        let beta = &transform * (u.transpose() * &b);
        let residual = b - a * &beta;
        if !beta.iter().all(|v| v.is_finite()) {
            return Err("nonfinite linear stage");
        }
        Ok(Self {
            beta: beta.as_slice().to_vec(),
            rank,
            u,
            transform,
            residual,
            condition: s[0] / s[rank - 1],
        })
    }
    pub fn infer(&self, method: Covariance<'_>) -> Result<Inference> {
        use Covariance::*;
        let (n, p) = self.u.shape();
        if n <= p || self.rank != p {
            return Err("inference requires full rank and positive residual degrees of freedom");
        }
        let leverage: Vec<_> = self.u.row_iter().map(|r| r.norm_squared()).collect();
        let mut meat = Matrix::zeros(p, p);
        let mut scores = self.u.clone();
        for (i, mut row) in scores.row_iter_mut().enumerate() {
            let d = 1. - leverage[i];
            if matches!(method, Hc2 | Hc3) && d <= 1e-12 {
                return Err("unit leverage");
            }
            row.scale_mut(
                self.residual[i]
                    / match method {
                        Hc2 => d.sqrt(),
                        Hc3 => d,
                        _ => 1.,
                    },
            );
        }
        match method {
            Hc0 | Hc1 | Hc2 | Hc3 => {
                meat = scores.transpose() * &scores;
                if matches!(method, Hc1) {
                    meat *= n as f64 / (n - p) as f64
                }
            }
            Hac(lags) => {
                if lags >= n {
                    return Err("lag exceeds sample");
                }
                meat = scores.transpose() * &scores;
                for lag in 1..=lags {
                    let gamma = scores.rows(lag, n - lag).transpose() * scores.rows(0, n - lag);
                    meat += (gamma.transpose() + gamma) * (1. - lag as f64 / (lags + 1) as f64);
                }
            }
            Crv1(ids) | Crv2(ids) | Crv3(ids) => {
                if ids.len() != n {
                    return Err("cluster length mismatch");
                }
                let mut groups = BTreeMap::new();
                for (i, id) in ids.iter().enumerate() {
                    groups.entry(id).or_insert_with(Vec::new).push(i)
                }
                let g = groups.len();
                if g < 2 {
                    return Err("need at least two clusters");
                }
                for rows in groups.values() {
                    let mut score = Vector::<f64>::zeros(p);
                    let mut hat = Matrix::<f64>::zeros(p, p);
                    for &i in rows {
                        for j in 0..p {
                            score[j] += scores[(i, j)];
                            if !matches!(method, Crv1(_)) {
                                for k in 0..p {
                                    hat[(j, k)] += self.u[(i, j)] * self.u[(i, k)]
                                }
                            }
                        }
                    }
                    // U_g' f(I-U_g U_g') = f(I-U_g' U_g) U_g'.
                    if !matches!(method, Crv1(_)) {
                        let eigen = hat.symmetric_eigen();
                        let v = eigen.eigenvectors;
                        score = v.transpose() * score;
                        for (s, &lambda) in score.iter_mut().zip(eigen.eigenvalues.iter()) {
                            let d = 1. - lambda;
                            if d <= 1e-12 {
                                return Err("singular cluster deletion");
                            }
                            *s /= if matches!(method, Crv2(_)) {
                                d.sqrt()
                            } else {
                                d
                            };
                        }
                        score = v * score;
                    }
                    meat += &score * score.transpose();
                }
                meat *= match method {
                    Crv1(_) => g as f64 / (g - 1) as f64 * (n - 1) as f64 / (n - p) as f64,
                    Crv3(_) => (g - 1) as f64 / g as f64,
                    _ => 1.,
                };
            }
            Wild { reps, seed } => {
                if reps < 2 {
                    return Err("need at least two bootstrap draws");
                }
                let mut rng = Random(seed);
                let mut mean = Vector::zeros(p);
                let mut draw = Vector::<f64>::zeros(p);
                for b in 1..=reps {
                    draw.fill(0.);
                    for row in scores.row_iter() {
                        let sign = if rng.unit() < 0.5 { -1. } else { 1. };
                        for j in 0..p {
                            draw[j] += sign * row[j]
                        }
                    }
                    let delta = &draw - &mean;
                    mean += &delta / b as f64;
                    meat += &delta * delta.transpose() * ((b - 1) as f64 / b as f64);
                }
                meat /= (reps - 1) as f64;
            }
        }
        let cov = &self.transform * meat * self.transform.transpose();
        if !cov.iter().all(|v| v.is_finite()) {
            return Err("covariance overflow");
        }
        Ok(Inference {
            standard_errors: cov.diagonal().iter().map(|v| v.max(0.).sqrt()).collect(),
            covariance: cov.as_slice().to_vec(),
            leverage,
            rss: finite(self.residual.norm_squared())?,
            condition_number: self.condition,
        })
    }
}
