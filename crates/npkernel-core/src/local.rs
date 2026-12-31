use super::*;

// Reorthogonalized modified Gram-Schmidt with column pivoting after
// the intercept. Reuse the same column-major workspace for every query.
struct Qr {
    cols: Vec<Vec<f64>>,
    r: Vec<f64>,
    perm: Vec<usize>,
    rhs: Vec<f64>,
    response: Vec<f64>,
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

impl Qr {
    fn new(n: usize, p: usize) -> Self {
        Self {
            cols: vec![vec![0.; n]; p],
            r: vec![0.; p * p],
            perm: (0..p).collect(),
            rhs: vec![0.; p],
            response: vec![0.; n],
        }
    }
    fn solve(&mut self, target: usize, diag: Option<usize>) -> Result<(f64, f64, usize)> {
        let p = self.cols.len();
        for (i, v) in self.perm.iter_mut().enumerate() {
            *v = i
        }
        let norm = |c: &Vec<f64>| dot(c, c);
        let tol = self.response.len().max(p) as f64
            * f64::EPSILON
            * self.cols.iter().map(norm).fold(0., f64::max).sqrt();
        let mut rank = 0;
        let mut leverage = 0.;
        for i in 0..p {
            if i > 0 {
                let pivot = (i..p)
                    .max_by(|&j, &k| norm(&self.cols[j]).total_cmp(&norm(&self.cols[k])))
                    .unwrap();
                self.cols.swap(i, pivot);
                self.perm.swap(i, pivot);
                for k in 0..i {
                    self.r.swap(k * p + i, k * p + pivot)
                }
            }
            let (head, tail) = self.cols.split_at_mut(i + 1);
            let q = &mut head[i];
            let d = finite(norm(q).sqrt())?;
            if d <= tol {
                break;
            }
            self.r[i * p + i] = d;
            for a in q.iter_mut() {
                *a /= d
            }
            if let Some(j) = diag {
                leverage += q[j] * q[j]
            }
            self.rhs[i] = dot(q, &self.response);
            for (j, c) in tail.iter_mut().enumerate() {
                let mut total = 0.;
                for _ in 0..2 {
                    let a = dot(q, c);
                    total += a;
                    for (v, u) in c.iter_mut().zip(q.iter()) {
                        *v -= a * u
                    }
                }
                self.r[i * p + i + 1 + j] = total;
            }
            rank += 1;
        }
        if rank == 0 || (target != 0 && rank < p) {
            return Err("unidentified local coefficient");
        }
        for i in (0..rank).rev() {
            let offset = dot(&self.r[i * p + i + 1..i * p + rank], &self.rhs[i + 1..rank]);
            self.rhs[i] = finite((self.rhs[i] - offset) / self.r[i * p + i])?;
        }
        let idx = self.perm.iter().position(|&j| j == target).unwrap();
        Ok((self.rhs[idx], leverage, rank))
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Local {
    pub estimate: f64,
    pub leverage: f64,
    pub rank: usize,
}
impl Kernel<'_> {
    /// Constant-fit training predictions and exact smoother diagonal.
    pub fn nw_diagnostics(&self, y: &[f64]) -> Result<Vec<Local>> {
        outcome(y, self.x.n())?;
        let emit = |estimate, leverage| Local {
            estimate,
            leverage,
            rank: 1,
        };
        if let Some(result) = self.grid(y, self.x, false, emit) {
            return result;
        }
        parallel(y.len(), Local::default(), |start, out| {
            let mut w = vec![0.; y.len()];
            for (i, row) in out.iter_mut().enumerate() {
                let j = start + i;
                self.normal_weights(self.x.row(j), None, &mut w)?;
                *row = emit(finite(dot(&w, y))?, w[j]);
            }
            Ok(())
        })
    }
    /// Training predictions, diagonal of the smoother and numerical design rank.
    pub fn local_diagnostics(&self, y: &[f64]) -> Result<Vec<Local>> {
        outcome(y, self.x.n())?;
        self.local(y, self.x, false, None)
    }
    pub(super) fn local(
        &self,
        y: &[f64],
        q: &Data,
        loo: bool,
        derivative: Option<usize>,
    ) -> Result<Vec<Local>> {
        let p = 1 + self.continuous.len();
        if y.len() - usize::from(loo) < p {
            return Err("too few local observations");
        }
        let target = derivative.map_or(0, |k| {
            1 + self.continuous.iter().position(|&j| j == k).unwrap()
        });
        parallel(q.n(), Local::default(), |start, out| {
            let mut qr = Qr::new(y.len(), p);
            for (i, result) in out.iter_mut().enumerate() {
                let r = start + i;
                let u = q.row(r);
                let skip = loo.then_some(r);
                self.normal_weights(u, skip, &mut qr.cols[0])?;
                for (j, t) in self.x.rows().enumerate() {
                    let w = qr.cols[0][j].sqrt();
                    qr.cols[0][j] = w;
                    qr.response[j] = w * y[j];
                    for (l, &k) in self.continuous.iter().enumerate() {
                        qr.cols[l + 1][j] = if w == 0. {
                            0.
                        } else {
                            w * ((t[k] - u[k]) / self.h[k])
                        };
                    }
                }
                let (beta, leverage, rank) =
                    qr.solve(target, std::ptr::eq(q, self.x).then_some(r))?;
                *result = Local {
                    estimate: finite(beta / derivative.map_or(1., |k| self.h[k]))?,
                    leverage,
                    rank,
                };
            }
            Ok(())
        })
    }
}
