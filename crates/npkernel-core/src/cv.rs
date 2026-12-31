use super::*;

#[derive(Clone, Copy)]
pub enum Objective<'a> {
    Lscv(&'a [f64], Fit),
    Aicc(&'a [f64], Fit),
    DensityLs,
    DensityKl,
    ConditionalLs(&'a Data),
    ConditionalKl(&'a Data),
}
use Objective::*;
impl Kernel<'_> {
    // Integral (or sum) of two translated product kernels.
    fn overlap(&self, a: &[f64], b: &[f64]) -> f64 {
        self.parts
            .iter()
            .enumerate()
            .map(|(i, &k)| {
                let d = (a[i] - b[i]).abs();
                match k {
                    G(s) => {
                        s * (-0.25 * (d * s).powi(2)).exp() / (2. * std::f64::consts::PI.sqrt())
                    }
                    A(u, v) => {
                        if d == 0. {
                            u * u + v * (1. - u)
                        } else {
                            v * (1. + u - v)
                        }
                    }
                    W(l) => {
                        let tail = 0.5 * l * l / (1. - l * l);
                        (1. - l).powi(2)
                            * if d == 0. {
                                1. + tail
                            } else {
                                l.powi(d as i32) * (1. + 0.25 * (d - 1.) + tail)
                            }
                    }
                }
            })
            .product()
    }
    fn leverage(&self) -> Result<f64> {
        let p = self.continuous.len() + 1;
        let diag = parallel(self.x.n(), 0., |start, out| {
            let mut a = vec![0.; p * p];
            let mut b = vec![0.; p];
            let mut z = vec![1.; p];
            for (r, v) in out.iter_mut().enumerate() {
                let u = self.x.row(start + r);
                a.fill(0.);
                b.fill(0.);
                b[0] = self.weight(u, u);
                for t in self.x.rows() {
                    let w = self.weight(u, t);
                    for (i, &k) in self.continuous.iter().enumerate() {
                        z[i + 1] = (t[k] - u[k]) / self.h[k]
                    }
                    for i in 0..p {
                        for j in 0..=i {
                            a[i * p + j] += w * z[i] * z[j]
                        }
                    }
                }
                solve(&mut a, &mut b)?;
                *v = b[0];
            }
            Ok(())
        })?;
        Ok(diag.iter().sum())
    }
}
impl Data {
    /// Conditional objectives take predictor bandwidths followed by response bandwidths.
    pub fn score(&self, h: &[f64], obj: Objective<'_>) -> Result<f64> {
        let n = self.n();
        let nf = n as f64;
        let p = self.kinds.len();
        if n < 2 || h.len() < p {
            return Err("insufficient rows or bandwidths");
        }
        let conditional = matches!(obj, ConditionalLs(_) | ConditionalKl(_));
        if !conditional && h.len() != p {
            return Err("unexpected response bandwidths");
        }
        let k = self.smooth(&h[..p])?;
        match obj {
            Lscv(y, fit) | Aicc(y, fit) => {
                let loo = matches!(obj, Lscv(..));
                let pred = k.regress(y, self, fit, loo)?;
                let mse = y
                    .iter()
                    .zip(pred)
                    .map(|(a, b)| (a - b).powi(2))
                    .sum::<f64>()
                    / nf;
                if loo {
                    return finite(mse);
                }
                let tr = if fit == Fit::Linear {
                    k.leverage()?
                } else {
                    parallel(n, 0., |start, out| {
                        for (r, v) in out.iter_mut().enumerate() {
                            let u = self.row(start + r);
                            *v = k.weight(u, u) / self.rows().map(|t| k.weight(u, t)).sum::<f64>();
                        }
                        Ok(())
                    })?
                    .iter()
                    .sum()
                };
                if nf <= tr + 2. {
                    return Err("insufficient AICc degrees of freedom");
                }
                finite(mse.ln() + (nf + tr) / (nf - tr - 2.))
            }
            DensityLs | DensityKl => {
                let ls = matches!(obj, DensityLs);
                let vals = parallel(n, 0., |start, out| {
                    for (block, dest) in out.chunks_mut(16).enumerate() {
                        let mut overlaps = [0.; 16];
                        for lo in (0..n).step_by(256) {
                            for (r, v) in dest.iter_mut().enumerate() {
                                let i = start + 16 * block + r;
                                let u = self.row(i);
                                for j in lo..(lo + 256).min(n) {
                                    let t = self.row(j);
                                    if i != j {
                                        *v += k.weight(u, t)
                                    }
                                    if ls {
                                        overlaps[r] += k.overlap(u, t)
                                    }
                                }
                            }
                        }
                        for (v, c) in dest.iter_mut().zip(overlaps) {
                            let f = *v * k.scale / (nf - 1.);
                            *v = if ls { c / nf - 2. * f } else { -f.ln() }
                        }
                    }
                    Ok(())
                })?;
                finite(vals.iter().sum::<f64>() / nf)
            }
            ConditionalLs(y) | ConditionalKl(y) => {
                if y.n() != n {
                    return Err("response row mismatch");
                }
                let ky = y.smooth(&h[p..])?;
                let ls = matches!(obj, ConditionalLs(_));
                let vals = parallel(n, 0., |start, out| {
                    let mut w = vec![0.; n];
                    for (r, v) in out.iter_mut().enumerate() {
                        let i = start + r;
                        let (mut s, mut d) = (0., 0.);
                        for (j, t) in self.rows().enumerate() {
                            w[j] = if i == j { 0. } else { k.weight(self.row(i), t) };
                            s += w[j];
                            d += w[j] * ky.weight(y.row(i), y.row(j))
                        }
                        let f = d * ky.scale / s;
                        *v = if ls {
                            let mut integral = 0.;
                            for j in 0..n {
                                if w[j] == 0. {
                                    continue;
                                }
                                integral += w[j] * w[j] * ky.overlap(y.row(j), y.row(j));
                                for l in 0..j {
                                    integral += 2. * w[j] * w[l] * ky.overlap(y.row(j), y.row(l))
                                }
                            }
                            integral / s / s - 2. * f
                        } else {
                            -f.ln()
                        }
                    }
                    Ok(())
                })?;
                finite(vals.iter().sum::<f64>() / nf)
            }
        }
    }
    pub fn select(&self, obj: Objective<'_>, search: &Search) -> Result<Optimum> {
        minimize(search, |h| self.score(h, obj))
    }
}

pub struct Search {
    pub bounds: Vec<(f64, f64)>,
    pub starts: usize,
    pub iterations: usize,
    pub tolerance: f64,
}
#[derive(Debug)]
pub struct Optimum {
    pub parameters: Vec<f64>,
    pub value: f64,
    pub converged: bool,
    pub evaluations: usize,
}

pub(crate) struct Random(pub u64);
impl Random {
    pub fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
}

// Bounded Nelder-Mead on a unit hypercube.
pub(crate) fn minimize(s: &Search, f: impl Fn(&[f64]) -> Result<f64>) -> Result<Optimum> {
    let d = s.bounds.len();
    if d == 0
        || s.starts == 0
        || s.iterations == 0
        || !(0. < s.tolerance && s.tolerance < 1.)
        || s.bounds
            .iter()
            .any(|&(a, b)| a >= b || !(b - a).is_finite())
    {
        return Err("invalid search settings");
    }
    let decode = |x: &[f64]| {
        x.iter()
            .zip(&s.bounds)
            .map(|(&t, &(a, b))| (a + t * (b - a)).clamp(a, b))
            .collect::<Vec<_>>()
    };
    let mut calls = 0;
    let mut eval = |x: Vec<f64>| {
        calls += 1;
        (f(&decode(&x)).unwrap_or(f64::INFINITY), x)
    };
    let mut best = Optimum {
        parameters: vec![],
        value: f64::INFINITY,
        converged: false,
        evaluations: 0,
    };
    let mut rng = Random(0);
    for start in 0..s.starts {
        let base: Vec<_> = (0..d)
            .map(|_| if start == 0 { 0.5 } else { rng.unit() })
            .collect();
        let mut simplex = vec![eval(base.clone())];
        for i in 0..d {
            let mut x = base.clone();
            x[i] += if x[i] > 0.8 { -0.15 } else { 0.15 };
            simplex.push(eval(x))
        }
        for it in 0..=s.iterations {
            simplex.sort_by(|a, b| a.0.total_cmp(&b.0));
            let done = simplex.iter().skip(1).all(|(_, x)| {
                x.iter()
                    .zip(&simplex[0].1)
                    .all(|(a, b)| (a - b).abs() < s.tolerance)
            });
            if done || it == s.iterations {
                if simplex[0].0 < best.value {
                    best.value = simplex[0].0;
                    best.parameters = decode(&simplex[0].1);
                    best.converged = done
                }
                break;
            }
            let mut c = vec![0.; d];
            for (_, x) in &simplex[..d] {
                for (a, b) in c.iter_mut().zip(x) {
                    *a += b / d as f64
                }
            }
            let trial = |t: f64| {
                c.iter()
                    .zip(&simplex[d].1)
                    .map(|(&a, &b)| (a + t * (a - b)).clamp(0., 1.))
                    .collect()
            };
            let r = eval(trial(1.));
            if r.0 < simplex[0].0 {
                let e = eval(trial(2.));
                simplex[d] = if e.0 < r.0 { e } else { r }
            } else if r.0 < simplex[d - 1].0 {
                simplex[d] = r
            } else {
                let outside = r.0 < simplex[d].0;
                let a = eval(trial(if outside { 0.5 } else { -0.5 }));
                if a.0 < r.0.min(simplex[d].0) {
                    simplex[d] = a
                } else {
                    let x0 = simplex[0].1.clone();
                    for t in &mut simplex[1..] {
                        *t = eval(t.1.iter().zip(&x0).map(|(x, y)| (x + y) * 0.5).collect())
                    }
                }
            }
        }
    }
    best.evaluations = calls;
    if best.value.is_finite() {
        Ok(best)
    } else {
        Err("no feasible objective evaluation")
    }
}
