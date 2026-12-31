//! Fixed-bandwidth product kernels for independent observations.
mod cv;
mod models;
pub use cv::*;
pub use models::*;
use std::{f64::consts::TAU, thread};

pub type Result<T> = std::result::Result<T, &'static str>;
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    Continuous,
    Unordered(usize),
    Ordered,
}
use Kind::*;
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Fit {
    Constant,
    Linear,
}
#[derive(Clone, Debug)]
pub struct Data {
    kinds: Vec<Kind>,
    values: Vec<f64>,
}

fn valid(k: Kind, x: f64) -> bool {
    x.is_finite()
        && match k {
            Continuous => true,
            Unordered(c) => c >= 2 && x.fract() == 0. && x >= 0. && x < c as f64,
            Ordered => x.fract() == 0. && x.abs() <= 1e9,
        }
}
fn outcome(y: &[f64], n: usize) -> Result<()> {
    if y.len() != n || y.iter().any(|v| !v.is_finite()) {
        Err("invalid response")
    } else {
        Ok(())
    }
}
fn finite(x: f64) -> Result<f64> {
    if x.is_finite() {
        Ok(x)
    } else {
        Err("undefined estimate or insufficient kernel support")
    }
}
impl Data {
    pub fn new(kinds: Vec<Kind>, values: Vec<f64>) -> Result<Self> {
        if kinds.is_empty()
            || values.is_empty()
            || !values.len().is_multiple_of(kinds.len())
            || !values
                .iter()
                .zip(kinds.iter().cycle())
                .all(|(&v, &k)| valid(k, v))
        {
            return Err("invalid row-major data or category code");
        }
        Ok(Self { kinds, values })
    }
    pub fn n(&self) -> usize {
        self.values.len() / self.kinds.len()
    }
    pub fn row(&self, i: usize) -> &[f64] {
        let p = self.kinds.len();
        &self.values[i * p..][..p]
    }
    fn rows(&self) -> impl Iterator<Item = &[f64]> {
        self.values.chunks_exact(self.kinds.len())
    }
    fn check(&self, q: &Self) -> Result<()> {
        if self.kinds != q.kinds {
            Err("incompatible columns")
        } else {
            Ok(())
        }
    }
    pub fn smooth<'a>(&'a self, h: &[f64]) -> Result<Kernel<'a>> {
        if h.len() != self.kinds.len() {
            return Err("bandwidth dimension mismatch");
        }
        let mut scale = 1.;
        let mut parts = Vec::new();
        let mut continuous = Vec::new();
        for (i, (&k, &b)) in self.kinds.iter().zip(h).enumerate() {
            if !b.is_finite() || b < 0. {
                return Err("invalid bandwidth");
            }
            parts.push(match k {
                Continuous if b > 0. => {
                    scale /= TAU.sqrt() * b;
                    continuous.push(i);
                    Part::G(1. / b)
                }
                Unordered(c) if b <= 1. - 1. / c as f64 => Part::A(1. - b, b / (c - 1) as f64),
                Ordered if b < 1. => {
                    scale *= 1. - b;
                    Part::W(b)
                }
                _ => return Err("bandwidth outside kernel domain"),
            })
        }
        Ok(Kernel {
            x: self,
            h: h.to_vec(),
            parts,
            scale,
            continuous,
        })
    }
}
#[derive(Clone, Copy)]
enum Part {
    G(f64),
    A(f64, f64),
    W(f64),
}
use Part::*;
pub struct Kernel<'a> {
    x: &'a Data,
    h: Vec<f64>,
    parts: Vec<Part>,
    scale: f64,
    continuous: Vec<usize>,
}

fn parallel<T: Send + Clone>(
    n: usize,
    initial: T,
    f: impl Fn(usize, &mut [T]) -> Result<()> + Sync,
) -> Result<Vec<T>> {
    let mut out = vec![initial; n];
    let threads = thread::available_parallelism()
        .map_or(1, usize::from)
        .min(n.div_ceil(64));
    if threads == 1 {
        f(0, &mut out)?
    } else {
        let size = n.div_ceil(threads);
        thread::scope(|s| {
            let jobs: Vec<_> = out
                .chunks_mut(size)
                .enumerate()
                .map(|(i, chunk)| {
                    s.spawn({
                        let f = &f;
                        move || f(i * size, chunk)
                    })
                })
                .collect();
            for j in jobs {
                j.join().unwrap()?
            }
            Ok(())
        })?;
    }
    Ok(out)
}

// Cholesky in the lower triangle, followed by two triangular solves.
fn solve(a: &mut [f64], b: &mut [f64]) -> Result<()> {
    let p = b.len();
    for i in 0..p {
        for j in 0..=i {
            let mut d = a[i * p + j];
            for k in 0..j {
                d -= a[i * p + k] * a[j * p + k]
            }
            if i == j {
                if d <= a[i * p + i] * f64::EPSILON * p as f64 || !d.is_finite() {
                    return Err("rank deficient weighted design");
                }
                a[i * p + i] = d.sqrt()
            } else {
                a[i * p + j] = d / a[j * p + j];
                b[i] -= a[i * p + j] * b[j]
            }
        }
        b[i] /= a[i * p + i]
    }
    for i in (0..p).rev() {
        for j in i + 1..p {
            b[i] -= a[j * p + i] * b[j]
        }
        b[i] = finite(b[i] / a[i * p + i])?
    }
    Ok(())
}
impl Kernel<'_> {
    #[inline(always)]
    fn weight(&self, a: &[f64], b: &[f64]) -> f64 {
        let (mut ss, mut w) = (0., 1.);
        for ((&k, &x), &y) in self.parts.iter().zip(a).zip(b) {
            match k {
                G(s) => {
                    let z = (x - y) * s;
                    ss += z * z
                }
                A(eq, ne) => w *= if x == y { eq } else { ne },
                W(l) => {
                    if x != y {
                        w *= 0.5 * l.powi((x - y).abs() as i32)
                    }
                }
            }
        }
        w * (-0.5_f64 * ss).exp()
    }
    pub fn density(&self, q: &Data) -> Result<Vec<f64>> {
        self.x.check(q)?;
        parallel(q.n(), 0., |start, out| {
            for (i, v) in out.iter_mut().enumerate() {
                let a = q.row(start + i);
                *v = finite(
                    self.x.rows().map(|b| self.weight(a, b)).sum::<f64>() * self.scale
                        / self.x.n() as f64,
                )?
            }
            Ok(())
        })
    }
    pub fn regress(&self, y: &[f64], q: &Data, fit: Fit, loo: bool) -> Result<Vec<f64>> {
        self.predict(y, q, fit, loo, None)
    }
    fn predict(
        &self,
        y: &[f64],
        q: &Data,
        fit: Fit,
        loo: bool,
        derivative: Option<usize>,
    ) -> Result<Vec<f64>> {
        outcome(y, self.x.n())?;
        self.x.check(q)?;
        if loo && !std::ptr::eq(q, self.x) {
            return Err("leave-one-out requires training data as query");
        }
        let p = 1 + self.continuous.len();
        parallel(q.n(), 0., |start, out| {
            if fit == Fit::Constant && derivative.is_none() {
                return self.nw(y, q, start, out, loo);
            }
            let mut a = vec![0.; p * p];
            let mut b = vec![0.; p];
            let mut z = vec![1.; p];
            for (i, v) in out.iter_mut().enumerate() {
                let r = start + i;
                let u = q.row(r);
                a.fill(0.);
                b.fill(0.);
                let (mut sw, mut sy, mut sd, mut sdy) = (0., 0., 0., 0.);
                for (j, t) in self.x.rows().enumerate() {
                    if loo && j == r {
                        continue;
                    }
                    let w = self.weight(u, t);
                    if fit == Fit::Constant {
                        let k = derivative.unwrap();
                        let d = (t[k] - u[k]) / self.h[k].powi(2);
                        sw += w;
                        sy += w * y[j];
                        sd += w * d;
                        sdy += w * d * y[j];
                    } else {
                        for (l, &k) in self.continuous.iter().enumerate() {
                            z[l + 1] = (t[k] - u[k]) / self.h[k]
                        }
                        for l in 0..p {
                            let wz = w * z[l];
                            b[l] += wz * y[j];
                            for m in 0..=l {
                                a[l * p + m] += wz * z[m]
                            }
                        }
                    }
                }
                *v = if fit == Fit::Constant {
                    finite((sdy - sy / sw * sd) / sw)?
                } else {
                    solve(&mut a, &mut b)?;
                    if let Some(k) = derivative {
                        finite(
                            b[1 + self.continuous.iter().position(|&j| j == k).unwrap()]
                                / self.h[k],
                        )?
                    } else {
                        b[0]
                    }
                }
            }
            Ok(())
        })
    }
    fn nw(&self, y: &[f64], q: &Data, start: usize, out: &mut [f64], loo: bool) -> Result<()> {
        if let [G(scale), A(eq, ne), W(l)] = self.parts[..] {
            let mut table = [1.; 64];
            for (d, v) in table.iter_mut().enumerate().skip(1) {
                *v = 0.5 * l.powi(d as i32)
            }
            return self.blocked(y, q, start, out, loo, |a, b| {
                let z = (a[0] - b[0]) * scale;
                let d = (a[2] - b[2]).abs() as usize;
                let ord = if d < table.len() {
                    table[d]
                } else {
                    0.5 * l.powi(d as i32)
                };
                let cat = if a[1] == b[1] { eq } else { ne };
                cat * ord * (-0.5 * z * z).exp()
            });
        }
        self.blocked(y, q, start, out, loo, |a, b| self.weight(a, b))
    }
    fn blocked(
        &self,
        y: &[f64],
        q: &Data,
        start: usize,
        out: &mut [f64],
        loo: bool,
        weight: impl Fn(&[f64], &[f64]) -> f64,
    ) -> Result<()> {
        const TILE: usize = 16;
        for (block, dest) in out.chunks_mut(TILE).enumerate() {
            let base = start + block * TILE;
            let mut den = [0.; TILE];
            for lo in (0..y.len()).step_by(256) {
                let hi = (lo + 256).min(y.len());
                for (i, v) in dest.iter_mut().enumerate() {
                    let r = base + i;
                    let u = q.row(r);
                    let (mut sw, mut sy) = (den[i], *v);
                    for (j, &val) in y.iter().enumerate().take(hi).skip(lo) {
                        if loo && j == r {
                            continue;
                        }
                        let w = weight(u, self.x.row(j));
                        sw += w;
                        sy += w * val
                    }
                    den[i] = sw;
                    *v = sy
                }
            }
            for (v, d) in dest.iter_mut().zip(den) {
                *v = finite(*v / d)?
            }
        }
        Ok(())
    }
    pub fn conditional(&self, y: &Data, hy: &[f64], q: &Data, at: &Data) -> Result<Vec<f64>> {
        self.x.check(q)?;
        y.check(at)?;
        if y.n() != self.x.n() || q.n() != at.n() {
            return Err("unaligned response rows");
        }
        let ky = y.smooth(hy)?;
        parallel(q.n(), 0., |start, out| {
            for (i, v) in out.iter_mut().enumerate() {
                let r = start + i;
                let (mut sw, mut s) = (0., 0.);
                for (j, t) in self.x.rows().enumerate() {
                    let w = self.weight(q.row(r), t);
                    sw += w;
                    s += w * ky.weight(at.row(r), y.row(j))
                }
                *v = finite(s * ky.scale / sw)?
            }
            Ok(())
        })
    }
    /// Invert a conditional Gaussian mixture CDF at an interior probability.
    pub fn quantile(&self, y: &[f64], hy: f64, q: &Data, tau: f64) -> Result<Vec<f64>> {
        self.x.check(q)?;
        outcome(y, self.x.n())?;
        if !(tau > 0. && tau < 1. && hy > 0. && hy.is_finite()) {
            return Err("invalid probability or response bandwidth");
        }
        let min = y.iter().copied().fold(f64::INFINITY, f64::min);
        let max = y.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        parallel(q.n(), 0., |start, out| {
            let mut w = vec![0.; y.len()];
            for (i, v) in out.iter_mut().enumerate() {
                for (d, t) in w.iter_mut().zip(self.x.rows()) {
                    *d = self.weight(q.row(start + i), t)
                }
                let sum = w.iter().sum::<f64>();
                if sum == 0. {
                    return Err("empty conditional support");
                }
                let (mut l, mut h) = (min - 40. * hy, max + 40. * hy);
                let sign = if tau > 0.5 { -1. } else { 1. };
                let target = tau.min(1. - tau) * sum;
                for _ in 0..100 {
                    let m = 0.5 * l + 0.5 * h;
                    if m == l || m == h {
                        break;
                    }
                    let prob = w
                        .iter()
                        .zip(y)
                        .map(|(&a, &b)| {
                            // SAFETY: libm erfc has no pointer arguments or domain preconditions.
                            a * 0.5
                                * unsafe { erfc(sign * (b - m) / hy / std::f64::consts::SQRT_2) }
                        })
                        .sum::<f64>();
                    if sign * (prob - target) < 0. {
                        l = m
                    } else {
                        h = m
                    }
                }
                *v = finite(0.5 * l + 0.5 * h)?
            }
            Ok(())
        })
    }
}
#[link(name = "m")]
unsafe extern "C" {
    fn erfc(x: f64) -> f64;
}
