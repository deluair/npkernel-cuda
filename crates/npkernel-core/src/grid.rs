//! Exact sufficient statistics on a bounded integer lattice. No rounding or binning.
use super::*;

#[derive(Default)]
struct Cells {
    x: Vec<i32>,
    rank: Vec<i32>,
    count: Vec<f64>,
    sum: Vec<f64>,
}

impl Cells {
    fn add(&mut self, x: i32, rank: i32, n: f64, sum: f64) {
        self.x.push(x);
        self.rank.push(rank);
        self.count.push(n);
        self.sum.push(sum);
    }
    #[inline]
    fn accumulate(&self, query: &[f64], gaussian: &[f64], ordered: &[f64]) -> (f64, f64) {
        let x = query[0] as i32;
        let rank = query[2] as i32;
        let mut den = [0.; 4];
        let mut num = [0.; 4];
        for start in (0..self.x.len()).step_by(256) {
            for i in start..(start + 256).min(self.x.len()) {
                let w = gaussian[x.abs_diff(self.x[i]) as usize]
                    * ordered[rank.abs_diff(self.rank[i]) as usize];
                den[i % 4] += w * self.count[i];
                num[i % 4] += w * self.sum[i];
            }
        }
        (den.iter().sum(), num.iter().sum())
    }
}

impl Kernel<'_> {
    pub(super) fn grid<T: Default + Send + Clone>(
        &self,
        y: &[f64],
        q: &Data,
        loo: bool,
        emit: impl Fn(f64, f64) -> T + Sync,
    ) -> Option<Result<Vec<T>>> {
        let [G(s), A(eq, ne), W(l)] = self.parts[..] else {
            return None;
        };
        let Unordered(c) = self.x.kinds[1] else {
            return None;
        };
        if y.len() < 512 || q.n() < 32 || c > 1024 {
            return None;
        }
        let (a, b, d, e) = self.x.lattice?;
        let (f, g, i, j) = q.lattice?;
        let (xmin, xmax, rmin, rmax) = (a.min(f), b.max(g), d.min(i), e.max(j));
        let nx = (xmax - xmin + 1) as usize;
        let nr = (rmax - rmin + 1) as usize;
        let size = nx.checked_mul(nr)?;
        if size.checked_mul(c + 1)? > 2_000_000 {
            return None;
        }
        let pos = |u: &[f64]| (u[0] as i32 - xmin) as usize + nx * (u[2] as i32 - rmin) as usize;
        // Accumulate category totals in one pass. Compact groups in parallel.
        let mut storage = vec![0.; 2 * size * (c + 1)];
        let bins = storage.as_chunks_mut::<2>().0;
        for (u, &v) in self.x.values.as_chunks::<3>().0.iter().zip(y) {
            let i = pos(u);
            for j in [i, i + size * (u[1] as usize + 1)] {
                bins[j][0] += 1.;
                bins[j][1] += v;
            }
        }
        let compact = |b: &[[f64; 2]]| {
            let mut group = Cells::default();
            for (i, &[n, sum]) in b.iter().enumerate() {
                if n > 0. {
                    group.add(xmin + (i % nx) as i32, rmin + (i / nx) as i32, n, sum)
                }
            }
            group
        };
        let mut cells: Vec<Cells> = (0..=c).map(|_| Cells::default()).collect();
        let groups = if bins.len() > 100_000 {
            (c + 1).div_ceil(thread::available_parallelism().map_or(1, usize::from))
        } else {
            c + 1
        };
        thread::scope(|scope| {
            for (dest, b) in cells.chunks_mut(groups).zip(bins.chunks(size * groups)) {
                scope.spawn(move || {
                    for (cell, bin) in dest.iter_mut().zip(b.chunks_exact(size)) {
                        *cell = compact(bin);
                    }
                });
            }
        });
        let gaussian: Vec<_> = (0..nx)
            .map(|d| (-0.5 * (d as f64 * s).powi(2)).exp())
            .collect();
        let ordered: Vec<_> = (0..nr)
            .map(|d| if d == 0 { 1. } else { 0.5 * l.powi(d as i32) })
            .collect();
        let evaluate = |u: &[f64]| {
            let (a, b) = cells[0].accumulate(u, &gaussian, &ordered);
            let (d, e) = cells[1 + u[1] as usize].accumulate(u, &gaussian, &ordered);
            (ne * a + (eq - ne) * d, ne * b + (eq - ne) * e)
        };
        // LOO differs inside a repeated cell only by the omitted response.
        let cache = if std::ptr::eq(q, self.x) && size * c < y.len() {
            let table = parallel(size * c, (0., 0.), |start, out| {
                for (i, v) in out.iter_mut().enumerate() {
                    let j = i + start;
                    if bins[size + j][0] > 0. {
                        *v = evaluate(&[
                            (xmin + (j % nx) as i32) as f64,
                            (j / size) as f64,
                            (rmin + (j % size / nx) as i32) as f64,
                        ]);
                    }
                }
                Ok(())
            });
            match table {
                Ok(t) => Some(t),
                Err(e) => return Some(Err(e)),
            }
        } else {
            None
        };
        Some(parallel(q.n(), T::default(), |start, out| {
            for (i, v) in out.iter_mut().enumerate() {
                let j = start + i;
                let u = q.row(j);
                let (mut den, mut num) = if let Some(t) = &cache {
                    t[pos(u) + size * u[1] as usize]
                } else {
                    evaluate(u)
                };
                if loo {
                    den -= eq;
                    num -= eq * y[j]
                }
                // Recompute directly when subtracting self would lose support.
                let estimate = if den < 1e-5
                    || !num.is_finite()
                    || (loo && num.abs() < 1e-7 * (eq * y[j]).abs())
                {
                    self.stable_mean(u, y, loo.then_some(j))?
                } else {
                    finite(num / den)?
                };
                *v = emit(estimate, if loo || den == 0. { 0. } else { eq / den });
            }
            Ok(())
        }))
    }
}
