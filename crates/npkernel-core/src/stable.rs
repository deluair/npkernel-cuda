use super::*;
impl Kernel<'_> {
    pub(super) fn log_weight(&self, u: &[f64], t: &[f64]) -> f64 {
        self.parts
            .iter()
            .zip(u)
            .zip(t)
            .map(|((&part, &a), &b)| match part {
                G(s) => -0.5 * ((a - b) * s).powi(2),
                A(eq, ne) => if a == b { eq } else { ne }.ln(),
                W(l) => {
                    if a == b {
                        0.
                    } else {
                        (a - b).abs() * l.ln() - std::f64::consts::LN_2
                    }
                }
            })
            .sum()
    }
    pub(super) fn log_scale(&self) -> f64 {
        self.parts
            .iter()
            .map(|&p| match p {
                G(s) => s.ln() - 0.5 * TAU.ln(),
                W(l) => (-l).ln_1p(),
                A(..) => 0.,
            })
            .sum()
    }
    pub(super) fn normal_weights(
        &self,
        u: &[f64],
        skip: Option<usize>,
        w: &mut [f64],
    ) -> Result<()> {
        for (j, t) in self.x.rows().enumerate() {
            w[j] = if Some(j) == skip {
                0.
            } else {
                self.weight(u, t)
            };
        }
        let mut total = w.iter().sum::<f64>();
        if total < f64::MIN_POSITIVE {
            for (j, t) in self.x.rows().enumerate() {
                w[j] = if Some(j) == skip {
                    f64::NEG_INFINITY
                } else {
                    self.log_weight(u, t)
                };
            }
            let peak = finite(w.iter().copied().fold(f64::NEG_INFINITY, f64::max))?;
            for v in w.iter_mut() {
                *v = (*v - peak).exp()
            }
            total = w.iter().sum();
        }
        for v in w {
            *v /= total
        }
        Ok(())
    }
    pub(super) fn stable_mean(&self, u: &[f64], y: &[f64], skip: Option<usize>) -> Result<f64> {
        // Two passes only on the underflow or self-cancellation fallback.
        let pairs = || {
            self.x
                .rows()
                .enumerate()
                .filter(|(i, _)| Some(*i) != skip)
                .map(|(i, t)| (self.log_weight(u, t), y[i]))
        };
        let peak = finite(pairs().map(|(v, _)| v).fold(f64::NEG_INFINITY, f64::max))?;
        let (mut den, mut num) = (0., 0.);
        for (a, b) in pairs() {
            let w = (a - peak).exp();
            den += w;
            num += w * b;
        }
        finite(num / den)
    }
}
pub(super) fn log_sum(values: impl Iterator<Item = f64>) -> Result<f64> {
    let (mut peak, mut sum) = (f64::NEG_INFINITY, 0.);
    for x in values {
        if x > peak {
            sum = sum * (peak - x).exp() + 1.;
            peak = x
        } else if x.is_finite() {
            sum += (x - peak).exp()
        }
    }
    finite(peak + sum.ln())
}
