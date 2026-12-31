// ggplot2 diamonds rows 1–8, retained as a small regression fixture.
use npkernel_core::{Data, Fit, Index, Kind::*, Objective::*, Search};
const CARAT: [f64; 8] = [0.23, 0.21, 0.23, 0.29, 0.31, 0.24, 0.24, 0.26];
const PRICE: [f64; 8] = [326., 326., 327., 334., 335., 336., 336., 337.];
const DEPTH: [f64; 8] = [61.5, 59.8, 56.9, 62.4, 63.3, 62.8, 62.3, 61.9];
const COLOR: [f64; 8] = [1., 1., 1., 5., 6., 6., 5., 4.];
fn close(x: f64, y: f64) {
    assert!((x - y).abs() < 1e-8, "{x} vs {y}")
}
fn search() -> Search {
    Search {
        bounds: vec![(0.01, 0.2)],
        starts: 3,
        iterations: 100,
        tolerance: 1e-7,
    }
}

#[test]
fn ordered_convolution_and_conditional_scores() {
    let x = Data::new(vec![Ordered], COLOR.to_vec()).unwrap();
    let k = x.smooth(&[0.5]).unwrap();
    let grid = Data::new(vec![Ordered], (-100..=100).map(f64::from).collect()).unwrap();
    let pdf = k.density(&grid).unwrap();
    close(pdf.iter().sum(), 1.);
    let l: f64 = pdf.iter().map(|v| v * v).sum();
    let f: Vec<_> = k
        .density(&x)
        .unwrap()
        .iter()
        .map(|v| (8. * v - 0.5) / 7.)
        .collect();
    close(
        x.score(&[0.5], DensityLs).unwrap(),
        l - 2. * f.iter().sum::<f64>() / 8.,
    );
    let z = Data::new(vec![Continuous], CARAT.to_vec()).unwrap();
    let mut ls = 0.;
    let mut kl = 0.;
    for i in 0..8 {
        let omit = |mut v: Vec<f64>, kind| {
            v.remove(i);
            Data::new(vec![kind], v).unwrap()
        };
        let a = omit(CARAT.to_vec(), Continuous);
        let b = omit(COLOR.to_vec(), Ordered);
        let q = Data::new(vec![Continuous], vec![CARAT[i]; grid.n()]).unwrap();
        let p = a
            .smooth(&[0.05])
            .unwrap()
            .conditional(&b, &[0.5], &q, &grid)
            .unwrap();
        let at = p[100 + COLOR[i] as usize];
        ls += p.iter().map(|v| v * v).sum::<f64>() - 2. * at;
        kl -= at.ln()
    }
    close(z.score(&[0.05, 0.5], ConditionalLs(&x)).unwrap(), ls / 8.);
    close(z.score(&[0.05, 0.5], ConditionalKl(&x)).unwrap(), kl / 8.);
}
#[test]
fn robinson_gradient_and_bootstrap() {
    let x = Data::new(vec![Continuous], CARAT.to_vec()).unwrap();
    let k = x.smooth(&[0.05]).unwrap();
    let fit = k.partial(&PRICE, &[&DEPTH], Fit::Constant).unwrap();
    let mut num = 0.;
    let mut den = 0.;
    for (i, &u) in CARAT.iter().enumerate() {
        let mut s = 0.;
        let mut p = 0.;
        let mut d = 0.;
        for (j, &v) in CARAT.iter().enumerate() {
            if j != i {
                let w = (-200. * (u - v).powi(2)).exp();
                s += w;
                p += w * PRICE[j];
                d += w * DEPTH[j]
            }
        }
        num += (DEPTH[i] - d / s) * (PRICE[i] - p / s);
        den += (DEPTH[i] - d / s).powi(2)
    }
    close(fit.beta[0], num / den);
    let test = k.significance(&PRICE, 0, Fit::Constant, 19, 42).unwrap();
    assert_eq!(
        test,
        k.significance(&PRICE, 0, Fit::Constant, 19, 42).unwrap()
    );
    let shift = |sign: f64| {
        let q = Data::new(
            vec![Continuous],
            CARAT.iter().map(|v| v + sign * 1e-6).collect(),
        )
        .unwrap();
        k.regress(&PRICE, &q, Fit::Constant, false).unwrap()
    };
    let fd = shift(1.)
        .iter()
        .zip(shift(-1.))
        .map(|(a, b)| ((a - b) / 2e-6).powi(2))
        .sum::<f64>()
        / 8.;
    assert!((fd / test.statistic - 1.).abs() < 1e-7);
    let c = Data::new(vec![Ordered], COLOR.to_vec()).unwrap();
    let t = c
        .smooth(&[0.5])
        .unwrap()
        .significance(&PRICE, 0, Fit::Constant, 19, 42)
        .unwrap();
    assert!((0.05..=1.).contains(&t.p_value));
}
#[test]
fn search_and_indices() {
    let x = Data::new(vec![Continuous], CARAT.to_vec()).unwrap();
    let obj = Lscv(&PRICE, Fit::Constant);
    let best = x.select(obj, &search()).unwrap();
    assert!(best.converged);
    assert!(best.value <= x.score(&[0.105], obj).unwrap());
    let ic = x.index(&PRICE, Index::Ichimura, &search()).unwrap();
    close(ic.optimum.value, best.value);
    let z = Data::new(
        vec![Continuous, Continuous],
        CARAT.iter().zip(DEPTH).flat_map(|(&v, d)| [v, d]).collect(),
    )
    .unwrap();
    let binary = PRICE.map(|v| f64::from(v > 334.));
    let s = Search {
        bounds: vec![(-0.1, 0.1), (0.01, 0.2)],
        ..search()
    };
    let ks = z.index(&binary, Index::KleinSpady, &s).unwrap();
    let mut loss = 0.;
    for (i, &yi) in binary.iter().enumerate() {
        let mut a = 0.;
        let mut b = 0.;
        for (j, &yj) in binary.iter().enumerate() {
            if j != i {
                let d = CARAT[i] - CARAT[j] + ks.beta[1] * (DEPTH[i] - DEPTH[j]);
                let w = (-0.5 * (d / ks.bandwidth).powi(2)).exp();
                a += w * f64::from(yi == yj);
                b += w
            }
        }
        loss -= (a / b).clamp(1e-12, 1. - 1e-12).ln()
    }
    close(loss / 8., ks.optimum.value);
}
#[test]
fn reject_invalid_samples_and_singular_fits() {
    assert!(Data::new(vec![Unordered(5)], COLOR.to_vec()).is_err());
    let x = Data::new(vec![Continuous], CARAT[..2].to_vec()).unwrap();
    assert!(x.smooth(&[0.]).is_err());
    assert!(
        x.smooth(&[0.05])
            .unwrap()
            .regress(&PRICE[..2], &x, Fit::Linear, true)
            .is_err()
    );
}

#[test]
fn local_linear_hat_matrix_and_quantile_tails() {
    let x = Data::new(vec![Continuous], CARAT.to_vec()).unwrap();
    let k = x.smooth(&[0.05]).unwrap();
    let m = k.regress(&PRICE, &x, Fit::Linear, false).unwrap();
    let loo = k.regress(&PRICE, &x, Fit::Linear, true).unwrap();
    let mut trace = 0.;
    let mut mse = 0.;
    for i in 0..8 {
        let (mut s0, mut s1, mut s2) = (0., 0., 0.);
        for v in CARAT {
            let d = v - CARAT[i];
            let w = (-200. * d * d).exp();
            s0 += w;
            s1 += w * d;
            s2 += w * d * d
        }
        let leverage = s2 / (s0 * s2 - s1 * s1);
        trace += leverage;
        close(loo[i], (m[i] - leverage * PRICE[i]) / (1. - leverage));
        mse += (PRICE[i] - m[i]).powi(2) / 8.;
    }
    close(
        x.score(&[0.05], Aicc(&PRICE, Fit::Linear)).unwrap(),
        mse.ln() + (8. + trace) / (6. - trace),
    );
    let lo = k.quantile(&PRICE, 1., &x, 0.01).unwrap();
    let hi = k.quantile(&PRICE, 1., &x, 0.99).unwrap();
    assert!(lo.iter().zip(hi).all(|(&a, b)| a < b));
}
