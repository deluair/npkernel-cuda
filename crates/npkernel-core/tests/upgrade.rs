use npkernel_core::{Covariance::*, Data, Fit::*, Kind::*, Objective::*, Table};

fn near(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-10, "{a} != {b}")
}

#[test]
fn named_complete_cases() {
    let data = b"unused,y,x\n\"a,b\",2,1\n1,NaN,5\n2,,4\nNA,4,3\n";
    let a = Table::csv(&data[..], &["x", "y"]).unwrap();
    let b = Table::json(
        br#"[{"x":1,"y":2},{"x":5,"y":null},{"x":4},{"x":"3","y":4}]"#.as_slice(),
        &["x", "y"],
    )
    .unwrap();
    assert_eq!(a.columns, b.columns);
    assert_eq!((a.dropped, b.dropped), (2, 2));
    assert!(Table::csv(&data[..], &["foo"]).is_err());
    assert!(Table::csv("x,x\n1,2".as_bytes(), &["x"]).is_err());
    assert!(Table::csv("1,inf".as_bytes(), &[]).is_err());
    assert!(Table::json(br#"[{"x":"oops"}]"#.as_slice(), &["x"]).is_err());
    let ff = Table::read("../../data/ff49_daily_2000_2026.csv.gz", &["date", "Banks"]).unwrap();
    assert_eq!(ff.columns[1].len(), 6748);
    near(ff.columns[1][0], -0.0457);
}

#[test]
fn tails_and_disconnected_support() {
    let x = Data::new(vec![Continuous], vec![0., 1.]).unwrap();
    let k = x.smooth(&[0.001]).unwrap();
    assert_eq!(
        k.regress(&[1., 3.], &x, Constant, true).unwrap(),
        vec![3., 1.]
    );
    near(
        x.score(&[0.001], DensityKl).unwrap(),
        500000. + (0.001 * (2. * std::f64::consts::PI).sqrt()).ln(),
    );
    near(
        x.score(&[0.001, 0.001], ConditionalKl(&x)).unwrap(),
        x.score(&[0.001], DensityKl).unwrap(),
    );
    let q = Data::new(vec![Continuous], vec![2.]).unwrap();
    near(k.quantile(&[1., 3.], 0.1, &q, 0.5).unwrap()[0], 3.);
    let d = Data::new(vec![Unordered(2)], vec![0., 1.]).unwrap();
    assert!(d.score(&[0.], DensityKl).is_err());
    assert!(
        d.smooth(&[0.])
            .unwrap()
            .regress(&[1., 3.], &d, Constant, true)
            .is_err()
    );
}

#[test]
fn aliases_and_cluster_edges() {
    let v = [1., 2., 3., 4., 5., 6.];
    let y = [1., 4., 2., 7., 2., 8.];
    let x = Data::new(
        vec![Continuous, Continuous],
        v.iter().flat_map(|&a| [a, 2. * a]).collect(),
    )
    .unwrap();
    let k = x.smooth(&[3., 3.]).unwrap();
    for (m, t) in k.local_diagnostics(&v).unwrap().iter().zip(v) {
        assert_eq!(m.rank, 2);
        near(m.estimate, t);
        assert!((0.0..1.).contains(&m.leverage));
    }
    let model = k.partial(&y, &[&v, &v], Constant).unwrap();
    assert_eq!(model.rank, 1);
    near(model.beta[0], model.beta[1]);
    near(
        model.beta.iter().sum(),
        k.partial(&y, &[&v], Constant).unwrap().beta[0],
    );
    assert!(k.partial_inference(&y, &[&v, &v], Constant, Hc0).is_err());
    let run = |method| {
        k.partial_inference(&y, &[&v], Constant, method)
            .map(|r| r.inference.unwrap().standard_errors[0])
    };
    let ids = [1, 2, 3, 4, 5, 6];
    near(run(Crv1(&ids)).unwrap(), run(Hc1).unwrap());
    near(run(Crv2(&ids)).unwrap(), run(Hc2).unwrap());
    near(
        run(Crv3(&ids)).unwrap(),
        (5.0_f64 / 6.).sqrt() * run(Hc3).unwrap(),
    );
    near(run(Hac(0)).unwrap(), run(Hc0).unwrap());
    assert!(run(Crv2(&[1; 6])).is_err());
    assert!(run(Crv1(&[1])).is_err());
    assert!(run(Hac(6)).is_err());
    assert!(run(Wild { reps: 1, seed: 1 }).is_err());
    let wild = Wild {
        reps: 199,
        seed: 12,
    };
    assert_eq!(run(wild), run(wild));
    assert!(run(wild).unwrap() > 0.);
}

#[test]
fn grid_matches_uncompressed_for_ties_and_boundaries() {
    let t = Table::read(
        "../../data/sipp1991_401k.csv",
        &["age", "e401", "educ", "p401"],
    )
    .unwrap();
    let design = |offset: f64| {
        Data::new(
            vec![Continuous, Unordered(2), Ordered],
            (6000..6600)
                .flat_map(|i| [t.columns[0][i] + offset, t.columns[1][i], t.columns[2][i]])
                .collect(),
        )
        .unwrap()
    };
    let a = design(0.);
    let b = design(0.25);
    for h in [[4., 0.25, 0.5], [0.1, 0.5, 0.9], [10., 0., 0.9]] {
        let objective = Aicc(&t.columns[3][6000..6600], Constant);
        near(
            a.score(&h, objective).unwrap(),
            b.score(&h, objective).unwrap(),
        );
        for loo in [true, false] {
            let run = |x: &Data| {
                x.smooth(&h)
                    .unwrap()
                    .regress(&t.columns[3][6000..6600], x, Constant, loo)
                    .unwrap()
            };
            for (v, w) in run(&a).into_iter().zip(run(&b)) {
                near(v, w)
            }
        }
    }
}

#[test]
#[cfg(any(feature = "cuda", feature = "cv-host-test"))]
fn tiled_cv_on_partial_last_block() {
    let t = Table::read(
        "../../data/sipp1991_401k.csv",
        &["age", "e401", "educ", "p401"],
    )
    .unwrap();
    let x = Data::new(
        vec![Continuous, Unordered(2), Ordered],
        (6150..6323)
            .flat_map(|i| [t.columns[0][i], t.columns[1][i], t.columns[2][i]])
            .collect(),
    )
    .unwrap();
    let y = &t.columns[3][6150..6323];
    let h = [5., 0.2, 0.5];
    for obj in [Lscv(y, Constant), Aicc(y, Constant), DensityLs, DensityKl] {
        near(x.score_cuda(&h, obj).unwrap(), x.score(&h, obj).unwrap());
    }
    assert!(x.score_cuda(&h, Lscv(y, Linear)).is_err());
}
