use npkernel_core::{Covariance, Data, Fit, Index, Kind, Objective, Search, Table};
use std::{env, error::Error, io};
fn main() -> std::result::Result<(), Box<dyn Error>> {
    let mut args: Vec<_> = env::args().skip(1).collect();
    if args.len() < 3 {
        return Err("usage: npkernel OP TYPES BANDWIDTHS [PARAMS] [--file PATH COLUMNS]".into());
    }
    let kinds = args[1]
        .split(',')
        .map(|s| {
            Ok(match s {
                "c" => Kind::Continuous,
                "o" => Kind::Ordered,
                _ => Kind::Unordered(s.strip_prefix('u').ok_or("use c,o,uN")?.parse()?),
            })
        })
        .collect::<std::result::Result<Vec<_>, Box<dyn Error>>>()?;
    let h = args[2]
        .split(',')
        .map(str::parse)
        .collect::<std::result::Result<Vec<f64>, _>>()?;
    let table = if let Some(i) = args.iter().position(|s| s == "--file") {
        let tail = args.split_off(i);
        if tail.len() != 3 || i < 3 {
            return Err("expected --file PATH col1,col2,...".into());
        }
        Table::read(&tail[1], &tail[2].split(',').collect::<Vec<_>>())?
    } else {
        Table::csv(io::stdin().lock(), &[])?
    };
    if table.dropped > 0 {
        eprintln!("dropped {} incomplete observations", table.dropped)
    }
    let op = args[0].as_str();
    let p = kinds.len();
    let mut columns = table.columns;
    let response = !matches!(op, "density" | "kl" | "density-ls");
    if (op == "partial" && columns.len() < p + 2)
        || (op != "partial" && columns.len() != p + usize::from(response))
    {
        return Err("incorrect selected column count".into());
    }
    let y = if response {
        columns.pop().unwrap()
    } else {
        vec![]
    };
    let mut values = Vec::with_capacity(columns[0].len() * p);
    for i in 0..columns[0].len() {
        values.extend(columns[..p].iter().map(|v| v[i]))
    }
    let x = Data::new(kinds, values)?;
    let arg = |i: usize| args.get(i).map(String::as_str).ok_or("missing parameter");
    if matches!(op, "ichimura" | "klein-spady" | "select") {
        let upper = arg(3)?
            .split(',')
            .map(str::parse)
            .collect::<Result<Vec<f64>, _>>()?;
        if upper.len() != h.len() {
            return Err("bound length mismatch".into());
        }
        let search = Search {
            bounds: h.into_iter().zip(upper).collect(),
            starts: 3,
            iterations: 120,
            tolerance: 1e-6,
        };
        if op == "select" {
            let best = x.select(Objective::Lscv(&y, Fit::Constant), &search)?;
            println!(
                "{}",
                serde_json::json!({"bandwidths":best.parameters,"score":best.value,"converged":best.converged,"evaluations":best.evaluations})
            );
        } else {
            let model = x.index(
                &y,
                if op == "ichimura" {
                    Index::Ichimura
                } else {
                    Index::KleinSpady
                },
                &search,
            )?;
            println!(
                "{}",
                serde_json::json!({"beta":model.beta,"bandwidth":model.bandwidth,"score":model.optimum.value,"converged":model.optimum.converged})
            );
        }
        return Ok(());
    }
    let k = x.smooth(&h)?;
    let param = |i: usize| -> std::result::Result<f64, Box<dyn Error>> {
        Ok(args.get(i).ok_or("missing parameter")?.parse()?)
    };
    if op == "partial" {
        use Covariance::*;
        let ids;
        let method = match arg(3)? {
            "hc0" => Hc0,
            "hc1" => Hc1,
            "hc2" => Hc2,
            "hc3" => Hc3,
            "hac" => Hac(arg(4)?.parse()?),
            "wild" => Wild {
                reps: arg(4)?.parse()?,
                seed: arg(5)?.parse()?,
            },
            name @ ("crv1" | "crv2" | "crv3") => {
                let group = columns.pop().unwrap();
                if group
                    .iter()
                    .any(|v| v.fract() != 0. || v.abs() > 9_007_199_254_740_991.)
                {
                    return Err("expected integer cluster ids".into());
                }
                ids = group.iter().map(|v| *v as i64).collect::<Vec<_>>();
                match name {
                    "crv1" => Crv1(&ids),
                    "crv2" => Crv2(&ids),
                    _ => Crv3(&ids),
                }
            }
            _ => return Err("unknown covariance".into()),
        };
        let regressors = columns[p..].iter().map(Vec::as_slice).collect::<Vec<_>>();
        let result = k.partial_inference(&y, &regressors, Fit::Constant, method)?;
        let se = result.inference.unwrap();
        println!(
            "{}",
            serde_json::json!({"beta":result.beta,"rank":result.rank,"se":se.standard_errors,"covariance":se.covariance,"rss":se.rss,"condition":se.condition_number,"max_leverage":se.leverage.into_iter().fold(0.,f64::max),"n":x.n(),"dropped":table.dropped})
        );
        return Ok(());
    }
    let out = match op {
        "sig" => {
            let test = k.significance(
                &y,
                arg(3)?.parse()?,
                Fit::Constant,
                arg(4)?.parse()?,
                arg(5)?.parse()?,
            )?;
            vec![test.statistic, test.p_value]
        }
        "density-ls" => vec![x.score(&h, Objective::DensityLs)?],
        "conditional-ls" | "conditional-kl" => {
            let t = Data::new(vec![Kind::Continuous], y)?;
            let mut all = h;
            all.push(param(3)?);
            vec![x.score(
                &all,
                if op == "conditional-ls" {
                    Objective::ConditionalLs(&t)
                } else {
                    Objective::ConditionalKl(&t)
                },
            )?]
        }
        "nw" | "loo" => k.regress(&y, &x, Fit::Constant, op == "loo")?,
        "linear" => k.regress(&y, &x, Fit::Linear, false)?,
        "density" => k.density(&x)?,
        "conditional" => {
            let t = Data::new(vec![Kind::Continuous], y)?;
            k.conditional(&t, &[param(3)?], &x, &t)?
        }
        "quantile" => k.quantile(&y, param(3)?, &x, param(4)?)?,
        "ls" => vec![x.score(&h, Objective::Lscv(&y, Fit::Constant))?],
        "aicc" => vec![x.score(&h, Objective::Aicc(&y, Fit::Constant))?],
        "kl" => vec![x.score(&h, Objective::DensityKl)?],
        _ => return Err("unknown estimator".into()),
    };
    for v in out {
        println!("{v}")
    }
    Ok(())
}
