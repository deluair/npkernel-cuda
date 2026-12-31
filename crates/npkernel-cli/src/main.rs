use npkernel_core::{Data, Fit, Kind, Objective};
use std::{
    env,
    error::Error,
    io::{self, BufRead},
};
fn main() -> std::result::Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args().skip(1).collect();
    if args.len() < 3 {
        return Err("usage: npkernel nw|loo|linear|density|conditional|quantile|ls|aicc|kl TYPES BANDWIDTHS [hy] [tau] < rows.csv".into());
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
    let mut values = vec![];
    let mut y = vec![];
    let op = args[0].as_str();
    let response = !matches!(op, "density" | "kl");
    for line in io::stdin().lock().lines() {
        let row = line?
            .split(',')
            .map(|s| s.trim().parse())
            .collect::<std::result::Result<Vec<f64>, _>>()?;
        if row.len() != kinds.len() + usize::from(response) {
            return Err("incorrect CSV width".into());
        }
        values.extend_from_slice(&row[..kinds.len()]);
        if response {
            y.push(row[kinds.len()])
        }
    }
    let x = Data::new(kinds, values)?;
    let k = x.smooth(&h)?;
    let param = |i: usize| -> std::result::Result<f64, Box<dyn Error>> {
        Ok(args.get(i).ok_or("missing parameter")?.parse()?)
    };
    let out = match op {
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
