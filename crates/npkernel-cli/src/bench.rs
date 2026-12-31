use npkernel_core::{Data, Fit, Kind::*};
use std::{
    hint::black_box,
    io::{self, BufRead},
    time::Instant,
};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let n: usize = args[0].parse()?;
    let m: usize = args[1].parse()?;
    let kinds = vec![Continuous, Unordered(args[3].parse()?), Ordered];
    let mut x = Vec::new();
    let mut y = Vec::new();
    for line in io::stdin().lock().lines() {
        let row = line?
            .split_whitespace()
            .map(str::parse::<f64>)
            .collect::<Result<Vec<_>, _>>()?;
        assert_eq!(row.len(), 4);
        x.extend_from_slice(&row[..3]);
        y.push(row[3]);
    }
    assert_eq!(y.len(), n + m);
    let query = if m == 0 {
        None
    } else {
        Some(Data::new(kinds.clone(), x.split_off(3 * n))?)
    };
    let data = Data::new(kinds, x)?;
    let kernel = data.smooth(&[args[2].parse()?, 0.25, 0.5])?;
    for run in 0..8 {
        let start = Instant::now();
        let out = black_box(kernel.regress(
            &y[..n],
            query.as_ref().unwrap_or(&data),
            Fit::Constant,
            m == 0,
        )?);
        let elapsed = start.elapsed().as_secs_f64();
        if run > 0 {
            println!("{elapsed}")
        }
        if run == 7 {
            for v in out {
                println!("{v}")
            }
        }
    }
    Ok(())
}
