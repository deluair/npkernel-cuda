use npkernel_core::{Data, Fit, Kind::*};
use std::{
    hint::black_box,
    io::{self, BufRead},
    time::Instant,
};
fn main() {
    let mut x = Vec::new();
    let mut y = Vec::new();
    for line in io::stdin().lock().lines() {
        let line = line.unwrap();
        let mut row = line.split_whitespace().map(|s| s.parse::<f64>().unwrap());
        x.extend(row.by_ref().take(3));
        y.push(row.next().unwrap());
    }
    let data = Data::new(vec![Continuous, Unordered(5), Ordered], x).unwrap();
    let kernel = data.smooth(&[0.125, 0.25, 0.5]).unwrap();
    for run in 0..8 {
        let start = Instant::now();
        let out = black_box(kernel.regress(&y, &data, Fit::Constant, true).unwrap());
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
}
