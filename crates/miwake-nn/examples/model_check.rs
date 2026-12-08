//! `.mwk` のモデルを読み込み、golden を照らし、実行時間を測る。
//!
//! ```text
//! cargo run --release -p miwake-nn --example model_check -- MODEL.mwk \
//!     [--path auto|reference] [--threads N] [--serial] [--bench 104,320] [--iters 20] [--compare OTHER.mwk] [--profile]
//! ```

use std::cmp::Reverse;
use std::process::ExitCode;
use std::time::{Duration, Instant};

use miwake_core::{Execution, Parallelism};
use miwake_nn::{Model, Path, RunOptions, Tensor};

struct Args {
    model: String,
    compare: Option<String>,
    path: Path,
    threads: usize,
    parallelism: Parallelism,
    bench: Vec<String>,
    iters: usize,
    profile: bool,
}

fn parse() -> Result<Args, String> {
    let mut args = Args {
        model: String::new(),
        compare: None,
        path: Path::Auto,
        threads: 0,
        parallelism: Parallelism::Auto,
        bench: Vec::new(),
        iters: 20,
        profile: false,
    };
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        let mut value = || it.next().ok_or(format!("{a} needs a value"));
        match a.as_str() {
            "--path" => args.path = Path::parse(&value()?).map_err(|e| e.to_string())?,
            "--threads" => args.threads = value()?.parse().map_err(|_| "bad --threads")?,
            "--serial" => args.parallelism = Parallelism::Serial,
            "--bench" => {
                args.bench = value()?
                    .split(',')
                    .map(|size| size.trim().to_owned())
                    .collect();
            }
            "--iters" => args.iters = value()?.parse().map_err(|_| "bad --iters")?,
            "--compare" => args.compare = Some(value()?),
            "--profile" => args.profile = true,
            _ if args.model.is_empty() && !a.starts_with("--") => args.model = a,
            _ => return Err(format!("unknown argument {a:?}")),
        }
    }
    if args.model.is_empty() {
        return Err(
            "usage: model_check MODEL.mwk [--path auto|reference] [--threads N] [--serial] \
                    [--bench W,... or WxH,...] [--iters N] [--compare OTHER.mwk] [--profile]"
                .into(),
        );
    }
    Ok(args)
}

fn run() -> Result<bool, Box<dyn std::error::Error>> {
    let args = parse()?;
    miwake_core::parallel::set_threads(args.threads)?;
    let started = Instant::now();
    let model = Model::open(&args.model)?;
    let meta = model.meta();
    println!(
        "loaded in {:.0} ms: {} nodes, {} parameters, kind {}",
        started.elapsed().as_secs_f64() * 1e3,
        meta.node_count(),
        meta.parameter_count(),
        meta.kind().name()
    );
    let parallel = match args.parallelism {
        Parallelism::Auto => format!("{} threads", miwake_core::parallel::threads()),
        Parallelism::Serial => "serial".to_string(),
    };
    println!(
        "path {}, {parallel}, SIMD {}",
        args.path.name(),
        miwake_core::simd::level().name()
    );
    let options = RunOptions {
        path: args.path,
        execution: Execution {
            parallelism: args.parallelism,
            ..Execution::default()
        },
    };

    let started = Instant::now();
    let report = model.verify_golden(&options)?;
    println!(
        "golden: {} ({} records, {} frames, {} mismatches, max error {:.3e}, {:.0} ms)",
        if report.passed() { "ok" } else { "FAILED" },
        report.records,
        report.frames,
        report.mismatches,
        report.max_abs_error,
        started.elapsed().as_secs_f64() * 1e3
    );
    for m in &report.messages {
        println!("  {m}");
    }

    let other = args.compare.as_deref().map(Model::open).transpose()?;
    if other.is_some() && args.bench.is_empty() {
        return Err("--compare requires --bench".into());
    }
    for size in &args.bench {
        let shape = if let Some(rec) = meta.recognition() {
            let width = size.parse()?;
            if !rec.input.accepts_width(width) {
                return Err(format!("unsupported width {width}").into());
            }
            rec.input.shape(width)
        } else {
            let det = meta.detection().ok_or("unknown model kind")?;
            let (w, h) = size
                .split_once('x')
                .ok_or("detection --bench needs WIDTHxHEIGHT")?;
            let (w, h) = (w.parse()?, h.parse()?);
            if !det.width.accepts(w) || !det.height.accepts(h) {
                return Err(format!("unsupported detection dimensions {size}").into());
            }
            [1, 3, h, w]
        };
        let dimensions = if meta.recognition().is_some() {
            format!("width {size}")
        } else {
            size.clone()
        };
        let input = Tensor::new(shape.to_vec(), vec![0.25; shape.iter().product()])?;
        let warm = model.run(&input, &options)?;
        if let Some(other) = &other {
            let reference = other.run(&input, &options)?;
            if warm.shape() != reference.shape()
                || !warm
                    .data()
                    .iter()
                    .zip(reference.data())
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            {
                return Err(format!("output differs at {dimensions}").into());
            }
        }
        drop(warm);
        let timed = |model: &Model| -> miwake_core::Result<Duration> {
            let start = Instant::now();
            model.run(&input, &options)?;
            Ok(start.elapsed())
        };
        let mut times = Vec::new();
        let mut compare_times = Vec::new();
        for i in 0..args.iters.max(1) {
            if let Some(other) = &other
                && i % 2 == 0
            {
                compare_times.push(timed(other)?);
            }
            times.push(timed(&model)?);
            if let Some(other) = &other
                && i % 2 == 1
            {
                compare_times.push(timed(other)?);
            }
        }
        if !compare_times.is_empty() {
            compare_times.sort();
            println!(
                "comparison {dimensions}: median {:.2} ms (outputs bit-identical)",
                compare_times[compare_times.len() / 2].as_secs_f64() * 1e3
            );
        }
        times.sort();
        let ms = |d: Duration| d.as_secs_f64() * 1e3;
        println!(
            "{dimensions}: median {:.2} ms, min {:.2} ms ({} runs)",
            ms(times[times.len() / 2]),
            ms(times[0]),
            times.len()
        );
        if args.profile {
            let (_, timings) = model.run_profiled(&input, &options)?;
            let mut by_op: Vec<(&str, Duration)> = Vec::new();
            for t in &timings {
                match by_op.iter_mut().find(|(op, _)| *op == t.op) {
                    Some((_, d)) => *d += t.elapsed,
                    None => by_op.push((t.op, t.elapsed)),
                }
            }
            by_op.sort_by_key(|&(_, d)| Reverse(d));
            for (op, d) in by_op {
                println!("  {op:<12} {:.2} ms", ms(d));
            }
            let mut slowest: Vec<_> = timings.iter().collect();
            slowest.sort_by_key(|t| Reverse(t.elapsed));
            for t in slowest.iter().take(8) {
                println!(
                    "  #{:<4} {:<12} {:.2} ms  {}",
                    t.index,
                    t.op,
                    ms(t.elapsed),
                    t.name
                );
            }
        }
    }
    Ok(report.passed())
}

fn main() -> ExitCode {
    match run() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
