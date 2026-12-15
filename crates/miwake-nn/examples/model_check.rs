//! `.mwk` のモデルを読み込み、golden を照らし、実行時間を測る。
//!
//! ```text
//! cargo run --release -p miwake-nn --example model_check -- MODEL.mwk \
//!     [--path auto|reference] [--threads N] [--serial] [--bench 104,320] [--iters 20] [--compare OTHER.mwk] \
//!     [--profile] [--profile-runs 5] [--profile-nodes] [--input flat|noise] [--digest] [--reuse]
//! ```
//!
//! `--reuse` は、`--bench` と `--profile` の実行で 1 つの作業領域を使い回す (続けて実行するときの
//! 時間。既定は実行ごとに作業領域を作って捨てる)。新しく確保したバイト数と、実行の後に抱えている
//! バイト数も出す。
//!
//! `--bench` の入力は、既定ではすべての要素が 0.25 (`flat`)。`--input noise` は、大きさごとに決まった
//! `[-1, 1)` の乱数にする。`--digest` は、出力の全要素のビット列のハッシュ (FNV-1a、64 ビット) を出す。
//! 2 つのビルドで同じ入力のハッシュが同じなら、出力はビット単位で同じ。
//!
//! `--profile` は、ノードごとの時間を `--profile-runs` 回測り、ノードごとに最小の時間を取って、演算の
//! 種類ごとにまとめる (畳み込みは 1×1・depthwise・そのほかに分け、積和の回数と速さも出す)。
//! `--profile-nodes` は、すべてのノードの形と時間をタブ区切りで出す。

use std::cmp::Reverse;
use std::process::ExitCode;
use std::time::{Duration, Instant};

use miwake_core::{Execution, Parallelism};
use miwake_nn::{Model, NodeTiming, Path, RunOptions, Tensor, Workspace};

struct Args {
    model: String,
    compare: Option<String>,
    path: Path,
    threads: usize,
    parallelism: Parallelism,
    bench: Vec<String>,
    iters: usize,
    profile: bool,
    profile_runs: usize,
    profile_nodes: bool,
    noise: bool,
    digest: bool,
    reuse: bool,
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
        profile_runs: 5,
        profile_nodes: false,
        noise: false,
        digest: false,
        reuse: false,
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
            "--profile-runs" => {
                args.profile_runs = value()?.parse().map_err(|_| "bad --profile-runs")?;
            }
            "--profile-nodes" => {
                args.profile = true;
                args.profile_nodes = true;
            }
            "--input" => {
                args.noise = match value()?.as_str() {
                    "flat" => false,
                    "noise" => true,
                    other => {
                        return Err(format!(
                            "unknown --input {other:?} (expected flat or noise)"
                        ));
                    }
                };
            }
            "--digest" => args.digest = true,
            "--reuse" => args.reuse = true,
            _ if args.model.is_empty() && !a.starts_with("--") => args.model = a,
            _ => return Err(format!("unknown argument {a:?}")),
        }
    }
    if args.model.is_empty() {
        return Err(
            "usage: model_check MODEL.mwk [--path auto|reference] [--threads N] [--serial] \
                    [--bench W,... or WxH,...] [--iters N] [--compare OTHER.mwk] [--profile] \
                    [--profile-runs N] [--profile-nodes] [--input flat|noise] [--digest] [--reuse]"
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
        let count: usize = shape.iter().product();
        let values = if args.noise {
            noise(count as u32, count)
        } else {
            vec![0.25; count]
        };
        let input = Tensor::new(shape.to_vec(), values)?;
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
        if args.digest {
            println!(
                "{dimensions}: digest {:016x} ({} values)",
                digest(warm.data()),
                warm.data().len()
            );
        }
        let expected = (warm.shape().to_vec(), digest(warm.data()));
        drop(warm);
        // --reuse なら、モデルごとに 1 つの作業領域を使い回す。そうでなければ実行ごとに作って捨てる。
        // 作業領域を使い回した実行の出力は、毎回、上の実行の出力と照らす (計測の外)
        let mut workspaces = [Workspace::new(), Workspace::new()];
        let reuse = args.reuse;
        let mut timed = |model: &Model,
                         slot: usize|
         -> Result<Duration, Box<dyn std::error::Error>> {
            let start = Instant::now();
            if reuse {
                let workspace = &mut workspaces[slot];
                let out = model.run_with(&input, &options, workspace)?;
                let elapsed = start.elapsed();
                if (out.shape(), digest(out.data())) != (expected.0.as_slice(), expected.1) {
                    return Err(
                        format!("output differs with a reused workspace at {dimensions}").into(),
                    );
                }
                workspace.recycle(out);
                return Ok(elapsed);
            }
            model.run(&input, &options)?;
            Ok(start.elapsed())
        };
        let mut times = Vec::new();
        let mut compare_times = Vec::new();
        for i in 0..args.iters.max(1) {
            if let Some(other) = &other
                && i % 2 == 0
            {
                compare_times.push(timed(other, 1)?);
            }
            times.push(timed(&model, 0)?);
            if let Some(other) = &other
                && i % 2 == 1
            {
                compare_times.push(timed(other, 1)?);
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
        if args.reuse {
            let workspace = &workspaces[0];
            println!(
                "  workspace: {:.1} MiB allocated in {} runs, {:.1} MiB retained (every output matches)",
                workspace.allocated_bytes() as f64 / (1 << 20) as f64,
                times.len(),
                workspace.retained_bytes() as f64 / (1 << 20) as f64
            );
        }
        if args.profile {
            profile(&model, &input, &options, &args, &expected)?;
        }
    }
    Ok(report.passed())
}

/// `[-1, 1)` の決まった値 (線形合同法)。
fn noise(seed: u32, n: usize) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((s >> 8) as f32 / 16_777_216.0) * 2.0 - 1.0
        })
        .collect()
}

/// 値のビット列の FNV-1a (64 ビット)。
fn digest(values: &[f32]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for v in values {
        for byte in v.to_bits().to_le_bytes() {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    hash
}

/// ノードの種類。畳み込みは、核の大きさと depthwise かどうかで分ける (速さの決まり方が違う)。
fn kind(t: &NodeTiming) -> String {
    if t.op != "conv2d" {
        return t.op.to_string();
    }
    let (x, w) = (&t.input_shapes[0], &t.input_shapes[1]);
    let (kh, kw) = (w[2], w[3]);
    if w[1] != x[1] {
        format!("conv dw {kh}x{kw}")
    } else if t.output_shape[2] * t.output_shape[3] == 1 {
        "conv 1x1 (one cell)".to_string()
    } else {
        format!("conv {kh}x{kw}")
    }
}

/// ノードごとの時間を `args.profile_runs` 回測り、ノードごとの最小を種類ごとにまとめて出す。出力は、
/// 毎回 (数えない 1 回目も)、`expected` (形と、値のダイジェスト) と照らす。
fn profile(
    model: &Model,
    input: &Tensor,
    options: &RunOptions,
    args: &Args,
    expected: &(Vec<usize>, u64),
) -> Result<(), Box<dyn std::error::Error>> {
    let ms = |d: Duration| d.as_secs_f64() * 1e3;
    let mut workspace = Workspace::new();
    let run = |workspace: &mut Workspace| -> Result<Vec<NodeTiming>, Box<dyn std::error::Error>> {
        let (out, timings) = match args.reuse {
            true => model.run_profiled_with(input, options, workspace)?,
            false => model.run_profiled(input, options)?,
        };
        if (out.shape(), digest(out.data())) != (expected.0.as_slice(), expected.1) {
            return Err("output differs in a profiled run".into());
        }
        if args.reuse {
            workspace.recycle(out);
        }
        Ok(timings)
    };
    if args.reuse {
        // 1 回目は領域を確保するので、数えない
        run(&mut workspace)?;
    }
    let mut timings = run(&mut workspace)?;
    for _ in 1..args.profile_runs.max(1) {
        let again = run(&mut workspace)?;
        for (best, t) in timings.iter_mut().zip(&again) {
            best.elapsed = best.elapsed.min(t.elapsed);
        }
    }
    let total: Duration = timings.iter().map(|t| t.elapsed).sum();
    println!(
        "  sum of the per-node minimum over {} runs: {:.2} ms",
        args.profile_runs.max(1),
        ms(total)
    );
    // (種類, ノードの数, 時間, 積和の回数)
    let mut kinds: Vec<(String, usize, Duration, u64)> = Vec::new();
    for t in &timings {
        let name = kind(t);
        match kinds.iter_mut().find(|k| k.0 == name) {
            Some(k) => {
                k.1 += 1;
                k.2 += t.elapsed;
                k.3 += t.multiply_adds;
            }
            None => kinds.push((name, 1, t.elapsed, t.multiply_adds)),
        }
    }
    kinds.sort_by_key(|k| Reverse(k.2));
    for (name, count, elapsed, work) in &kinds {
        let share = 100.0 * elapsed.as_secs_f64() / total.as_secs_f64().max(f64::MIN_POSITIVE);
        let line = format!(
            "  {name:<20} {count:>4} {:>9.2} ms {share:>5.1}%",
            ms(*elapsed)
        );
        if *work > 0 {
            println!(
                "{line} {:>9.1} M multiply-adds {:>6.1} G/s",
                *work as f64 / 1e6,
                *work as f64 / elapsed.as_secs_f64().max(f64::MIN_POSITIVE) / 1e9
            );
        } else {
            println!("{line}");
        }
    }
    if args.profile_nodes {
        println!("  index\top\tms\tmultiply_adds\tinputs\toutput\tname");
        for t in &timings {
            let inputs: Vec<String> = t.input_shapes.iter().map(|s| format!("{s:?}")).collect();
            println!(
                "  {}\t{}\t{:.3}\t{}\t{}\t{:?}\t{}",
                t.index,
                kind(t),
                ms(t.elapsed),
                t.multiply_adds,
                inputs.join(" "),
                t.output_shape,
                t.name
            );
        }
    }
    Ok(())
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
