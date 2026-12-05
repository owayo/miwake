//! 言語に共通の適合試験 (`conformance/`) を、Rust の facade で回す。
//!
//! `conformance/cases.json` のケースをすべて実行し、結果を `conformance/expected.json` と比べる。
//! 形式は `conformance/README.md` にある。Python の拡張の試験 (`bindings/python/tests/`) も同じ
//! データを回すので、ここで作った期待値が、言語をまたいで同じ結果になることの基準になる。
//!
//! 期待値は、環境変数 `MIWAKE_CONFORMANCE_UPDATE=1` を付けて実行すると作り直す。
//!
//! ```sh
//! MIWAKE_CONFORMANCE_UPDATE=1 cargo test -p miwake --test conformance
//! ```
//!
//! 入力画像 (`conformance/images/`) は、この試験の [`inputs`] が式から作る。作り直しでは、
//! ファイルが無いものと、画素が式と違うものだけを書き直す。
#![cfg(all(feature = "codec", feature = "match", feature = "json"))]

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Duration;

use miwake::prelude::*;
use miwake::{
    ChannelStats, ErrorKind, Histogram, ImageBuf, MaskMode, Match, MatchOptions, Matcher, Metric,
    PixelFormat, Template, Threshold,
};
use serde_json::{Map, Value, json};

/// 期待値と入力画像の作り直しを指示する環境変数。
const UPDATE: &str = "MIWAKE_CONFORMANCE_UPDATE";

/// 整数でない数を比べるときの許容差。期待値の絶対値が 1 を超えるときは、それに比例させる。
const TOLERANCE: f64 = 1e-6;

/// `find` / `find_all` / `score_map` の呼び出しが受けるキー (`op` と `template` のほか)。
const FIND_KEYS: [&str; 6] = [
    "metric",
    "threshold",
    "tolerance",
    "roi",
    "mask",
    "deadline",
];
const FIND_ALL_KEYS: [&str; 8] = [
    "metric",
    "threshold",
    "tolerance",
    "roi",
    "mask",
    "max_overlap",
    "limit",
    "deadline",
];
const SCORE_MAP_KEYS: [&str; 5] = ["metric", "tolerance", "roi", "mask", "deadline"];

/// `Matcher` の `find` / `find_all` が受けるキー (指標と許容差は `matcher` の側に書く)。
const MATCHER_FIND_KEYS: [&str; 3] = ["threshold", "roi", "deadline"];
const MATCHER_FIND_ALL_KEYS: [&str; 5] = ["threshold", "roi", "max_overlap", "limit", "deadline"];

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../conformance")
}

fn updating() -> bool {
    std::env::var_os(UPDATE).is_some_and(|v| v == "1")
}

/// 作り直しを指示されていれば、1 度だけ作り直す (試験は並んで走るので、どちらの試験からも呼ぶ)。
fn prepare() {
    static DONE: OnceLock<()> = OnceLock::new();
    DONE.get_or_init(|| {
        if updating() {
            update_images();
            update_expected();
        }
    });
}

// ---------------------------------------------------------------------------------------------
// 入力画像

/// 位置から決まる擬似乱数 (0〜255)。
fn noise(x: u32, y: u32, c: usize, seed: u32) -> u8 {
    let mut h = x.wrapping_mul(0x9E37_79B1)
        ^ y.wrapping_mul(0x85EB_CA77)
        ^ (c as u32).wrapping_mul(0xC2B2_AE3D)
        ^ seed.wrapping_mul(0x27D4_EB2F);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297A_2D39);
    h ^= h >> 15;
    (h >> 24) as u8
}

fn u8_image(width: u32, height: u32, layout: Layout, f: impl Fn(u32, u32, usize) -> u8) -> Image {
    Image::from_fn_u8(width, height, layout, f).expect("a small image")
}

fn u16_image(width: u32, height: u32, layout: Layout, f: impl Fn(u32, u32, usize) -> u16) -> Image {
    let mut buf = ImageBuf::new(width, height, PixelFormat::new(SampleType::U16, layout))
        .expect("a small image");
    let c = layout.channels();
    for y in 0..height {
        let row = buf.row_u16_mut(y);
        for x in 0..width {
            for ch in 0..c {
                row[x as usize * c + ch] = f(x, y, ch);
            }
        }
    }
    buf.into_image()
}

/// RGB の画素を `icon` から読む。
fn sample(icon: &Image, x: u32, y: u32, c: usize) -> u8 {
    icon.row(y)[x as usize * 3 + c]
}

fn icon_a() -> Image {
    u8_image(12, 10, Layout::Rgb, |x, y, c| match c {
        0 => (x * 20 + 10) as u8,
        1 => (y * 25) as u8,
        _ => ((x * y) % 7 * 36) as u8,
    })
}

fn icon_b() -> Image {
    u8_image(9, 9, Layout::Rgb, |x, y, c| {
        let (dx, dy) = (x as i32 - 4, y as i32 - 4);
        let ring = (dx * dx + dy * dy - 9).abs() <= 3;
        match c {
            0 if ring => 250,
            0 => 20,
            1 => (x * 28) as u8,
            _ => (y * 28) as u8,
        }
    })
}

/// 入力画像: `conformance/images/` のファイル名と、式から作った画素。
fn inputs() -> Vec<(&'static str, Image)> {
    let a = icon_a();
    let b = icon_b();
    let places = [(&a, 10, 8), (&a, 60, 40), (&b, 40, 20)];
    let screen = u8_image(96, 64, Layout::Rgb, |x, y, c| {
        for &(icon, px, py) in &places {
            if (px..px + icon.width()).contains(&x) && (py..py + icon.height()).contains(&y) {
                return sample(icon, x - px, y - py, c);
            }
        }
        noise(x, y, c, 7)
    });
    // icon_a の左上と右下の角を透明にしたもの (透明な画素の色は 0)
    let icon_alpha = u8_image(12, 10, Layout::Rgba, |x, y, c| {
        let clear = (x < 3 && y < 3) || (x >= 9 && y >= 7);
        match (c, clear) {
            (_, true) => 0,
            (3, false) => 255,
            (_, false) => sample(&a, x, y, c),
        }
    });
    vec![
        (
            "rgb.png",
            u8_image(64, 48, Layout::Rgb, |x, y, c| match c {
                0 => (x * 255 / 63) as u8,
                1 => (y * 255 / 47) as u8,
                _ => noise(x, y, 0, 1),
            }),
        ),
        (
            "rgba.png",
            u8_image(32, 24, Layout::Rgba, |x, y, c| match c {
                0 => (x * 8) as u8,
                1 => (y * 10) as u8,
                2 => noise(x, y, 0, 2),
                _ => match x {
                    0..=3 => 0,
                    28.. => 255,
                    _ => ((x - 4) * 10 + y) as u8,
                },
            }),
        ),
        (
            "gray.png",
            u8_image(48, 32, Layout::Gray, |x, y, _| {
                ((x + y) * 3) as u8 ^ (noise(x, y, 0, 3) & 0x1f)
            }),
        ),
        (
            "graya.png",
            u8_image(24, 16, Layout::GrayA, |x, y, c| match c {
                0 => (x * 10) as u8,
                _ => (y * 16 + 15) as u8,
            }),
        ),
        (
            "gray16.png",
            u16_image(32, 24, Layout::Gray, |x, y, _| {
                (x * 2000 + y * 50) as u16 ^ u16::from(noise(x, y, 0, 4))
            }),
        ),
        (
            "rgb16.png",
            u16_image(16, 12, Layout::Rgb, |x, y, c| match c {
                0 => (x * 4000) as u16,
                1 => (y * 5000) as u16,
                _ => (u16::from(noise(x, y, 2, 5)) << 8) | u16::from(noise(x, y, 3, 5)),
            }),
        ),
        ("screen.png", screen),
        ("icon_a.png", a.clone()),
        ("icon_b.png", b.clone()),
        ("icon_alpha.png", icon_alpha),
        (
            "mask.png",
            u8_image(12, 10, Layout::Gray, |_, y, _| if y < 2 { 0 } else { 255 }),
        ),
        (
            "border.png",
            u8_image(40, 30, Layout::Rgb, |x, y, c| {
                if !(5..33).contains(&x) || !(3..26).contains(&y) {
                    [200, 30, 30][c]
                } else {
                    noise(x, y, c, 9)
                }
            }),
        ),
    ]
}

/// 入力画像を書き直す (ファイルが無いか、画素が式と違うものだけ)。
fn update_images() {
    let dir = root().join("images");
    std::fs::create_dir_all(&dir).expect("conformance/images can be created");
    for (name, img) in inputs() {
        let path = dir.join(name);
        if !miwake::open(&path).is_ok_and(|old| old.same_pixels(&img)) {
            img.save(&path)
                .unwrap_or_else(|e| panic!("cannot write {}: {e}", path.display()));
        }
    }
}

// ---------------------------------------------------------------------------------------------
// ケースの実行

fn read_json(name: &str) -> Value {
    let path = root().join(name);
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn cases() -> Vec<Value> {
    let doc = read_json("cases.json");
    assert_eq!(doc["version"], 1, "cases.json: unknown version");
    doc["cases"]
        .as_array()
        .expect("cases.json: cases is an array")
        .clone()
}

/// ケースの名前。
fn name(case: &Value) -> &str {
    case["name"].as_str().expect("every case has a name")
}

/// オブジェクトのキーが `allowed` の中にあること (ケースの書き誤りを見つける)。
#[track_caller]
fn check_keys(what: &str, object: &Map<String, Value>, allowed: &[&str]) {
    for key in object.keys() {
        assert!(
            allowed.contains(&key.as_str()),
            "{what}: unknown key {key:?} (expected one of {allowed:?})"
        );
    }
}

fn object<'a>(what: &str, v: &'a Value) -> &'a Map<String, Value> {
    v.as_object()
        .unwrap_or_else(|| panic!("{what} must be an object, not {v}"))
}

fn number(what: &str, v: &Value) -> f64 {
    v.as_f64()
        .unwrap_or_else(|| panic!("{what} must be a number, not {v}"))
}

fn string<'a>(what: &str, v: &'a Value) -> &'a str {
    v.as_str()
        .unwrap_or_else(|| panic!("{what} must be a string, not {v}"))
}

fn rect(v: &Value) -> Rect {
    let o = object("a rectangle", v);
    check_keys("a rectangle", o, &["x", "y", "width", "height"]);
    let side = |k: &str| {
        o.get(k)
            .and_then(Value::as_u64)
            .and_then(|n| u32::try_from(n).ok())
            .unwrap_or_else(|| panic!("a rectangle needs {k}"))
    };
    Rect::new(side("x"), side("y"), side("width"), side("height"))
}

/// 画像の参照 `{"image": ファイル名, "pipeline": Pipeline の JSON (省略可)}` を読む。
/// ほかのキー (テンプレートの `name` など) は呼ぶ側が見る。
fn image_ref(v: &Value) -> miwake::Result<Image> {
    let o = object("an image reference", v);
    let file = string("image", o.get("image").unwrap_or(&Value::Null));
    let img = miwake::open(root().join("images").join(file))?;
    match o.get("pipeline") {
        Some(p) => Pipeline::from_json(&p.to_string())?.run(&img),
        None => Ok(img),
    }
}

fn mask(v: &Value) -> miwake::Result<MaskMode> {
    Ok(match v {
        Value::String(s) if s == "alpha" => MaskMode::Alpha,
        Value::String(s) if s == "off" => MaskMode::Off,
        Value::Object(_) => MaskMode::Image(image_ref(v)?),
        other => panic!("mask must be \"alpha\", \"off\" or an image reference, not {other}"),
    })
}

/// 探索の設定のキーを `options` に入れる。
fn set_option(options: &mut MatchOptions, key: &str, v: &Value) -> miwake::Result<()> {
    match key {
        "metric" => options.metric = Metric::parse(string(key, v))?,
        "threshold" => {
            options.threshold = match v {
                Value::Null => Threshold::Off,
                v => Threshold::Value(number(key, v)),
            }
        }
        "tolerance" => options.tolerance = number(key, v),
        "roi" => options.roi = Some(rect(v)),
        "mask" => options.mask = mask(v)?,
        "max_overlap" => options.max_overlap = number(key, v),
        "limit" => {
            let n = v.as_u64().expect("limit must be an integer");
            options.limit = Some(usize::try_from(n).expect("a small limit"));
        }
        "deadline" => options.deadline = Some(Duration::from_secs_f64(number(key, v))),
        other => panic!("unknown option {other:?}"),
    }
    Ok(())
}

/// 呼び出しの、`op` とテンプレートを除くキーから探索の設定を作る。
fn options(call: &Map<String, Value>, allowed: &[&str]) -> miwake::Result<MatchOptions> {
    let mut o = MatchOptions::default();
    for (key, v) in call {
        if key != "op" && key != "template" {
            assert!(allowed.contains(&key.as_str()), "unknown key {key:?}");
            set_option(&mut o, key, v)?;
        }
    }
    Ok(o)
}

/// f32 のサンプルを、その値を表す最短の 10 進数で書く (NaN と無限大は null)。
fn f32_value(v: f32) -> Value {
    if v.is_finite() {
        serde_json::from_str(&format!("{v:?}")).expect("a finite f32 is a JSON number")
    } else {
        Value::Null
    }
}

/// 試験に使う画像の要約。整数の画像は画素の CRC-32、f32 の画像は値そのもの。
fn describe(img: &Image) -> Value {
    let mut d = Map::new();
    d.insert("width".into(), img.width().into());
    d.insert("height".into(), img.height().into());
    d.insert("layout".into(), img.layout().name().into());
    d.insert("sample_type".into(), img.sample_type().name().into());
    d.insert("premultiplied".into(), img.format().premultiplied.into());
    if img.sample_type() == SampleType::F32 {
        let values = (0..img.height())
            .flat_map(|y| img.row_f32(y).iter().map(|&v| f32_value(v)))
            .collect();
        d.insert("values".into(), Value::Array(values));
    } else {
        let mut bytes = img.to_packed_vec();
        if cfg!(target_endian = "big") {
            for pair in bytes.as_chunks_mut::<2>().0 {
                pair.swap(0, 1);
            }
        }
        d.insert(
            "crc32".into(),
            format!("{:08x}", crc32fast::hash(&bytes)).into(),
        );
    }
    Value::Object(d)
}

fn match_json(m: Match) -> Value {
    json!({
        "x": m.x,
        "y": m.y,
        "width": m.width,
        "height": m.height,
        "score": m.score,
        "index": m.template,
    })
}

fn matches_json(found: Vec<Match>) -> Value {
    Value::Array(found.into_iter().map(match_json).collect())
}

fn histogram_json(h: Histogram) -> Value {
    json!({"bins": h.bins, "counts": h.counts})
}

fn stats_json(stats: Vec<ChannelStats>) -> Value {
    stats
        .into_iter()
        .map(|s| {
            json!({
                "min": s.min,
                "max": s.max,
                "mean": s.mean,
                "stddev": s.stddev,
                "median": s.median,
            })
        })
        .collect()
}

/// 画像の、Pipeline に載らない操作を呼ぶ。
fn image_call(img: &Image, call: &Map<String, Value>) -> miwake::Result<Value> {
    let op = string("op", &call["op"]);
    let template = || image_ref(call.get("template").expect("the call needs a template"));
    Ok(match op {
        "find" => {
            let found = img.find_with(&template()?, &options(call, &FIND_KEYS)?)?;
            json!({"match": found.map(match_json)})
        }
        "find_all" => {
            let found = img.find_all_with(&template()?, &options(call, &FIND_ALL_KEYS)?)?;
            json!({"matches": matches_json(found)})
        }
        "score_map" => {
            let map = img.score_map_with(&template()?, &options(call, &SCORE_MAP_KEYS)?)?;
            json!({"image": describe(&map)})
        }
        "trim" => {
            check_keys("trim", call, &["op", "fuzz", "background"]);
            let fuzz = call.get("fuzz").map_or(0.0, |v| number("fuzz", v));
            let background: Option<Vec<f64>> = call.get("background").map(|v| {
                v.as_array()
                    .expect("background is an array")
                    .iter()
                    .map(|x| number("background", x))
                    .collect()
            });
            let (out, r) = img.trim_with(fuzz, background.as_deref())?;
            json!({"trim": {
                "image": describe(&out),
                "rect": {"x": r.x, "y": r.y, "width": r.width, "height": r.height},
            }})
        }
        "split" => {
            check_keys("split", call, &["op"]);
            json!({"images": img.split().iter().map(describe).collect::<Vec<_>>()})
        }
        "histogram" => {
            check_keys("histogram", call, &["op", "bins"]);
            let bins = call.get("bins").map_or(256, |v| {
                usize::try_from(v.as_u64().expect("bins is an integer")).expect("a small number")
            });
            json!({"histogram": histogram_json(img.histogram_with(bins)?)})
        }
        "stats" => {
            check_keys("stats", call, &["op"]);
            json!({"stats": stats_json(img.stats()?)})
        }
        other => panic!("unknown call {other:?}"),
    })
}

/// 複数のテンプレート (`Matcher`) の `find` / `find_all` を呼ぶ。
fn matcher_call(img: &Image, spec: &Value, call: &Map<String, Value>) -> miwake::Result<Value> {
    let spec = object("matcher", spec);
    check_keys("matcher", spec, &["templates", "metric", "tolerance"]);
    let mut templates = Vec::new();
    for t in spec["templates"]
        .as_array()
        .expect("matcher.templates is an array")
    {
        check_keys(
            "a template",
            object("a template", t),
            &["image", "pipeline", "name", "mask"],
        );
        let mut template = Template::new(image_ref(t)?);
        if let Some(m) = t.get("mask") {
            template = template.with_mask(mask(m)?);
        }
        templates.push(template);
    }
    let matcher = Matcher::new(templates)?;
    let mut o = MatchOptions::default();
    for key in ["metric", "tolerance"] {
        if let Some(v) = spec.get(key) {
            set_option(&mut o, key, v)?;
        }
    }
    let op = string("op", &call["op"]);
    let allowed: &[&str] = match op {
        "find" => &MATCHER_FIND_KEYS,
        "find_all" => &MATCHER_FIND_ALL_KEYS,
        other => panic!("a matcher has no call {other:?}"),
    };
    for (key, v) in call {
        if key != "op" {
            assert!(allowed.contains(&key.as_str()), "unknown key {key:?}");
            set_option(&mut o, key, v)?;
        }
    }
    Ok(match op {
        "find" => json!({"match": matcher.find(img, &o)?.map(match_json)}),
        _ => json!({"matches": matches_json(matcher.find_all(img, &o)?)}),
    })
}

fn run(case: &Value) -> miwake::Result<Value> {
    let input = string("input", &case["input"]);
    let mut img = image_ref(&json!({ "image": input }))?;
    if let Some(p) = case.get("pipeline") {
        img = Pipeline::from_json(&p.to_string())?.run(&img)?;
    }
    let Some(call) = case.get("call") else {
        assert!(case.get("matcher").is_none(), "a matcher needs a call");
        return Ok(json!({"image": describe(&img)}));
    };
    let call = object("call", call);
    match case.get("matcher") {
        Some(spec) => matcher_call(&img, spec, call),
        None => image_call(&img, call),
    }
}

/// エラーの種類の名前 (snake_case)。
fn kind_name(kind: ErrorKind) -> &'static str {
    match kind {
        ErrorKind::InvalidArgument => "invalid_argument",
        ErrorKind::UnsupportedFormat => "unsupported_format",
        ErrorKind::Decode => "decode",
        ErrorKind::Encode => "encode",
        ErrorKind::LimitExceeded => "limit_exceeded",
        ErrorKind::Io => "io",
        ErrorKind::TimeLimit => "time_limit",
        ErrorKind::Cancelled => "cancelled",
        ErrorKind::Internal => "internal",
    }
}

/// ケースの結果 (期待値の形)。miwake のエラーは `{"error": 種類}`。
fn outcome(case: &Value) -> Value {
    let what = format!("case {}", name(case));
    check_keys(
        &what,
        object(&what, case),
        &["name", "input", "pipeline", "matcher", "call"],
    );
    match run(case) {
        Ok(v) => v,
        Err(e) => json!({"error": kind_name(e.kind())}),
    }
}

// ---------------------------------------------------------------------------------------------
// 期待値

/// 期待値と結果が同じか。整数でない数は [`TOLERANCE`] の範囲で比べる。
fn same(expected: &Value, actual: &Value) -> bool {
    match (expected, actual) {
        (Value::Number(e), Value::Number(a)) if e.is_f64() || a.is_f64() => {
            let (e, a) = (
                e.as_f64().unwrap_or(f64::NAN),
                a.as_f64().unwrap_or(f64::NAN),
            );
            (e - a).abs() <= TOLERANCE * e.abs().max(1.0)
        }
        (Value::Array(e), Value::Array(a)) => {
            e.len() == a.len() && e.iter().zip(a).all(|(e, a)| same(e, a))
        }
        (Value::Object(e), Value::Object(a)) => {
            e.len() == a.len() && e.iter().all(|(k, v)| a.get(k).is_some_and(|w| same(v, w)))
        }
        _ => expected == actual,
    }
}

/// JSON を、キーを並べ替えて字下げして書く。数や文字列だけの配列は 1 行にする。
fn write_value(v: &Value, indent: usize, out: &mut String) {
    let pad = |n: usize| "  ".repeat(n);
    match v {
        Value::Object(m) if !m.is_empty() => {
            let mut keys: Vec<&String> = m.keys().collect();
            keys.sort();
            out.push_str("{\n");
            for (i, k) in keys.iter().enumerate() {
                out.push_str(&pad(indent + 1));
                out.push_str(&Value::from(k.as_str()).to_string());
                out.push_str(": ");
                write_value(&m[k.as_str()], indent + 1, out);
                out.push_str(if i + 1 < keys.len() { ",\n" } else { "\n" });
            }
            out.push_str(&pad(indent));
            out.push('}');
        }
        Value::Array(a) if a.iter().any(|x| x.is_object() || x.is_array()) => {
            out.push_str("[\n");
            for (i, x) in a.iter().enumerate() {
                out.push_str(&pad(indent + 1));
                write_value(x, indent + 1, out);
                out.push_str(if i + 1 < a.len() { ",\n" } else { "\n" });
            }
            out.push_str(&pad(indent));
            out.push(']');
        }
        Value::Array(a) => {
            let items: Vec<String> = a.iter().map(Value::to_string).collect();
            out.push('[');
            out.push_str(&items.join(", "));
            out.push(']');
        }
        other => out.push_str(&other.to_string()),
    }
}

/// `conformance/expected.json` を書き直す。
fn update_expected() {
    let cases = cases();
    let mut out = String::from("{\n  \"version\": 1,\n  \"results\": {\n");
    for (i, case) in cases.iter().enumerate() {
        out.push_str("    ");
        out.push_str(&Value::from(name(case)).to_string());
        out.push_str(": ");
        write_value(&outcome(case), 2, &mut out);
        out.push_str(if i + 1 < cases.len() { ",\n" } else { "\n" });
    }
    out.push_str("  }\n}\n");
    std::fs::write(root().join("expected.json"), out).expect("expected.json can be written");
}

// ---------------------------------------------------------------------------------------------
// 試験

#[test]
fn every_case_gives_the_expected_result() {
    prepare();
    let cases = cases();
    let expected = read_json("expected.json");
    assert_eq!(expected["version"], 1, "expected.json: unknown version");
    let results = object("expected.json results", &expected["results"]);
    let mut names = BTreeSet::new();
    let mut failures = Vec::new();
    for case in &cases {
        let name = name(case);
        assert!(names.insert(name), "two cases are named {name:?}");
        let actual = outcome(case);
        match results.get(name) {
            None => failures.push(format!("{name}: no expected result (run with {UPDATE}=1)")),
            Some(e) if !same(e, &actual) => {
                failures.push(format!("{name}:\n  expected {e}\n  actual   {actual}"));
            }
            Some(_) => {}
        }
    }
    for name in results.keys() {
        if !names.contains(name.as_str()) {
            failures.push(format!("{name}: an expected result without a case"));
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} cases differ (run with {UPDATE}=1 after an intended change):\n{}",
        failures.len(),
        cases.len(),
        failures.join("\n")
    );
}

#[test]
fn the_input_images_are_the_ones_the_formulas_make() {
    prepare();
    let inputs = inputs();
    for (name, img) in &inputs {
        let path = root().join("images").join(name);
        let file = miwake::open(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        assert!(
            file.same_pixels(img),
            "{name} differs from its formula (run with {UPDATE}=1)"
        );
    }
    let dir = root().join("images");
    for entry in std::fs::read_dir(&dir).expect("conformance/images exists") {
        let file = entry.expect("a directory entry").file_name();
        let file = file.to_string_lossy();
        assert!(
            inputs.iter().any(|(name, _)| *name == file),
            "conformance/images/{file} is not an input of any formula"
        );
    }
}
