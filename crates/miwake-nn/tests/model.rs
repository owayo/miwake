//! 読み込みの試験。変換器が書いたファイルを読み、壊れたファイルと規則に合わない meta を拒む。

mod common;

use common::container::{build_sections, edit_meta, frame, split, split_sections};
use common::{TINY, TINY_NODES, load_error, patch_header, tiny_with};
use miwake_core::ErrorKind;
use miwake_nn::{
    ColorConversion, Dim, FORMAT_MAJOR, FORMAT_MINOR, Model, ModelKind, OutputValues, Path, Resize,
    RunOptions,
};
use serde_json::{Value, json};

/// meta の書き換え。
type Edit = fn(&mut Value);

/// 受け付ける・拒む meta の共有の表。変換器の試験 (`tools/model-convert/tests/test_schema.py`) も
/// 同じ表を読み、読み込みの成否をそろえる。
///
/// `patch` は `model` (省略時は `tiny.mwk`) の meta に当てる変更 (JSON Patch の `add`・`remove`・
/// `replace`。場所は JSON Pointer)。`accept` は読み込みが通るかどうか。`error` があれば、拒むときの
/// エラーの種類も確かめる。エラーの文は表に入れず、項目の名指しは各言語の試験で確かめる。
const METADATA_CASES: &str = include_str!("data/metadata-cases.json");

/// meta に JSON Patch (RFC 6902) の `add`・`remove`・`replace` を当てる。当てられない変更は表の誤り。
fn apply_patch(meta: &mut Value, patch: &[Value]) {
    for op in patch {
        let path = op["path"].as_str().expect("a JSON Pointer");
        let value = || op["value"].clone();
        if op["op"] == "replace" {
            let target = meta.pointer_mut(path);
            *target.unwrap_or_else(|| panic!("{path}: nothing to replace")) = value();
            continue;
        }
        let (parent, last) = path.rsplit_once('/').expect("a JSON Pointer");
        let key = last.replace("~1", "/").replace("~0", "~");
        match (op["op"].as_str(), meta.pointer_mut(parent)) {
            (Some("add"), Some(Value::Object(map))) => {
                map.insert(key, value());
            }
            (Some("add"), Some(Value::Array(items))) => {
                let at = if key == "-" {
                    items.len()
                } else {
                    key.parse().expect("an index")
                };
                assert!(at <= items.len(), "{path}: out of range");
                items.insert(at, value());
            }
            (Some("remove"), Some(Value::Object(map))) => {
                assert!(map.remove(&key).is_some(), "{path}: nothing to remove");
            }
            (Some("remove"), Some(Value::Array(items))) => {
                let at: usize = key.parse().expect("an index");
                assert!(at < items.len(), "{path}: nothing to remove");
                items.remove(at);
            }
            _ => panic!("{path}: cannot apply {op}"),
        }
    }
}

#[test]
fn the_shared_metadata_cases_load_as_listed() {
    let cases: Vec<Value> = serde_json::from_str(METADATA_CASES).unwrap();
    let mut ids = std::collections::HashSet::new();
    let mut wrong = Vec::new();
    for case in &cases {
        let id = case["id"].as_str().expect("an id");
        assert!(ids.insert(id), "{id} is listed twice");
        let patch = case["patch"].as_array().expect("a patch");
        let accept = case["accept"].as_bool().expect("accept");
        let model = match case["model"].as_str() {
            None | Some("tiny.mwk") => TINY,
            Some("tiny-det.mwk") => include_bytes!("data/tiny-det.mwk"),
            Some(name) => panic!("{id}: unknown model {name}"),
        };
        let expected = match case["error"].as_str() {
            None => None,
            Some("UnsupportedFormat") => Some(ErrorKind::UnsupportedFormat),
            Some("Decode") => Some(ErrorKind::Decode),
            Some(name) => panic!("{id}: unknown error {name}"),
        };
        let bytes = edit_meta(model, |m| apply_patch(m, patch));
        match (Model::from_bytes(bytes), expected) {
            (Ok(_), _) if !accept => wrong.push(format!("{id}: accepted")),
            (Err(e), _) if accept => wrong.push(format!("{id}: rejected ({e})")),
            (Err(e), Some(kind)) if kind != e.kind() => {
                wrong.push(format!("{id}: expected {kind:?}, got {:?} ({e})", e.kind()));
            }
            _ => {}
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// メタデータの JSON の文字列の違いを表す共有の表。変換器の試験
/// (`tools/model-convert/tests/test_json.py`) も同じ表を読み、読み込みの成否をそろえる。
///
/// 各行は `{"id", "find", "replace" か "replace_hex", "accept"}`。`tiny.mwk` に保存されている JSON の
/// セクションのバイト列で、`find` (UTF-8) にちょうど 1 か所当たる所を、`replace` (UTF-8) か
/// `replace_hex` (16 進のバイト列。UTF-8 として読めないバイト列のため) に置き換える。`accept` は
/// 読み込みが通るかどうか。
const METADATA_JSON_CASES: &str = include_str!("data/metadata-json-cases.json");

/// 表の行の置き換えのバイト列。
fn replacement(case: &Value) -> Vec<u8> {
    if let Some(text) = case.get("replace") {
        return text.as_str().expect("a string").as_bytes().to_vec();
    }
    let hex = case["replace_hex"]
        .as_str()
        .expect("replace or replace_hex");
    (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).expect("hex digits"))
        .collect()
}

/// `tiny.mwk` の JSON のセクションのうち、`find` にちょうど 1 か所当たる所を置き換えたファイル
/// (CRC は計算し直す)。
fn replace_once(find: &[u8], replace: &[u8]) -> Vec<u8> {
    let mut sections = split_sections(TINY);
    let hits: Vec<(usize, usize)> = sections
        .iter()
        .enumerate()
        .filter(|(_, (id, _))| *id != 6)
        .flat_map(|(s, (_, bytes))| {
            bytes
                .windows(find.len())
                .enumerate()
                .filter(|&(_, w)| w == find)
                .map(move |(at, _)| (s, at))
        })
        .collect();
    let text = String::from_utf8_lossy(find);
    assert_eq!(hits.len(), 1, "{text:?} must occur exactly once");
    let (s, at) = hits[0];
    sections[s]
        .1
        .splice(at..at + find.len(), replace.iter().copied());
    build_sections(sections)
}

#[test]
fn the_shared_metadata_json_cases_load_as_listed() {
    let cases: Vec<Value> = serde_json::from_str(METADATA_JSON_CASES).unwrap();
    let mut ids = std::collections::HashSet::new();
    let mut wrong = Vec::new();
    for case in &cases {
        let id = case["id"].as_str().expect("an id");
        assert!(ids.insert(id), "{id} is listed twice");
        let find = case["find"].as_str().expect("find").as_bytes();
        let accept = case["accept"].as_bool().expect("accept");
        match Model::from_bytes(replace_once(find, &replacement(case))) {
            Ok(_) if !accept => wrong.push(format!("{id}: accepted")),
            Err(e) if accept => wrong.push(format!("{id}: rejected ({e})")),
            _ => {}
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// JSON の数は、最も近い `f64` として読んでから `f32` に丸める。
///
/// serde_json は、`float_roundtrip` の feature が無いと、17 桁以上の数を 1 つ隣の `f64` として読む
/// ことがある。`f32` の丸めの境目のすぐ隣の数では、`f32` の値が変わる。この feature はワークスペースの
/// 依存の指定で有効にしているので、このクレートだけをビルドしたとき (`cargo test -p miwake-nn`) も、
/// ほかのクレートと一緒にビルドしたときと同じ値になる。変換器 (Python の `float`) も同じ値に読む。
#[test]
fn numbers_next_to_an_f32_midpoint_are_read_from_the_nearest_f64() {
    // (JSON の数、最も近い f64 を f32 に丸めた値のビット列)。どれも、隣り合う 2 つの f32 の中点の
    // すぐ隣の f64 を 10 進で書いたもの。feature が無いと、中点そのものとして読まれて、丸めの向きが変わる
    let cases = [
        ("3.3585707424208518e-3", 0x3b5c_1b77u32),
        ("0.0033585707424208518", 0x3b5c_1b77),
        ("1.9152106833644213e-3", 0x3afb_07cf),
        ("2.48997530434280677294e-3", 0x3b23_2edb),
    ];
    let mut wrong = Vec::new();
    for (text, bits) in cases {
        let scale = format!("\"scale\":{text}");
        let file = replace_once(b"\"scale\":0.007843137718737125", scale.as_bytes());
        let model = Model::from_bytes(file).unwrap();
        let read = model.meta().recognition().unwrap().input.normalize.scale;
        if read.to_bits() != bits {
            wrong.push(format!(
                "{text}: read as {:#010x}, not {bits:#010x}",
                read.to_bits()
            ));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn a_missing_section_is_named() {
    for (key, message) in [
        (
            "kind",
            "invalid metadata: meta: the key \"kind\" is required",
        ),
        (
            "golden",
            "invalid metadata: meta: the key \"golden\" is required",
        ),
        (
            "provenance",
            "invalid metadata: meta: the key \"provenance\" is required",
        ),
        (
            "recognition",
            "invalid metadata: meta.recognition is required for kind \"ocr.recognition.ctc\"",
        ),
    ] {
        let (kind, msg) = load_error(&tiny_with(|m| {
            m.as_object_mut().unwrap().remove(key);
        }));
        assert_eq!((kind, msg.as_str()), (ErrorKind::Decode, message), "{key}");
    }
}

#[test]
fn a_broken_graph_is_named() {
    use ErrorKind::{Decode, UnsupportedFormat};
    assert_first_errors(&[
        (
            "an unknown operator",
            |m| m["nodes"][0]["op"] = json!("bogus"),
            UnsupportedFormat,
            "meta.nodes[0].op: unknown operator \"bogus\"",
        ),
        (
            "an unknown value",
            |m| m["nodes"][0]["inputs"][0] = json!({"value": 10000}),
            Decode,
            "node 0 (conv2d \"Conv.2\"): input 0 refers to unknown value 10000",
        ),
        (
            "two graph inputs",
            |m| m["inputs"] = json!([0, 0]),
            Decode,
            "invalid metadata: meta.inputs: exactly one entry is required, not 2",
        ),
        (
            "an unknown graph input",
            |m| m["inputs"] = json!([10000]),
            Decode,
            "graph input refers to unknown value 10000",
        ),
    ]);
}

#[test]
fn a_rank_above_8_is_named() {
    use ErrorKind::Decode;
    assert_first_errors(&[
        (
            "a value",
            |m| m["values"][1]["shape"] = json!([1, 1, 1, 1, 1, 1, 8, 8, 8]),
            Decode,
            "invalid metadata: meta.values[1].shape: rank is above 8",
        ),
        (
            "a tensor",
            |m| m["tensors"][14]["shape"] = json!([1, 1, 1, 1, 1, 1, 1, 1, 1]),
            Decode,
            "invalid metadata: meta.tensors[14].shape: rank is above 8",
        ),
    ]);
}

#[test]
fn the_converted_model_loads_with_its_metadata() {
    let model = Model::from_bytes(TINY).unwrap();
    let meta = model.meta();
    assert_eq!((FORMAT_MAJOR, FORMAT_MINOR), (2, 0));
    assert_eq!(meta.format_version(), (2, 0));
    assert_eq!(meta.kind(), ModelKind::OcrRecognitionCtc);
    assert_eq!(meta.kind().name(), "ocr.recognition.ctc");
    assert_eq!(meta.node_count(), TINY_NODES);
    assert_eq!(meta.parameter_count(), 2114);

    let [w] = meta.symbols() else {
        panic!("{:?}", meta.symbols())
    };
    assert_eq!(
        (w.name.as_str(), w.min, w.max, w.multiple_of),
        ("W", 8, 64, 8)
    );
    let width = Dim::Expr {
        symbol: 0,
        mul: 1,
        add: 0,
        div: 1,
    };
    let frames = Dim::Expr {
        symbol: 0,
        mul: 1,
        add: 0,
        div: 2,
    };
    assert_eq!(
        meta.input().dims,
        [Dim::Const(1), Dim::Const(3), Dim::Const(8), width]
    );
    assert_eq!(meta.output().dims, [Dim::Const(1), frames, Dim::Const(5)]);
    assert_eq!(frames.eval(&[24]), Some(12));

    let rec = meta.recognition().unwrap();
    assert_eq!(rec.input.shape(16), [1, 3, 8, 16]);
    assert!(rec.input.accepts_width(64));
    assert!(!rec.input.accepts_width(12));
    assert!(!rec.input.accepts_width(72));
    assert_eq!(rec.input.color, ColorConversion::GrayBt601Q8);
    assert_eq!(rec.input.resize, Resize::BilinearAsymmetric);
    assert_eq!(rec.input.normalize.scale, 1.0f32 / 127.5);
    assert_eq!(rec.input.normalize.offset, -1.0);
    assert_eq!(rec.input.normalize.apply(255.0), 1.0);
    assert_eq!(rec.input.pad_value, -1.0);
    assert_eq!(rec.output.values, OutputValues::Probabilities);
    assert_eq!(rec.output.blank, 0);

    // 文字表の 3 行目 (旗の絵文字) は 2 文字で 1 クラス
    let classes = &rec.classes;
    assert_eq!(classes.len(), 5);
    assert_eq!(classes.blank(), 0);
    let labels: Vec<Option<&str>> = classes.iter().collect();
    assert_eq!(
        labels,
        [
            None,
            Some("a"),
            Some("あ"),
            Some("\u{1f1ef}\u{1f1f5}"),
            Some(" ")
        ]
    );
    assert_eq!(classes.label(5), None);

    let p = meta.provenance();
    assert_eq!(p.repository, None);
    assert_eq!(p.model.path, "tiny.onnx");
    assert_eq!(p.charset.as_ref().unwrap().path, "tiny.txt");
    assert_eq!(p.license, "MIT OR Apache-2.0");
    assert_eq!(p.converter.name, "miwake-model-convert");
    let options: Value = serde_json::from_str(&p.converter.options).unwrap();
    assert_eq!(options["dtype"], "f16");

    let golden = meta.golden();
    let widths: Vec<usize> = golden.records.iter().map(|r| r.width).collect();
    assert_eq!(widths, [8, 32, 64]);
    assert_eq!(golden.records[1].output_shape, [1, 16, 5]);
    assert_eq!(golden.tolerance.band(0.5), 1e-4 + 1e-3 * 0.5);
}

#[test]
fn the_converted_model_matches_its_golden_records_on_both_paths() {
    let model = Model::from_bytes(TINY).unwrap();
    for path in [Path::Auto, Path::Reference] {
        let options = RunOptions {
            path,
            ..RunOptions::default()
        };
        let report = model.verify_golden(&options).unwrap();
        assert!(report.passed(), "{path:?}: {:?}", report.messages);
        assert_eq!((report.records, report.frames), (3, 4 + 16 + 32));
        assert!(report.max_abs_error < 1e-4, "{}", report.max_abs_error);
    }
}

#[test]
fn open_reads_a_file() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/tiny.mwk");
    let model = Model::open(path).unwrap();
    assert_eq!(model.meta().node_count(), TINY_NODES);
    let missing = Model::open(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/missing.mwk"
    ));
    assert_eq!(missing.unwrap_err().kind(), ErrorKind::Io);
    fn send_sync<T: Send + Sync>() {}
    send_sync::<Model>();
}

#[test]
fn the_version_is_checked_before_the_checksum() {
    let (kind, msg) = load_error(&patch_header(TINY, 4, &3u32.to_le_bytes()));
    assert_eq!(kind, ErrorKind::UnsupportedFormat);
    assert!(msg.contains("3.0 is not supported"), "{msg}");
    // CRC を直さなくても、版の違いとして報告する
    let mut bad = TINY.to_vec();
    bad[4] = 9;
    assert_eq!(load_error(&bad).0, ErrorKind::UnsupportedFormat);
    let mut not_mwk = TINY.to_vec();
    not_mwk[..4].copy_from_slice(b"PK\x03\x04");
    let (kind, msg) = load_error(&not_mwk);
    assert_eq!(kind, ErrorKind::UnsupportedFormat);
    assert!(msg.contains("magic"), "{msg}");
    // 新しい minor は読む (追加は無視できる情報だけ)
    let newer = Model::from_bytes(patch_header(TINY, 8, &7u32.to_le_bytes())).unwrap();
    assert_eq!(newer.meta().format_version(), (2, 7));
}

#[test]
fn corrupt_headers_and_sections_are_rejected() {
    let decode = |bytes: &[u8], what: &str| {
        let (kind, msg) = load_error(bytes);
        assert_eq!(kind, ErrorKind::Decode, "{what}: {msg}");
        msg
    };
    let mut bad = TINY.to_vec();
    bad[20] ^= 1;
    assert!(decode(&bad, "header").contains("header checksum"));
    assert_eq!(
        load_error(&patch_header(TINY, 60, &[1])).0,
        ErrorKind::UnsupportedFormat
    );
    assert!(
        decode(&patch_header(TINY, 16, &65u64.to_le_bytes()), "file length").contains("length")
    );
    let mut bad = TINY.to_vec();
    bad[100] ^= 1;
    assert!(decode(&bad, "directory").contains("directory checksum"));
    *bad.last_mut().unwrap() ^= 1;
    bad[100] ^= 1;
    assert!(decode(&bad, "weights").contains("section checksum"));
    assert!(decode(&patch_header(TINY, 52, &[0; 4]), "zero directory CRC").contains("checksum"));
    let (kind, msg) = load_error(&patch_header(TINY, 4, &1u32.to_le_bytes()));
    assert_eq!(kind, ErrorKind::UnsupportedFormat);
    assert!(msg.contains("requires MWK v2") && msg.contains("same release"));
    for at in [16, 24, 32] {
        assert_eq!(
            load_error(&patch_header(TINY, at, &u64::MAX.to_le_bytes())).0,
            ErrorKind::Decode
        );
    }
}

#[test]
fn unknown_optional_sections_are_checked_and_weights_are_last() {
    let mut sections = split_sections(TINY);
    let weights = sections.pop().unwrap();
    sections.push((77, b"extension".to_vec()));
    sections.push(weights);
    let mut file = build_sections(sections);
    assert_eq!(load_error(&file).0, ErrorKind::UnsupportedFormat);
    let count = u32::from_le_bytes(file[32..36].try_into().unwrap()) as usize;
    let entry = 64 + (count - 2) * 40;
    file[entry + 4..entry + 8].fill(0);
    let crc = crc32fast::hash(&file[64..64 + count * 40]);
    let mut file = patch_header(&file, 52, &crc.to_le_bytes());
    Model::from_bytes(&file).unwrap();
    let offset = u64::from_le_bytes(file[entry + 8..entry + 16].try_into().unwrap()) as usize;
    file[offset] ^= 1;
    assert!(load_error(&file).1.contains("section checksum"));

    let mut sections = split_sections(TINY);
    sections.push((77, Vec::new()));
    assert!(
        load_error(&build_sections(sections))
            .1
            .contains("weights must be last")
    );
}

#[test]
fn every_truncation_and_bit_flip_is_rejected_without_panicking() {
    for n in 0..TINY.len() {
        assert!(Model::from_bytes(&TINY[..n]).is_err(), "truncated to {n}");
    }
    // ヘッダはすべてのビット、残りは 1 バイトおきに 1 ビットずつ
    let header = (0..64).flat_map(|i| (0..8).map(move |b| (i, b)));
    let rest = (64..TINY.len()).step_by(2).map(|i| (i, i % 8));
    for (i, bit) in header.chain(rest) {
        let mut bad = TINY.to_vec();
        bad[i] ^= 1 << bit;
        assert!(Model::from_bytes(&bad).is_err(), "byte {i} bit {bit}");
    }
}

#[test]
fn unknown_keys_are_ignored_only_in_informational_sections() {
    let ok = tiny_with(|m| {
        m["comment"] = json!("a key a newer writer may add");
        m["provenance"]["note"] = json!(1);
        m["provenance"]["model"]["size"] = json!(123);
        m["provenance"]["converter"]["host"] = json!("x");
    });
    Model::from_bytes(ok).unwrap();

    let strict: [(&str, Edit); 8] = [
        ("symbol", |m| m["symbols"][0]["step"] = json!(1)),
        ("value", |m| m["values"][0]["layout"] = json!("nchw")),
        ("tensor", |m| m["tensors"][0]["scale"] = json!(1.0)),
        ("node", |m| m["nodes"][0]["attrs"] = json!({})),
        ("params", |m| {
            m["nodes"][0]["params"]["dilation"] = json!([2, 2])
        }),
        ("input", |m| m["recognition"]["input"]["mean"] = json!(0.5)),
        ("golden", |m| m["golden"]["records"][0]["note"] = json!("x")),
        ("tolerance", |m| m["golden"]["tolerance"]["ulp"] = json!(1)),
    ];
    for (what, edit) in strict {
        let (kind, msg) = load_error(&tiny_with(edit));
        assert_eq!(kind, ErrorKind::UnsupportedFormat, "{what}: {msg}");
        assert!(msg.contains("unknown metadata key"), "{what}: {msg}");
    }
}

#[test]
fn unknown_names_are_unsupported_formats() {
    let cases: [(&str, Edit); 8] = [
        ("feature", |m| {
            m["required_features"] = json!(["sparse_weights"]);
            // 必須の機能は、ほかの検査より先に報告する
            m["kind"] = json!("unknown");
        }),
        ("kind", |m| m["kind"] = json!("ocr.detection")),
        ("op", |m| m["nodes"][0]["op"] = json!("unknown_activation")),
        ("dtype", |m| m["tensors"][0]["dtype"] = json!("bf16")),
        ("activation", |m| {
            let conv = m["nodes"]
                .as_array_mut()
                .unwrap()
                .iter_mut()
                .find(|n| n["op"] == "conv2d")
                .unwrap();
            conv["params"]["activation"] = json!("swish");
        }),
        ("color", |m| {
            m["recognition"]["input"]["color"] = json!("rgb")
        }),
        ("resize", |m| {
            m["recognition"]["input"]["resize"] = json!("lanczos")
        }),
        ("values", |m| {
            m["recognition"]["output"]["values"] = json!("scores")
        }),
    ];
    for (what, edit) in cases {
        let (kind, msg) = load_error(&tiny_with(edit));
        assert_eq!(kind, ErrorKind::UnsupportedFormat, "{what}: {msg}");
        if what == "feature" {
            assert!(msg.contains("sparse_weights"), "{msg}");
        }
    }
}

#[test]
fn inconsistent_metadata_is_a_decode_error() {
    let cases: [(&str, Edit); 17] = [
        ("missing key", |m| {
            m.as_object_mut().unwrap().remove("golden");
        }),
        ("missing node name", |m| {
            m["nodes"][0].as_object_mut().unwrap().remove("name");
        }),
        ("wrong type", |m| m["symbols"][0]["min"] = json!("8")),
        ("negative", |m| m["symbols"][0]["min"] = json!(-8)),
        ("class count", |m| {
            m["recognition"]["classes"].as_array_mut().unwrap().pop();
        }),
        ("second blank", |m| {
            m["recognition"]["classes"][1] = Value::Null
        }),
        ("empty label", |m| {
            m["recognition"]["classes"][1] = json!("")
        }),
        ("offset", |m| {
            let off = m["tensors"][1]["offset"].as_u64().unwrap();
            m["tensors"][1]["offset"] = json!(off + 64);
        }),
        ("length", |m| m["tensors"][0]["length"] = json!(2)),
        ("margin", |m| {
            let top = m["golden"]["records"][0]["top2"][0][0][1].clone();
            m["golden"]["records"][0]["top2"][0][1][1] = top;
        }),
        ("golden width", |m| {
            m["golden"]["records"][0]["width"] = json!(12)
        }),
        ("no records", |m| m["golden"]["records"] = json!([])),
        // 前処理の幅がいつも受ける幅になるように、幅の範囲は倍数の単位
        ("width limits", |m| m["symbols"][0]["max"] = json!(60)),
        ("f32 overflow", |m| {
            m["recognition"]["input"]["normalize"]["scale"] = json!(1e39);
        }),
        ("declared shape", |m| {
            let out = m["outputs"][0].as_u64().unwrap() as usize;
            m["values"][out]["shape"][2] = json!(6);
        }),
        ("unknown value", |m| {
            m["nodes"][1]["inputs"][0] = json!({"value": 999})
        }),
        ("topological order", |m| {
            let nodes = m["nodes"].as_array_mut().unwrap();
            nodes.swap(0, 1);
        }),
    ];
    for (what, edit) in cases {
        let (kind, msg) = load_error(&tiny_with(edit));
        assert_eq!(kind, ErrorKind::Decode, "{what}: {msg}");
    }
}

/// 誤りを 2 つ以上持つ meta の書き換えと、最初に報告される誤り (種類と文)。
type FirstError = (&'static str, Edit, ErrorKind, &'static str);

/// 書き換えたファイルの読み込みが、決まった 1 つの誤りを最初に報告することを確かめる。
#[track_caller]
fn assert_first_errors(cases: &[FirstError]) {
    for &(what, edit, kind, message) in cases {
        let (k, m) = load_error(&tiny_with(edit));
        assert_eq!((k, m.as_str()), (kind, message), "{what}");
    }
}

#[test]
fn a_tensor_entry_reports_its_first_error() {
    use ErrorKind::{Decode, UnsupportedFormat};
    assert_first_errors(&[
        (
            "a field type before an unknown key",
            |m| {
                m["tensors"][1]["zz"] = json!(1);
                m["tensors"][1]["offset"] = json!("x");
            },
            Decode,
            "invalid metadata: meta.tensors[1].offset: expected a non-negative integer",
        ),
        (
            "an unknown key before the dtype",
            |m| {
                m["tensors"][1]["zz"] = json!(1);
                m["tensors"][1]["dtype"] = json!("bf16");
            },
            UnsupportedFormat,
            "unknown metadata key meta.tensors[1].zz (the model may need a newer reader)",
        ),
        (
            "the dtype before the shape",
            |m| {
                m["tensors"][1]["dtype"] = json!("bf16");
                m["tensors"][1]["shape"] = json!("x");
            },
            UnsupportedFormat,
            "meta.tensors[1].dtype: unknown tensor dtype \"bf16\"",
        ),
        (
            "the rank before the dimensions",
            |m| m["tensors"][1]["shape"] = json!([1, 1, 1, 1, 1, 1, 1, 1, "x"]),
            Decode,
            "invalid metadata: meta.tensors[1].shape: rank is above 8",
        ),
        (
            "the length before the offset",
            |m| {
                m["tensors"][1]["length"] = json!(2);
                m["tensors"][1]["offset"] = json!(0);
            },
            Decode,
            "invalid metadata: meta.tensors[1]: length is 2 bytes but the shape needs 16",
        ),
        (
            "the offset before the end of the payload",
            |m| m["tensors"][16]["offset"] = json!(1 << 20),
            Decode,
            "invalid metadata: meta.tensors[16]: offset must be 4736 \
             (tensors are packed in order at 64-byte boundaries)",
        ),
        (
            "tensors in order",
            |m| {
                m["tensors"][2]["length"] = json!(2);
                m["tensors"][1]["length"] = json!(2);
            },
            Decode,
            "invalid metadata: meta.tensors[1]: length is 2 bytes but the shape needs 16",
        ),
    ]);
}

#[test]
fn the_payload_of_each_tensor_is_checked_in_order() {
    let (meta, payload) = split(TINY);
    let tensors = meta["tensors"].as_array().unwrap();
    let at = |i: usize, key: &str| tensors[i][key].as_u64().unwrap() as usize;
    // 最後のテンソルと、その手前の埋め草 (前のテンソルの終わりから)
    let last = tensors.len() - 1;
    let offset = at(last, "offset");
    let padding = at(last - 1, "offset") + at(last - 1, "length");
    assert!(padding < offset && offset + at(last, "length") == payload.len());
    let nan = 0x7e00u16.to_le_bytes();
    let first_error = |edit: &dyn Fn(&mut Value, &mut Vec<u8>)| {
        let (mut meta, mut payload) = (meta.clone(), payload.clone());
        edit(&mut meta, &mut payload);
        let (kind, message) = load_error(&frame(meta, payload));
        assert_eq!(kind, ErrorKind::Decode, "{message}");
        message
    };
    let last_error = |what: &str| format!("invalid metadata: meta.tensors[{last}]: {what}");
    // payload の終わり、埋め草、値の有限性、payload の長さの順に確かめる
    assert_eq!(
        first_error(&|_, p| {
            p[padding] = 1;
            p.truncate(offset + 2);
        }),
        last_error("the tensor runs past the end of the payload")
    );
    assert_eq!(
        first_error(&|_, p| {
            p[padding] = 1;
            p[offset..offset + 2].copy_from_slice(&nan);
        }),
        last_error("padding before the tensor is not zero")
    );
    assert_eq!(
        first_error(&|_, p| {
            p[offset..offset + 2].copy_from_slice(&nan);
            p.resize(p.len() + 64, 0);
        }),
        last_error("contains a non-finite value")
    );
    // テンソルは番号の順に確かめる
    assert_eq!(
        first_error(&|m, p| {
            let first = m["tensors"][1]["offset"].as_u64().unwrap() as usize;
            p[first..first + 2].copy_from_slice(&nan);
            m["tensors"][2]["length"] = json!(2);
        }),
        "invalid metadata: meta.tensors[1]: contains a non-finite value"
    );
}

#[test]
fn a_node_reports_its_first_error() {
    use ErrorKind::{Decode, UnsupportedFormat};
    assert_first_errors(&[
        (
            "an unknown key before the operator",
            |m| {
                m["nodes"][0]["zz"] = json!(1);
                m["nodes"][0]["op"] = json!("unknown_activation");
            },
            UnsupportedFormat,
            "unknown metadata key meta.nodes[0].zz (the model may need a newer reader)",
        ),
        (
            "the inputs before the output",
            |m| {
                m["nodes"][0]["inputs"][0] = json!({"value": 0, "tensor": 0});
                m["nodes"][0]["output"] = json!("x");
            },
            Decode,
            "invalid metadata: meta.nodes[0].inputs[0]: expected exactly one of \"value\" and \"tensor\"",
        ),
        (
            "the parameters object before the operator",
            |m| {
                m["nodes"][0]["params"] = json!("x");
                m["nodes"][0]["op"] = json!("unknown_activation");
            },
            Decode,
            "invalid metadata: meta.nodes[0].params: expected an object",
        ),
        (
            "nodes in order",
            |m| {
                m["nodes"][1]["zz"] = json!(1);
                m["nodes"][0]["op"] = json!("unknown_activation");
            },
            UnsupportedFormat,
            "meta.nodes[0].op: unknown operator \"unknown_activation\"",
        ),
        (
            "the stride before the padding",
            |m| {
                m["nodes"][0]["params"]["stride"] = json!([0, 1]);
                m["nodes"][0]["params"]["pad"] = json!([1]);
            },
            Decode,
            "invalid metadata: meta.nodes[0].params.stride[0]: must be at least 1",
        ),
        (
            "the activation before the groups",
            |m| {
                m["nodes"][0]["params"]["activation"] = json!("swish");
                m["nodes"][0]["params"]["groups"] = json!(0);
            },
            UnsupportedFormat,
            "meta.nodes[0].params.activation: unknown activation \"swish\"",
        ),
        (
            "the groups before an unknown parameter",
            |m| {
                m["nodes"][0]["params"]["zz"] = json!(1);
                m["nodes"][0]["params"]["groups"] = json!(0);
            },
            Decode,
            "invalid metadata: meta.nodes[0].params: groups must be at least 1",
        ),
        (
            "the pooling window before the stride",
            |m| {
                m["nodes"][3]["params"]["kernel"] = json!([0, 2]);
                m["nodes"][3]["params"]["stride"] = json!("x");
            },
            Decode,
            "invalid metadata: meta.nodes[3].params.kernel[0]: must be at least 1",
        ),
        (
            "the axis before the epsilon",
            |m| {
                m["nodes"][13]["params"]["axis"] = json!(99);
                m["nodes"][13]["params"]["epsilon"] = json!(-1.0);
            },
            Decode,
            "invalid metadata: meta.nodes[13].params.axis: 99 is larger than 8",
        ),
        (
            "the epsilon before an unknown parameter",
            |m| {
                m["nodes"][13]["params"]["zz"] = json!(1);
                m["nodes"][13]["params"]["epsilon"] = json!(0.0);
            },
            Decode,
            "invalid metadata: meta.nodes[13].params.epsilon: must be positive",
        ),
        (
            "the permutation before an unknown parameter",
            |m| {
                m["nodes"][12]["params"]["zz"] = json!(1);
                m["nodes"][12]["params"]["perm"] = json!([0, 0, 1]);
            },
            Decode,
            "invalid metadata: meta.nodes[12].params.perm: is not a permutation",
        ),
        (
            "the slice start before the step",
            |m| {
                m["nodes"][18]["params"]["start"] = json!("x");
                m["nodes"][18]["params"]["step"] = json!(0);
            },
            Decode,
            "invalid metadata: meta.nodes[18].params.start: expected a non-negative integer",
        ),
        (
            "the slice end before the step",
            |m| {
                m["nodes"][18]["params"]["end"] = json!({"sym": 5, "mul": 1, "add": 0, "div": 1});
                m["nodes"][18]["params"]["step"] = json!(0);
            },
            Decode,
            "invalid metadata: meta.nodes[18].params.end: refers to unknown symbol 5",
        ),
        (
            "the slice step before an unknown parameter",
            |m| {
                m["nodes"][18]["params"]["zz"] = json!(1);
                m["nodes"][18]["params"]["step"] = json!(0);
            },
            Decode,
            "invalid metadata: meta.nodes[18].params.step: must be at least 1",
        ),
    ]);
}

#[test]
fn the_recognition_section_reports_its_first_error() {
    use ErrorKind::{Decode, UnsupportedFormat};
    assert_first_errors(&[
        (
            "an unknown key before the input",
            |m| {
                m["recognition"]["zz"] = json!(1);
                m["recognition"]["input"]["color"] = json!("rgb");
            },
            UnsupportedFormat,
            "unknown metadata key meta.recognition.zz (the model may need a newer reader)",
        ),
        (
            "unknown keys in the order of their names",
            |m| {
                m["recognition"]["zz"] = json!(1);
                m["recognition"]["aa"] = json!(1);
            },
            UnsupportedFormat,
            "unknown metadata key meta.recognition.aa (the model may need a newer reader)",
        ),
        (
            "the color before an unknown key",
            |m| {
                m["recognition"]["input"]["zz"] = json!(1);
                m["recognition"]["input"]["color"] = json!("rgb");
            },
            UnsupportedFormat,
            "meta.recognition.input.color: unknown color conversion \"rgb\"",
        ),
        (
            "the color before the resize rule",
            |m| {
                m["recognition"]["input"]["color"] = json!("rgb");
                m["recognition"]["input"]["resize"] = json!("lanczos");
            },
            UnsupportedFormat,
            "meta.recognition.input.color: unknown color conversion \"rgb\"",
        ),
        (
            "the normalization before the pad value",
            |m| {
                m["recognition"]["input"]["normalize"]["zz"] = json!(1);
                m["recognition"]["input"]["pad_value"] = json!("x");
            },
            UnsupportedFormat,
            "unknown metadata key meta.recognition.input.normalize.zz \
             (the model may need a newer reader)",
        ),
        (
            "an unknown key before the graph input",
            |m| {
                m["recognition"]["input"]["zz"] = json!(1);
                m["recognition"]["input"]["channels"] = json!(4);
            },
            UnsupportedFormat,
            "unknown metadata key meta.recognition.input.zz (the model may need a newer reader)",
        ),
        (
            "the width limits before the output",
            |m| {
                m["symbols"][0]["max"] = json!(60);
                m["recognition"]["output"]["values"] = json!("scores");
            },
            Decode,
            "invalid metadata: meta.recognition.input: the width limits 8..=60 must be multiples of 8",
        ),
        (
            "the output values before the blank",
            |m| {
                m["recognition"]["output"]["values"] = json!("scores");
                m["recognition"]["output"]["blank"] = json!("x");
            },
            UnsupportedFormat,
            "meta.recognition.output.values: unknown output values \"scores\"",
        ),
        (
            "the blank before an unknown key",
            |m| {
                m["recognition"]["output"]["zz"] = json!(1);
                m["recognition"]["output"]["blank"] = json!("x");
            },
            Decode,
            "invalid metadata: meta.recognition.output.blank: expected a non-negative integer",
        ),
        (
            "the output before the classes",
            |m| {
                m["recognition"]["output"]["values"] = json!("scores");
                m["recognition"]["classes"][1] = json!("");
            },
            UnsupportedFormat,
            "meta.recognition.output.values: unknown output values \"scores\"",
        ),
        (
            "the entries before the blank",
            |m| {
                m["recognition"]["classes"][1] = Value::Null;
                m["recognition"]["classes"][2] = json!("");
            },
            Decode,
            "invalid metadata: meta.recognition.classes[2]: expected a non-empty string or null",
        ),
        (
            "the blank before the class count",
            |m| {
                m["recognition"]["classes"][1] = Value::Null;
                m["recognition"]["classes"].as_array_mut().unwrap().pop();
            },
            Decode,
            "invalid metadata: meta.recognition.classes: the blank class 0 must be the only null entry",
        ),
    ]);
}

#[test]
fn the_golden_section_reports_its_first_error() {
    use ErrorKind::{Decode, UnsupportedFormat};
    assert_first_errors(&[
        (
            "an unknown key before the tolerance",
            |m| {
                m["golden"]["zz"] = json!(1);
                m["golden"]["tolerance"]["abs"] = json!(-1.0);
            },
            UnsupportedFormat,
            "unknown metadata key meta.golden.zz (the model may need a newer reader)",
        ),
        (
            "an unknown key before the tolerance range",
            |m| {
                m["golden"]["tolerance"]["zz"] = json!(1);
                m["golden"]["tolerance"]["abs"] = json!(-1.0);
            },
            UnsupportedFormat,
            "unknown metadata key meta.golden.tolerance.zz (the model may need a newer reader)",
        ),
        (
            "the tolerance before the records",
            |m| {
                m["golden"]["tolerance"]["abs"] = json!(-1.0);
                m["golden"]["records"] = json!([]);
            },
            Decode,
            "invalid metadata: meta.golden.tolerance: needs abs >= 0 and 0 <= rel < 1",
        ),
        (
            "an unknown key before the width",
            |m| {
                m["golden"]["records"][0]["zz"] = json!(1);
                m["golden"]["records"][0]["width"] = json!(12);
            },
            UnsupportedFormat,
            "unknown metadata key meta.golden.records[0].zz (the model may need a newer reader)",
        ),
        (
            "the width before the output shape",
            |m| {
                m["golden"]["records"][0]["width"] = json!(12);
                m["golden"]["records"][0]["output_shape"] = json!([1, 5, 5]);
            },
            Decode,
            "invalid metadata: meta.golden.records[0].width: the width is not accepted by the model",
        ),
        (
            "the output shape before the frames",
            |m| {
                m["golden"]["records"][0]["output_shape"] = json!([1, 5, 5]);
                m["golden"]["records"][0]["top2"]
                    .as_array_mut()
                    .unwrap()
                    .pop();
            },
            Decode,
            "invalid metadata: meta.golden.records[0].output_shape: \
             does not match the model output [1, 4, 5]",
        ),
        (
            "the frame count before a frame",
            |m| {
                m["golden"]["records"][0]["top2"][0][0][0] = json!(9);
                m["golden"]["records"][0]["top2"]
                    .as_array_mut()
                    .unwrap()
                    .push(json!([]));
            },
            Decode,
            "invalid metadata: meta.golden.records[0].top2: 5 frames recorded for 4 output frames",
        ),
        (
            "records in order",
            |m| {
                m["golden"]["records"][1]["width"] = json!(12);
                m["golden"]["records"][0]["top2"][0][0][0] = json!(9);
            },
            Decode,
            "invalid metadata: meta.golden.records[0].top2[0][0][0]: class is out of range",
        ),
        (
            "the pairs in order",
            |m| {
                m["golden"]["records"][0]["top2"][0][0][1] = json!("x");
                m["golden"]["records"][0]["top2"][0][1][0] = json!(9);
            },
            Decode,
            "invalid metadata: meta.golden.records[0].top2[0][0][1]: expected a number",
        ),
        (
            "the classes before the margin",
            |m| {
                m["golden"]["records"][0]["top2"][0][0][1] = json!(0.0);
                m["golden"]["records"][0]["top2"][0][1][0] = json!(9);
            },
            Decode,
            "invalid metadata: meta.golden.records[0].top2[0][1][0]: class is out of range",
        ),
    ]);
}

#[test]
fn duplicate_keys_are_rejected_at_any_depth() {
    for (id, what, from, to) in [
        (1, "top level", "\"kind\":", "\"kind\":\"x\",\"kind\":"),
        (
            4,
            "nested",
            "\"tolerance\":{",
            "\"tolerance\":{\"abs\":1.0,",
        ),
        // 読み飛ばす節 (provenance) でも拒む
        (
            5,
            "ignored section",
            "\"license\":",
            "\"license\":\"x\",\"license\":",
        ),
    ] {
        let mut sections = split_sections(TINY);
        let section = &mut sections.iter_mut().find(|pair| pair.0 == id).unwrap().1;
        let text = std::str::from_utf8(section).unwrap();
        assert!(text.contains(from), "{what}");
        *section = text.replacen(from, to, 1).into_bytes();
        let bytes = build_sections(sections);
        let (kind, msg) = load_error(&bytes);
        assert_eq!(kind, ErrorKind::Decode, "{what}: {msg}");
        assert!(msg.contains("duplicate key"), "{what}: {msg}");
    }
}

#[test]
fn non_finite_weights_are_rejected() {
    let (meta, mut payload) = split(TINY);
    assert_eq!(meta["tensors"][0]["dtype"], "f16");
    assert_eq!(meta["tensors"][0]["offset"], 0);
    // f16 の NaN
    payload[..2].copy_from_slice(&0x7e00u16.to_le_bytes());
    let bytes = frame(meta, payload);
    let (kind, msg) = load_error(&bytes);
    assert_eq!(kind, ErrorKind::Decode);
    assert!(msg.contains("non-finite"), "{msg}");
}

#[test]
fn too_many_input_sizes_are_a_limit() {
    let (kind, msg) = load_error(&tiny_with(|m| {
        m["symbols"][0] = json!({"name": "W", "min": 1, "max": 5000, "multiple_of": 1});
    }));
    assert_eq!(kind, ErrorKind::LimitExceeded, "{msg}");
    assert!(msg.contains("5000 input sizes"), "{msg}");
}
