//! キーの順を保つ、小さな JSON の値と書き出し (JSON Schema 用)。
//!
//! serde_json の `Value` はキーを並べ替えるので、読みやすい順 (`op` を先頭に) で書くために使う。

/// JSON の値。
#[derive(Clone, Debug)]
pub enum J {
    Bool(bool),
    Int(i64),
    /// 数 (そのまま書く表記)。
    Num(String),
    Str(String),
    Arr(Vec<J>),
    Obj(Vec<(String, J)>),
}

impl J {
    /// 文字列。
    pub fn s(s: impl Into<String>) -> J {
        J::Str(s.into())
    }

    /// オブジェクト。
    pub fn obj<const N: usize>(entries: [(&str, J); N]) -> J {
        J::Obj(
            entries
                .into_iter()
                .map(|(k, v)| (k.to_string(), v))
                .collect(),
        )
    }

    /// オブジェクトに項目を足す。
    pub fn push(&mut self, key: &str, value: J) {
        match self {
            J::Obj(entries) => entries.push((key.to_string(), value)),
            _ => panic!("push on a non-object"),
        }
    }

    /// 2 字下げで書く (serde_json の `to_string_pretty` と同じ形)。
    pub fn pretty(&self) -> String {
        let mut out = String::new();
        self.write(0, &mut out);
        out.push('\n');
        out
    }

    fn write(&self, indent: usize, out: &mut String) {
        match self {
            J::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            J::Int(n) => out.push_str(&n.to_string()),
            J::Num(n) => out.push_str(n),
            J::Str(s) => out.push_str(&serde_json::to_string(s).expect("strings serialize")),
            J::Arr(items) if items.is_empty() => out.push_str("[]"),
            J::Obj(entries) if entries.is_empty() => out.push_str("{}"),
            J::Arr(items) => {
                out.push_str("[\n");
                for (i, item) in items.iter().enumerate() {
                    pad(indent + 1, out);
                    item.write(indent + 1, out);
                    out.push_str(if i + 1 < items.len() { ",\n" } else { "\n" });
                }
                pad(indent, out);
                out.push(']');
            }
            J::Obj(entries) => {
                out.push_str("{\n");
                for (i, (key, value)) in entries.iter().enumerate() {
                    pad(indent + 1, out);
                    out.push_str(&serde_json::to_string(key).expect("strings serialize"));
                    out.push_str(": ");
                    value.write(indent + 1, out);
                    out.push_str(if i + 1 < entries.len() { ",\n" } else { "\n" });
                }
                pad(indent, out);
                out.push('}');
            }
        }
    }
}

fn pad(indent: usize, out: &mut String) {
    for _ in 0..indent {
        out.push_str("  ");
    }
}
