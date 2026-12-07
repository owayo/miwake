//! Python の値から Rust の値への変換。生成したコード (`generated/ops.rs`) と手で書いたクラスが使う。
//!
//! 型の誤りは組み込みの TypeError、型は合っているが値が誤り (範囲外の数、未知の名前) なら
//! `miwake.InvalidArgumentError` (ValueError の一種) にする。整数の引数は `__index__` を持つ値
//! (int、numpy の整数) を受け、bool は受けない。数の引数は int と float (と `__float__` を持つ値)
//! を受け、bool は受けない。
//!
//! 型は、値の取り出し (`operator.index`、`float()`、`os.fspath`、`iter`、buffer protocol) が
//! TypeError を投げたかで決め、取り出しが成功したかどうかでは決めない。範囲の外の整数は、
//! どんな大きさでも InvalidArgumentError で、float に入らない大きさの数も同じ。取り出しが投げた
//! ほかの例外 (`__index__` が投げた例外、解放した memoryview など) はそのまま返す
//! ([`basic::type_checked`])。
//!
//! [`basic`] は miwake のクラスを知らない変換で、`buffer` と `types` はここを直接使う。`objects` は
//! miwake のクラス (`Rect`、`Image`) とバイト列を受ける変換。どちらも `convert::*` の名前で使える。

pub(crate) mod basic;
mod objects;

pub(crate) use basic::*;
pub(crate) use objects::*;
