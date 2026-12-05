//! 画像の操作のメソッド ([`ImageExt`])。
//!
//! メソッドは `cargo xtask codegen` が操作の宣言 (`xtask/src/ops/`) から生成する
//! (`generated/image_ext.rs`)。名前の規則は次のとおり。
//!
//! - `name(必須の引数)`: 省略できる引数を既定値にする。
//! - `name_with(すべての引数)`: 省略できる引数がある操作にだけある。
//!
//! どのメソッドも、実装のクレート (miwake-ops など) の関数をそのまま呼ぶ。`crop` と `copy` は
//! [`Image`](miwake_core::Image) がもともと持つメソッドなので、ここには無い。

mod sealed {
    /// [`super::ImageExt`] を miwake の外で実装させないための印。
    pub trait Sealed {}

    impl Sealed for miwake_core::Image {}
}

#[path = "generated/image_ext.rs"]
mod generated;

pub use generated::ImageExt;
