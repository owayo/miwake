# miwake-ocr

![miwake](https://raw.githubusercontent.com/owayo/miwake/main/docs/images/app.png)

Recognize horizontal and vertical Japanese text in Rust. Use `Engine::load_default`
to load the installed models. An engine can read a full page or just the lines
you specify.

Models are distributed separately. Enable the `model-install` feature to call
`miwake_ocr::install_models(None)`, or follow the
[manual installation instructions](https://github.com/owayo/miwake/blob/main/docs/ocr.md).
Recognition runs locally.

[Rust API](https://docs.rs/miwake-ocr/) · [Model format](https://github.com/owayo/miwake/blob/main/docs/model-format.md) · [日本語](https://github.com/owayo/miwake/blob/main/docs/ocr.ja.md)
