# miwake

![miwake](https://raw.githubusercontent.com/owayo/miwake/main/docs/images/app.png)

Process images, locate templates and read Japanese text in Rust. The default
features include image codecs, template matching and JSON pipelines.

```rust
use miwake::prelude::*;

fn main() -> miwake::Result<()> {
    let image = miwake::open("photo.jpg")?;
    image.gray()?.save("gray.png")?;
    Ok(())
}
```

Enable `ocr` to recognize text with local models, or `model-install` to also
download the models from the matching release.

[Rust API](https://docs.rs/miwake/) · [Operations](https://github.com/owayo/miwake/blob/main/docs/reference/operations.md) · [OCR setup](https://github.com/owayo/miwake/blob/main/docs/ocr.md) · [日本語](https://github.com/owayo/miwake/blob/main/README.md)
