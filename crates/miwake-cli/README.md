# miwake-cli

![miwake](https://raw.githubusercontent.com/owayo/miwake/main/docs/images/app.png)

The `miwake` command converts images, finds templates and reads Japanese text.
Install the models once before using `recognize`.

```sh
cargo install --locked miwake-cli
miwake models install
miwake recognize page.png --format json
```

[CLI reference](https://github.com/owayo/miwake/blob/main/docs/reference/cli.md) · [OCR setup](https://github.com/owayo/miwake/blob/main/docs/ocr.md) · [Prebuilt binaries](https://github.com/owayo/miwake/releases) · [日本語](https://github.com/owayo/miwake/blob/main/docs/reference/cli.ja.md)
