# miwake の開発と検証

ルートで `mise install` を実行し、以下のコマンドは mise が有効なシェルで実行する。
有効でなければ各コマンドの先頭に `mise exec --` を付ける。
モデル変換器の `tools/model-convert/pyproject.toml` は Python 3.14 系を要求する。

## 変更の確認

```sh
cargo fmt --all --check
cargo xtask codegen --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
uv run --locked --project tools/model-convert pytest tools/model-convert/tests
python -m unittest discover -s .github/scripts/tests
```

- 画像操作の定義は `xtask/src/ops/` にある。定義を変えたら `cargo xtask codegen` で各言語の API とリファレンスを再生成し、差分を確認する。
- ルートの `cargo test` は Python と Ruby の拡張を対象に含めない。Python 拡張のビルドと適合試験は [Python ガイド](docs/python.md#development) を参照する。
- 実モデルを使う試験では、認識モデル `miwake-ocr-ja.mwk` のあるディレクトリを `MIWAKE_MODEL_DIR` に、検出モデルのファイルを `MIWAKE_TEST_DETECTOR` に指定して `cargo test --locked -- --ignored` を実行する。

## ヒストグラム

`cargo test --locked -p miwake-ops --lib stats::tests` でビンの境界、切り抜き画像、スレッド数による結果の違いを確認する。
速度を比べるときは [README の計測手順](README.ja.md#開発) に従い、同じビルド設定で変更前後を測る。
