# miwake の開発と検証

開発ツールの版はルートの `mise.toml` に固定する。`mise install` の後に `make setup` を実行する。
開発コマンドは `make help` で確認する。mise が有効でなければ各コマンドの先頭に `mise exec --` を付ける。
モデル変換器の `tools/model-convert/pyproject.toml` は Python 3.14 系を要求する。

## 変更の確認

```bash
make ci
```

- `make check` で整形、生成物の差分、Clippy を確認する。`make test` で Rust、モデル変換器、配布用スクリプトの試験を実行する。`make ci` は両方を実行する。
- 画像操作の定義は `xtask/src/ops/` にある。定義を変えたら `cargo xtask codegen` で各言語の API とリファレンスを再生成し、差分を確認する。
- ルートの `cargo test` は Python と Ruby の拡張を対象に含めない。Python 拡張のビルドと適合試験は [Python ガイド](docs/python.md#development) を参照する。
- 実モデルを使う試験では、認識モデル `miwake-ocr-ja.mwk` のあるディレクトリを `MIWAKE_MODEL_DIR` に、検出モデルのファイルを `MIWAKE_TEST_DETECTOR` に指定して `cargo test --locked -- --ignored` を実行する。

## ヒストグラム

`cargo test --locked -p miwake-ops --lib stats::tests` でビンの境界、切り抜き画像、スレッド数による結果の違いを確認する。
速度を比べるときは [README の計測手順](README.md#ヒストグラムの計測) に従い、同じビルド設定で変更前後を測る。
