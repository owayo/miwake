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
- ルートの `cargo test` は Python と Ruby の拡張を対象に含めない。Python 拡張のビルドと適合試験は [Python ガイド](docs/python.md#development) を参照する。CI は、配布と同じ方法で作った wheel でこの試験を実行する。
- 実モデルを使う試験では、認識モデル `miwake-ocr-ja.mwk` のあるディレクトリを `MIWAKE_MODEL_DIR` に、検出モデルのファイルを `MIWAKE_TEST_DETECTOR` に指定して `cargo test --locked -- --ignored` を実行する。

## ヒストグラム

`cargo test --locked -p miwake-ops --lib stats::tests` で、16 ビットの全階調とビンの境界、切り抜き画像でのチャネルごとの NaN の扱い、スレッド数による結果の違いを確認する。
速度を比べるときは [開発ガイドの計測手順](docs/development.ja.md#ヒストグラムの計測) に従い、変更前後で同じベンチマークとビルド設定を使う。CSV はサンプル型、画像サイズ、ビン数に加えて `layout` ごとに集計する。

## テンプレート照合

`cargo test --locked -p miwake-match --lib pixel` で、同点の順序、しきい値、完全一致で探索を打ち切る条件を確認する。
小さなテンプレートの計測には `cargo run --locked --release -p miwake-match --example bench_ties -- pixel` を使う。末尾を `pixel_rms` に替えると同じ画像で両指標を比較できる。

スコアマップは `MIWAKE_THREADS=1` を設定し、`cargo run --locked --release -p miwake-match --example bench_pixel_map` で計測する。
同じベンチマークを変更前後で交互に 7 回ずつ実行し、画像のレイアウト、指標、画像とテンプレートの幅・高さごとに `us_per_map` の中央値を比べる。縦長と横長は別々に集計する。

## 設計判断の記録

重要な設計判断は `docs/adr/` に連番で追加し、[一覧](docs/adr/README.md) に番号、題名、状態、本文へのリンクを記載する。背景、採用理由、見送った案、影響、見直す条件を残す。方針を変更するときは以前の記録を残し、新旧の記録を相互にリンクする。
