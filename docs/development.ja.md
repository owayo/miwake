# 開発

[README](../README.md) · [設計判断の記録](adr/README.md) · [English](development.md)

[mise](https://mise.jdx.dev/) を有効にし、リポジトリのルートで次のコマンドを実行します。GNU Make を含む開発ツールの版は [mise.toml](../mise.toml) に固定しています。

```bash
mise install
make setup
make ci
```

CI は、`make ci` に加えて、Python 拡張の Clippy と、配布と同じ方法で作った wheel の試験を実行します。手元で試す手順は [Python ガイドの「開発」](python.ja.md#開発) にあります。

`make` でコマンドの一覧を表示します。`make install` の既定のインストール先は Linux と macOS では `/usr/local/bin`、Windows では `%USERPROFILE%\.local\bin` です。

| コマンド | 説明 |
|---|---|
| `make setup` | ツールチェーン (mise) と依存を取得する |
| `make build` | デバッグ版をビルドする |
| `make release` | リリース版をビルドする |
| `make run` | デバッグ版を実行する (引数は ARGS="...") |
| `make test` | テストを実行する |
| `make lint` | clippy を警告ゼロで通す |
| `make fmt` | コードを整形する (書き換える) |
| `make fmt-check` | 整形済みかを確かめる (書き換えない) |
| `make codegen-check` | 生成した API とリファレンスが最新かを確かめる |
| `make check` | 整形と静的検査 (書き換えない) |
| `make ci` | CI と同じ検査 (書き換えない) |
| `make install` | リリース版を INSTALL_PATH に入れる（Windows の既定は `%USERPROFILE%\.local\bin`、ほかは `/usr/local/bin`） |
| `make uninstall` | INSTALL_PATH から取り除く |
| `make clean` | ビルド成果物を消す |
| `make help` | このヘルプを表示する |

画像操作は [xtask/src/ops/](../xtask/src/ops) で定義します。定義を変えたら `cargo xtask codegen` を実行し、生成物の差分もコミットしてください。生成したファイルは直接編集しません。

| 生成するもの | 出力先 |
|---|---|
| `ImageExt`、パイプラインの操作、JSON の型とスキーマ | `crates/miwake/src/generated/` |
| CLI のオプション | `crates/miwake-cli/src/generated/` |
| Python のメソッドと型スタブ | `bindings/python/src/generated/`、`bindings/python/python/miwake/_miwake.pyi` |
| 画像操作と CLI のリファレンス | `docs/reference/` |

`make test` は Rust、モデル変換器、配布用スクリプトを試験します。モデル変換器には `mise.toml` で指定した Python 3.14 系を使います。[適合試験](../conformance/README.md)の入力と期待値は Rust と Python で共通です。Python 拡張のビルドと試験は [Python ガイド](python.ja.md#開発) の手順で別途実行します。

## ヒストグラムの計測

`cargo run --locked --profile test -p miwake-ops --example bench_histogram` でヒストグラムの集計時間を測れます。整数の RGB 画像ではサイズとビン数を変え、512×256 の画像では `u8`、`u16`、`f32` のそれぞれでグレースケール、アルファ付きグレースケール、RGB、RGBA を比較します。

毎回同じ入力を使い、1 スレッドで実行します。画像の生成と初回の呼び出しを除き、CSV の `us_per_call` に 1 回あたりの平均時間をマイクロ秒で出力します。サンプル型、画像サイズ、ビン数、`layout` が同じ行をまとめ、7 回分の中央値を比較してください。

x86_64 では、[`.cargo/config.toml`](../.cargo/config.toml) でループの先頭を 64 バイト境界にそろえています (`-C llvm-args=-align-loops=64`)。そろえないと、画素ごとの狭いループの速さが実行ファイルの中の位置で変わり (Zen 3 の CPU で測定)、関係のない変更で速くも遅くもなります ([#28](https://github.com/owayo/miwake/issues/28))。環境変数 `RUSTFLAGS` を設定するとこのフラグは外れるので、フラグを足すときは `CARGO_TARGET_<TRIPLE>_RUSTFLAGS` を使います。miwake に依存するプロジェクトのビルドには引き継がれません。同じにするには、この表をそのプロジェクトの Cargo の設定に書きます。

## OCR のサンプル

`cargo build --locked --release -p miwake-cli --examples` で OCR のサンプルをビルドできます。

`recognize_batch MODEL_DIR THREADS` は標準入力から画像パスの JSON 配列を受け取り、同じ順序で認識結果の配列を返します。

`prepare_inputs PATHS.json OUTPUT_DIR` は既定のモデルを使い、行ごとにリトルエンディアンの float32 テンソルを書き出します。モデルの場所は `MIWAKE_MODEL_DIR` で指定できます。出力先に作る目録には、ファイル名、NCHW 形式の形状、文字の向き、内容の幅、矩形 `[left, top, right, bottom]` が入ります。右端と下端は含みません。`PATHS.json` の各要素には、行を検出する画像のパスか、`recognize --regions` と同じ形式で領域を指定した `{"image": PATH, "regions": [...]}` を渡します。

## 配布

配布する場合は [GitHub Actions の Release](https://github.com/owayo/miwake/actions/workflows/release.yml) で **Run workflow** を選びます。[モデルの検証とパッケージの公開手順](release.ja.md)
