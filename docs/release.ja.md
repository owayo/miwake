# miwake の配布

[English](release.md) · [README](../README.md#開発)

## 実行前の確認

`main` の CI が通ったら、[Release ワークフロー](https://github.com/owayo/miwake/actions/workflows/release.yml) の **Run workflow** で `main` を選びます。最初に `dry_run` で配布物を検証できます。

| 入力 | 動作 |
|---|---|
| `dry_run` | ビルド、モデルと配布物の検証、チェックサムの作成、モデルのインストール試験まで実行します。コミット、タグ、公開は行いません。 |
| `use_manifest_version` | `Cargo.toml` に記録した版を使います。版を更新済みのコミットにタグを付ける場合に選びます。 |
| `macos_runner` | macOS の両ターゲットをビルドするランナーを選びます。ARM のランナーが空いていなければ Intel を指定できます。 |

通常は、実行を開始した日本時間の年と月、100 から始まる月内連番で版を決めます。版の計算と、ワークスペース内の依存関係の更新は [release_version.py](../.github/scripts/release_version.py) が担当します。

## 配布物の検証

Linux と macOS は x86-64 と ARM64、Windows は x64 向けに CLI と Python wheel をビルドします。公開対象の Rust クレートは、パッケージに収めたソースからビルドできることを確かめます。

認識モデルは PP-OCRv6 medium の公式 ONNX に、特定のコミットで固定した漢字分類層の差分を適用して作ります。文字表は、公式 ONNX と同じ版の設定から取り出します。上流ファイル、差分、復元した ONNX、変換後の重み、MWK 全体の SHA-256 を[変換設定](../.github/model-inputs/pp-ocrv6-medium.json)と照合します。

ONNX Runtime で推論結果を検証した後、Rust で文字認識と行検出を試験します。配布する CLI と Python パッケージは [MWK モデル](model-format.ja.md) を Rust で実行します。配布物には認識モデルと行検出モデルを 1 つずつ、[既定の組](../.github/model-inputs/OCR-DEFAULT-SET.txt)を `OCR-DEFAULT-SET.txt` として添付します。

## パッケージの公開

チェックサムの照合とインストール試験が通ると、版の更新コミットと注釈付きタグをまとめて push します。たとえばコミットの件名は `chore(release): v26.12.120`、タグ名と GitHub Release のタイトルは `v26.12.120` です。コミットの本文には、版を揃えたパッケージとロックファイルの検証内容を記載します。版が更新済みならコミットは追加しません。

GitHub Release には[インストール手順](../.github/release-notes.md)と自動生成した変更点を載せます。アップロードしたファイルのダイジェストを確認してから公開します。

- PyPI には GitHub Release と同じ wheel をアップロードします。公開元に `release.yml` の環境 `PyPI` を登録してください。
- crates.io にはタグの Rust クレートを依存順に公開します。初回は対象を絞ったトークンを GitHub の環境 `crates-io` に登録します。初回公開後、各クレートに同じワークフローと環境を Trusted Publisher として登録すれば、初回用のトークンを削除できます。

Actions の `release-summary` で対象の版、検証したファイル数、各ジョブの結果を確認できます。公開が途中で止まった場合は、同じ実行の失敗したジョブだけを再実行してください。新たに **Run workflow** を実行すると、版更新後は次の版が採番されます。
