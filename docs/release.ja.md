# miwake の配布

[English](release.md) · [開発ガイド](development.ja.md)

## 実行前の確認

`main` の CI が通ったら、[Release ワークフロー](https://github.com/owayo/miwake/actions/workflows/release.yml) の **Run workflow** で `main` を選びます。最初に `dry_run` で配布物を検証できます。

本番では版を決める前に、開始時の `main` と同じコミットに対する最新の CI（push または手動実行）を確認します。Linux と Windows の全ジョブ（wheel を含む）の成功が必要です。macOS だけが未完了または取り消しなら警告して進みますが、失敗やジョブの欠落は公開を止めます。文書だけの変更などで実行がなければ、[CI](https://github.com/owayo/miwake/actions/workflows/ci.yml) を `main` で手動実行し、結果を確認してから Release を開始してください。`dry_run` ではこの確認を省きます。

GitHub が macOS のジョブを取り消し、CI 全体を `failure` とすることがあります。この場合は、他の全ジョブが成功し、取り消された各ジョブの記録と注釈からランナーを確保できずに開始しなかったと確認できたときだけ、警告して進みます。

| 入力 | 動作 |
|---|---|
| `dry_run` | ビルド、モデルと配布物の検証、チェックサムの作成、モデルのインストール試験まで実行します。コミット、タグ、公開は行いません。 |
| `use_manifest_version` | `Cargo.toml` の版を使います。HEAD がその版の更新コミットで、まだタグを付けていない場合に限ります。 |

## 版とタグの確定

通常は実行を開始した日本時間の年月と、100 から始まる月内連番で版を決めます。`prepare-release` は同名のタグがあれば停止します。ワークスペースと内部依存の版を更新し、`cargo update --workspace` で `Cargo.lock` を同期します。[版更新スクリプト](../.github/scripts/release_version.py) が試行用に作る内容と比較し、外部依存などに差分があれば停止します。

本番はビルドに先立ち、版の更新コミットと注釈付きタグを `git push --atomic` でまとめて送ります。たとえばコミットは `chore(release): v26.12.120` の 1 行、タグ名・注釈・GitHub Release のタイトルはいずれも `v26.12.120` です。以後のジョブはこのタグを取得します。試行時だけ実行開始時のコミットに予定の版を適用します。[設計判断の記録](adr/0001-release-assets.md)

## 配布物の検証

CI と Release は `python .github/scripts/check_readmes.py` を実行します。このスクリプトは `cargo package` で公開対象のクレートを作り、各アーカイブに収めた README に相対リンクがないか確認します。手元で未コミットの変更を検査するときは `--allow-dirty` を付けます。

CLI は Linux の x86_64 と ARM64 で GNU 版と musl 版、macOS で Apple Silicon 版、Windows で x64 版を作ります。Python wheel は Linux の GNU 版 2 種と macOS、Windows の計 4 種です。Linux の wheel は glibc 2.28 の [manylinux のコンテナ](../.github/actions/build-wheel/action.yml)の中でビルドし、ファイル名のタグを検査します。各環境で CLI を起動し、wheel は仮想環境にインストールして、版とモデルの読み込みを確認します。Linux の wheel は、glibc 2.28 のコンテナでも読み込みます。CI も同じ手順で Linux の wheel を作り、Python 拡張の試験を実行します。公開対象の Rust クレートはパッケージに収めたソースからビルドします。

各クレートと wheel には、ルートと同じ `LICENSE` と `LICENSE-APACHE-2.0` を同梱します。CLI のアーカイブと wheel には、対象ごとの実行時依存から著作権表示とライセンス本文を集めた `THIRD-PARTY-NOTICES.txt` も入れます。依存を変更したときは、追加されたライセンスと本文を確認し、`python .github/scripts/licenses.py --update` で [照合用の SHA-256](../.github/scripts/license-digests.json) を更新してください。未確認のライセンス式、本文の欠落、照合値の不一致があれば処理が止まります。

認識モデルは PP-OCRv6 medium の公式 ONNX に、特定のコミットで固定した、追加学習した重みの差分を適用して作ります。文字表は、公式 ONNX と同じ版の設定から取り出します。上流ファイル、差分、復元した ONNX、変換後の重み、MWK 全体の SHA-256 を[変換設定](../.github/model-inputs/pp-ocrv6-medium.json)と照合します。

ONNX Runtime で推論結果を検証した後、Rust で文字認識と行検出を試験します。配布する CLI と Python パッケージは [MWK モデル](model-format.ja.md) を Rust で実行します。配布物には認識モデルと行検出モデルを 1 つずつ、[既定の組](../.github/model-inputs/OCR-DEFAULT-SET.txt)を `OCR-DEFAULT-SET-<バージョン>.txt` として添付します。

## パッケージの公開

[配布物の検査](../.github/scripts/release_assets.py)で CLI のアーカイブ、wheel、認識モデルの SHA-256、設定ファイルを確認します。モデルと設定には版を付け、個別の gzip 圧縮版も添付します。`SHA256SUMS-<バージョン>.txt` を作成した後、配布用のファイルからモデルをインストールし、元のファイルと照合します。

GitHub Release には[インストール手順](../.github/release-notes.md)と自動生成した変更点を載せます。すべてのアップロードが完了し、ファイル名、サイズ、SHA-256 が手元の配布物と一致したら公開します。

- PyPI には GitHub Release と同じ wheel をアップロードします。公開元に `release.yml` の環境 `PyPI` を登録してください。
- crates.io にはタグの Rust クレートを依存順に公開します。初回は対象を絞ったトークンを GitHub の環境 `crates-io` に登録します。初回公開後、各クレートに同じワークフローと環境を Trusted Publisher として登録すれば、初回用のトークンを削除できます。

Actions の `release-summary` で対象の版、検証したファイル数、各ジョブの結果を確認できます。公開が途中で止まった場合は、同じ実行の失敗したジョブだけを再実行してください。新たに **Run workflow** を実行すると、版更新後は次の版が採番されます。
