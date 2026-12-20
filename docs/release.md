# Publishing miwake

[日本語](release.ja.md) · [README](../README.en.md#development)

## Before publishing

After CI passes on `main`, select **Run workflow** on the [Release workflow](https://github.com/owayo/miwake/actions/workflows/release.yml) and choose `main`. Use `dry_run` to verify the assets first.

| Input | Effect |
|---|---|
| `dry_run` | Build and check the packages and models, generate checksums and test model installation. Skip the commit, tag and publication. |
| `use_manifest_version` | Use the version in `Cargo.toml` to tag an existing version commit. |
| `macos_runner` | Select the runner for both macOS targets. Choose Intel when ARM runners are unavailable. |

By default, [release_version.py](../.github/scripts/release_version.py) uses the year and month when the run started in Japan and a counter starting at 100 each month. It updates the workspace version and internal dependencies together.

## Verifying the assets

Build the CLI and Python wheels for Linux and macOS on x86-64 and ARM64, and for Windows on x64. The workflow also checks that every publishable Rust crate builds from its packaged sources.

For recognition, the workflow applies a kanji classifier patch from a pinned commit to the official PP-OCRv6 medium ONNX graph. It extracts the character table from the matching upstream configuration. The [recognition recipe](../.github/model-inputs/pp-ocrv6-medium.json) pins the SHA-256 digests of the upstream files, patch, fine-tuned ONNX graph, converted weights and final MWK.

The workflow checks inference against ONNX Runtime and tests recognition and line detection in Rust. The distributed CLI and Python package run the [MWK models](model-format.md) in Rust. Each release includes one recognizer, one line detector and the [default set](../.github/model-inputs/OCR-DEFAULT-SET.txt) as `OCR-DEFAULT-SET.txt`.

## Publishing the packages

After the checksum and installation checks pass, the workflow pushes the version commit and annotated tag together. For example, the commit subject is `chore(release): v26.12.120`, and the tag and GitHub Release title are both `v26.12.120`. The commit body describes the workspace version changes and how the lockfile was verified. If the version is already committed, the workflow skips the commit.

The GitHub Release includes [installation instructions](../.github/release-notes.md) and automatically generated changes. The workflow verifies the uploaded digests before publishing.

- PyPI receives the same wheels as the GitHub Release. Register `release.yml` and its `PyPI` environment as the trusted publisher.
- The workflow publishes the tagged Rust crates to crates.io in dependency order. For the first publication, add a scoped token to the `crates-io` GitHub environment. Once the crates exist, configure their trusted publisher for the same workflow and environment. You can then remove the bootstrap token.

Check `release-summary` in Actions for the version, the number of verified files and the result of each job. If publication stops partway through, rerun only the failed jobs in the same run. Starting a new workflow after the version commit selects the next version.
