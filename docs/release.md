# Publishing miwake

[日本語](release.ja.md) · [Development](development.md)

## Before publishing

After CI passes on `main`, select **Run workflow** on the [Release workflow](https://github.com/owayo/miwake/actions/workflows/release.yml) and choose `main`. Use `dry_run` to verify the assets first.

Before selecting a version, Release checks the latest push or manual CI run for the exact commit on `main` selected at startup. All Linux and Windows jobs, including the wheel builds, must succeed. Unfinished or cancelled macOS jobs produce warnings. Missing or failed jobs block publication. If a documentation change skipped CI, run [CI](https://github.com/owayo/miwake/actions/workflows/ci.yml) manually on `main` and check the results before starting Release. Trial builds (`dry_run`) skip this check.

GitHub can report `failure` for the entire CI run when it cancels macOS jobs. In this case, Release proceeds only if every other job succeeded and the job records and annotations confirm that GitHub could not assign a runner to each cancelled job.

| Input | Effect |
|---|---|
| `dry_run` | Build and check the packages and models, generate checksums and test model installation. Skip the commit, tag and publication. |
| `use_manifest_version` | Use the current version only if HEAD is its untagged release commit. |

## Version and tag

The run start time in Japan determines the year and month. The monthly counter starts at 100. `prepare-release` rejects existing tags, updates the shared version and local dependencies, and runs `cargo update --workspace`. It compares both files with the changes produced by [release_version.py](../.github/scripts/release_version.py) for a trial build. Any other change fails the job.

Before building, the workflow pushes the release commit and annotated tag together with `git push --atomic`. The commit contains just one line, for example `chore(release): v26.12.120`. The tag name, annotation and release title are all `v26.12.120`. Subsequent jobs check out this tag. Only trial builds apply the planned version to the starting commit.

## Verifying the assets

CI and Release run `python .github/scripts/check_readmes.py` to create fresh archives with `cargo package` and check the packaged README of each publishable crate for relative links. Add `--allow-dirty` to check uncommitted changes locally.

Build and run the CLI on Linux x86-64 and ARM64 (GNU and musl), macOS Apple Silicon and Windows x64. Build, install and test Python wheels on all four glibc, macOS and Windows targets. The Linux wheels are built inside a [manylinux container](../.github/actions/build-wheel/action.yml) with glibc 2.28, checked for the matching tag in their file names, and also loaded in that container. CI builds the Linux wheels the same way and runs the tests of the Python extension with them. The workflow also checks that every publishable Rust crate builds from its packaged sources.

Each crate and wheel includes the same `LICENSE` and `LICENSE-APACHE-2.0` as the repository root. CLI archives and wheels also include `THIRD-PARTY-NOTICES.txt` with the copyright notices and license texts of their runtime dependencies for that target. When dependencies change, review the new licenses and texts, then run `python .github/scripts/licenses.py --update` to refresh the [expected SHA-256 digests](../.github/scripts/license-digests.json). Unreviewed license expressions, missing texts and digest mismatches stop the build.

For recognition, the workflow applies a patch with the fine-tuned weights from a pinned commit to the official PP-OCRv6 medium ONNX graph. It extracts the character table from the matching upstream configuration. The [recognition recipe](../.github/model-inputs/pp-ocrv6-medium.json) pins the SHA-256 digests of the upstream files, patch, fine-tuned ONNX graph, converted weights and final MWK.

The workflow checks inference against ONNX Runtime and tests recognition and line detection in Rust. The distributed CLI and Python package run the [MWK models](model-format.md) in Rust. Each release includes one recognizer, one line detector and the [default set](../.github/model-inputs/OCR-DEFAULT-SET.txt) as `OCR-DEFAULT-SET-<version>.txt`.

## Publishing the packages

[Asset verification](../.github/scripts/release_assets.py) checks the CLI archives, wheels, recognition model digest and settings. Models and settings carry the release version and also have gzip copies. The workflow creates `SHA256SUMS-<version>.txt`, installs the models from the local assets and compares the installed files with their originals.

The GitHub Release includes [installation instructions](../.github/release-notes.md) and automatically generated changes. Before publishing, the workflow checks that all uploads finished and that the filenames, sizes and SHA-256 digests match the local files.

- PyPI receives the same wheels as the GitHub Release. Register `release.yml` and its `PyPI` environment as the trusted publisher.
- The workflow publishes the tagged Rust crates to crates.io in dependency order. For the first publication, add a scoped token to the `crates-io` GitHub environment. Once the crates exist, configure their trusted publisher for the same workflow and environment. You can then remove the bootstrap token.

Check `release-summary` in Actions for the version, the number of verified files and the result of each job. If publication stops partway through, rerun only the failed jobs in the same run. Starting a new workflow after the version commit selects the next version.
