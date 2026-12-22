.DEFAULT_GOAL := help

BINARY_NAME := miwake
CARGO_FLAGS ?= --locked
ifeq ($(OS),Windows_NT)
INSTALL_PATH ?= $(USERPROFILE)/.local/bin
else
INSTALL_PATH ?= /usr/local/bin
endif
export INSTALL_PATH

# シェルで mise を有効にしていない場合も mise.toml の版を使う。
MISE_CANDIDATES ?= $(HOME)/.local/bin/mise /opt/homebrew/bin/mise /usr/local/bin/mise
NO_MISE_TARGETS := help
ifeq ($(SYSTEM_TOOLS),1)
RUN :=
else
ifndef MISE
ifeq ($(OS),Windows_NT)
MISE := $(if $(shell where.exe mise.exe 2>NUL),mise)
else
MISE := $(firstword $(shell command -v mise 2>/dev/null) $(wildcard $(MISE_CANDIDATES)))
endif
endif
ifeq ($(MISE),)
ifneq ($(filter-out $(NO_MISE_TARGETS),$(or $(MAKECMDGOALS),help)),)
$(error mise が見つかりません。https://mise.jdx.dev/ から導入するか、PATH のツールを使う場合は SYSTEM_TOOLS=1 を指定してください)
endif
endif
RUN := $(if $(MISE),$(MISE) exec --,)
endif

.PHONY: setup build release run test lint fmt fmt-check codegen-check check ci install uninstall clean help

setup: ## ツールチェーン (mise) と依存を取得する
ifneq ($(SYSTEM_TOOLS),1)
	$(MISE) install
endif
	$(RUN) cargo fetch $(CARGO_FLAGS)
	$(RUN) uv sync --locked --inexact --project tools/model-convert

build: ## デバッグ版をビルドする
	$(RUN) cargo build $(CARGO_FLAGS)

release: ## リリース版をビルドする
	$(RUN) cargo build --release $(CARGO_FLAGS)

run: ## デバッグ版を実行する (引数は ARGS="...")
	$(RUN) cargo run $(CARGO_FLAGS) -p miwake-cli -- $(ARGS)

test: ## テストを実行する
	$(RUN) cargo test $(CARGO_FLAGS)
	$(RUN) uv run --locked --project tools/model-convert pytest tools/model-convert/tests
	$(RUN) python -m unittest discover -s .github/scripts/tests

lint: ## clippy を警告ゼロで通す
	$(RUN) cargo clippy $(CARGO_FLAGS) --all-targets -- -D warnings

fmt: ## コードを整形する (書き換える)
	$(RUN) cargo fmt --all

fmt-check: ## 整形済みかを確かめる (書き換えない)
	$(RUN) cargo fmt --all -- --check

codegen-check: ## 生成した API とリファレンスが最新かを確かめる
	$(RUN) cargo xtask codegen --check

check: fmt-check codegen-check lint ## 整形と静的検査 (書き換えない)

ci: check test ## CI と同じ検査 (書き換えない)

# 同じディレクトリに一時ファイルを作り、コピーが済んでから入れ替える。
install: release ## リリース版を INSTALL_PATH (既定 /usr/local/bin) に入れる。Windows の既定は %USERPROFILE%/.local/bin
ifeq ($(OS),Windows_NT)
	$(RUN) python -c "import os, pathlib, shutil; dest = pathlib.Path(os.environ['INSTALL_PATH']) / '$(BINARY_NAME).exe'; dest.parent.mkdir(parents=True, exist_ok=True); tmp = dest.with_suffix('.exe.new'); shutil.copy2('target/release/' + dest.name, tmp); tmp.replace(dest)"
else
	@mkdir -p "$(INSTALL_PATH)"
	cp "target/release/$(BINARY_NAME)" "$(INSTALL_PATH)/$(BINARY_NAME).new"
	mv -f "$(INSTALL_PATH)/$(BINARY_NAME).new" "$(INSTALL_PATH)/$(BINARY_NAME)"
endif

uninstall: ## INSTALL_PATH から取り除く
ifeq ($(OS),Windows_NT)
	$(RUN) python -c "import os, pathlib; (pathlib.Path(os.environ['INSTALL_PATH']) / '$(BINARY_NAME).exe').unlink(missing_ok=True)"
else
	rm -f "$(INSTALL_PATH)/$(BINARY_NAME)"
endif

clean: ## ビルド成果物を消す
	$(RUN) cargo clean

ifeq ($(OS),Windows_NT)
define show_targets
powershell.exe -NoProfile -Command "[Console]::OutputEncoding = [Text.Encoding]::UTF8; Get-Content -Encoding UTF8 Makefile | Where-Object { $$_ -match '$(1)' } | ForEach-Object { '  {0,-16} {1}' -f ($$_ -split ':.*?## ', 2) }"
endef
else
define show_targets
awk -F ':.*## ' '/$(1)/ {printf "  %-16s %s\n", $$1, $$2}' Makefile
endef
endif

help: ## このヘルプを表示する
	@$(call show_targets,^[a-zA-Z0-9_-]+:.*?## )
	@echo "mise.toml でツールの版を固定しています。初回は make setup を実行してください。"
	@echo "GitHub Actions > Release > Run workflow"
