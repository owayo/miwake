#!/usr/bin/env bash
# 使い方: check_loop_alignment.sh LOG CRATE CRATE_TYPE TARGET
#
# .cargo/config.toml の rustflags は、RUSTFLAGS などの環境変数があると丸ごと使われないのに、ビルドは通る。
# 機械語を作る最後の crate の rustc の呼び出しを verbose のログから拾い、x86_64 では -align-loops=64 が付いた
# こと、測っていないほかのターゲットでは付いていないことを確かめる。呼び出しが見つからないときも失敗にする。
set -euo pipefail
log="$1" crate="$2" type="$3" target="$4"
calls=$(grep -F -- "--crate-name $crate " "$log" | grep -F -- "--crate-type $type " | grep -F -- "--target $target " || true)
if [[ "$target" == x86_64-* ]]; then
  wrong=$(grep -vcF -- '-C llvm-args=-align-loops=64' <<< "$calls" || true)
else
  wrong=$(grep -cF -- '-align-loops' <<< "$calls" || true)
fi
if [[ -z "$calls" || "$wrong" != 0 ]]; then
  echo "::error::${log##*/}: the rustc call for the $type crate $crate is missing or has the wrong loop alignment flag"
  exit 1
fi
