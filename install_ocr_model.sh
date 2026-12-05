#!/bin/sh
set -eu

name=miwake-ocr-ja.mwk
base=https://github.com/owayo/miwake/releases/latest/download
dir=${MIWAKE_MODEL_DIR-"$HOME/Library/Application Support/miwake/models"}
mkdir -p -- "$dir"
dest="$dir/$name"
stage=$(mktemp -d "$dir/.miwake-install.XXXXXX")
trap 'rm -f -- "$stage/SHA256SUMS" "$stage/$name"; rmdir -- "$stage"' EXIT
trap 'exit 1' HUP INT TERM

curl -fsSL --retry 3 --connect-timeout 20 -o "$stage/SHA256SUMS" "$base/SHA256SUMS"
want=$(awk -v name="$name" '$2 == name { print $1 }' "$stage/SHA256SUMS")
case "$want" in
    *[!0-9a-f]*|'') echo 'Invalid checksum for the OCR model' >&2; exit 1 ;;
esac
[ "${#want}" -eq 64 ] || { echo 'Expected one SHA-256 for the OCR model' >&2; exit 1; }

checksum() {
    shasum -a 256 < "$1" | cut -d ' ' -f 1
}

if [ -f "$dest" ] && [ "$(checksum "$dest")" = "$want" ]; then
    printf 'Already installed: %s\n' "$dest"
    exit 0
fi
curl -fsSL --retry 3 --connect-timeout 20 -o "$stage/$name" "$base/$name"
[ "$(checksum "$stage/$name")" = "$want" ] || { echo 'OCR model SHA-256 mismatch' >&2; exit 1; }
[ ! -d "$dest" ] || { echo 'The model path is a directory' >&2; exit 1; }
mv -f -- "$stage/$name" "$dest"
printf 'Installed: %s\n' "$dest"
