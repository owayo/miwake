#!/bin/sh
set -eu

name=miwake-ocr-ja.mwk
base=https://github.com/owayo/miwake/releases/latest/download
dir=${MIWAKE_MODEL_DIR-"$HOME/Library/Application Support/miwake/models"}
mkdir -p -- "$dir"
dest="$dir/miwake-ocr-ja-current.mwk"
stage=$(mktemp -d "$dir/.miwake-install.XXXXXX")
trap 'rm -f -- "$stage/SHA256SUMS" "$stage/OCR-DEFAULT.txt" "$stage/model"; rmdir -- "$stage"' EXIT
trap 'exit 1' HUP INT TERM

curl -fsSL --retry 3 --connect-timeout 20 -o "$stage/SHA256SUMS" "$base/SHA256SUMS"
expected() {
    sum=$(awk -v name="$1" '$2 == name { print $1 }' "$stage/SHA256SUMS")
    case "$sum" in *[!0-9a-f]*|'') echo "Invalid checksum for $1" >&2; return 1 ;; esac
    [ "${#sum}" -eq 64 ] || { echo "Expected one SHA-256 for $1" >&2; return 1; }
    printf '%s' "$sum"
}

checksum() {
    if command -v shasum >/dev/null 2>&1; then
        shasum -a 256 < "$1"
    else
        sha256sum < "$1"
    fi | cut -d ' ' -f 1
}

case "${MIWAKE_OCR_MODEL:-default}" in
    v5) name=miwake-ocr-ja.mwk ;;
    v6) name=miwake-ocr-ja-v6.mwk ;;
    default)
        if awk '$2 == "OCR-DEFAULT.txt" { found=1 } END { exit !found }' "$stage/SHA256SUMS"; then
            marker_sum=$(expected OCR-DEFAULT.txt)
            curl -fsSL --retry 3 --connect-timeout 20 -o "$stage/OCR-DEFAULT.txt" "$base/OCR-DEFAULT.txt"
            [ "$(checksum "$stage/OCR-DEFAULT.txt")" = "$marker_sum" ] || { echo 'Invalid default model checksum' >&2; exit 1; }
            name=$(cat "$stage/OCR-DEFAULT.txt")
        fi ;;
    *) echo 'MIWAKE_OCR_MODEL must be default, v5 or v6' >&2; exit 1 ;;
esac
case "$name" in miwake-ocr-ja.mwk|miwake-ocr-ja-v6.mwk) ;; *) echo 'Unknown default OCR model' >&2; exit 1 ;; esac
want=$(expected "$name")
if [ -f "$dest" ] && [ "$(checksum "$dest")" = "$want" ]; then
    printf 'Already installed: %s\n' "$dest"
    exit 0
fi
curl -fsSL --retry 3 --connect-timeout 20 -o "$stage/model" "$base/$name"
[ "$(checksum "$stage/model")" = "$want" ] || { echo 'OCR model SHA-256 mismatch' >&2; exit 1; }
[ ! -d "$dest" ] || { echo 'The model path is a directory' >&2; exit 1; }
mv -f -- "$stage/model" "$dest"
printf 'Installed: %s\n' "$dest"
