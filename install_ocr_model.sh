#!/bin/sh
# Install the OCR models of a miwake release and its default set (recognition model, line detector
# and detector scale) into the model directory.
#
#   MIWAKE_MODEL_DIR        model directory (default: the directory used by miwake recognize)
#   XDG_DATA_HOME           Linux data directory (default: ~/.local/share, must be absolute)
#   MIWAKE_OCR_RELEASE_URL  where the release files are (default: the latest release)
#
# Everything is downloaded and checked against SHA256SUMS before a file of the directory is
# replaced. If a replacement fails, the files that were already replaced are put back.
set -eu

base=${MIWAKE_OCR_RELEASE_URL:-}
if [ -z "$base" ]; then
    # Pin all downloads to the same tag even if a new release appears mid-install.
    latest=$(curl -fsSIL --retry 3 --connect-timeout 20 -o /dev/null -w '%{url_effective}' \
        https://github.com/owayo/miwake/releases/latest)
    base="https://github.com/owayo/miwake/releases/download/${latest##*/}"
fi
base=${base%/}
if [ "${MIWAKE_MODEL_DIR+set}" = set ]; then
    dir=${MIWAKE_MODEL_DIR:?must not be empty}
elif [ "$(uname -s)" = Darwin ]; then
    dir="$HOME/Library/Application Support/miwake/models"
else
    case "${XDG_DATA_HOME-}" in
        /*) dir="$XDG_DATA_HOME/miwake/models" ;;
        *)  dir="$HOME/.local/share/miwake/models" ;;
    esac
fi
recognition=miwake-ocr-ja.mwk
detector=miwake-det-db-small.mwk
set_asset=OCR-DEFAULT-SET.txt
set_file=miwake-ocr-default.txt

mkdir -p -- "$dir"
stage=$(mktemp -d "$dir/.miwake-install.XXXXXX")

finish() {
    status=$?
    for name in "$recognition" "$detector" "$set_file"; do
        if [ "$status" -ne 0 ]; then
            # Put the previous file back, or remove the file that did not exist before.
            if [ -e "$stage/old-$name" ]; then
                mv -f -- "$stage/old-$name" "$dir/$name"
            elif [ -e "$stage/placed-$name" ]; then
                rm -f -- "$dir/$name"
            fi
        fi
        rm -f -- "$stage/new-$name" "$stage/old-$name" "$stage/placed-$name"
    done
    rm -f -- "$stage/SHA256SUMS"
    rmdir -- "$stage"
    exit "$status"
}
trap finish EXIT
trap 'exit 1' HUP INT TERM

fail() {
    echo "$1" >&2
    exit 1
}

# fetch ASSET FILE: download a release file into the staging directory.
fetch() {
    curl -fsSL --retry 3 --connect-timeout 20 -o "$stage/$2" "$base/$1"
}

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

# stage_file ASSET NAME: download and check the release file that is installed as NAME, unless
# the directory already has the same file.
stage_file() {
    want=$(expected "$1")
    if [ -f "$dir/$2" ] && [ "$(checksum "$dir/$2")" = "$want" ]; then
        return 0
    fi
    [ ! -d "$dir/$2" ] || fail "$dir/$2 is a directory"
    fetch "$1" "new-$2"
    [ "$(checksum "$stage/new-$2")" = "$want" ] || fail "SHA-256 mismatch for $1"
}

# set_value KEY: the value of a key of the staged default set (empty when it has none).
set_value() {
    sed -n "s/^[[:space:]]*$1[[:space:]]*=[[:space:]]*//p" "$config" |
        tr -d '\r' | sed 's/[[:space:]]*$//'
}

# place NAME: move the staged file into the directory, keeping the previous file until the end.
place() {
    if [ ! -e "$stage/new-$1" ]; then
        printf 'Already installed: %s\n' "$dir/$1"
        return 0
    fi
    if [ -e "$dir/$1" ]; then
        mv -f -- "$dir/$1" "$stage/old-$1"
    fi
    : > "$stage/placed-$1"
    mv -f -- "$stage/new-$1" "$dir/$1"
    printf 'Installed: %s\n' "$dir/$1"
}

suffix=
version=$(printf '%s\n' "${base##*/}" | sed -nE 's/^v([0-9]+\.[0-9]+\.[0-9]+)$/\1/p')
if [ -n "$version" ]; then
    if fetch "SHA256SUMS-$version.txt" SHA256SUMS; then
        suffix="-$version"
    fi
fi
# Releases before versioned filenames and mirrors of those releases.
if [ -z "$suffix" ]; then fetch SHA256SUMS SHA256SUMS; fi

stage_file "${set_asset%.txt}$suffix.txt" "$set_file"
config="$dir/$set_file"
if [ -f "$stage/new-$set_file" ]; then config="$stage/new-$set_file"; fi
if [ "$(set_value recognition)" != "$recognition" ] || [ "$(set_value detector)" != "$detector" ]; then
    fail 'This installer requires a release with miwake-ocr-ja.mwk and miwake-det-db-small.mwk in its default set.'
fi
stage_file "${recognition%.mwk}$suffix.mwk" "$recognition"
stage_file "${detector%.mwk}$suffix.mwk" "$detector"

place "$recognition"
place "$detector"
place "$set_file"
