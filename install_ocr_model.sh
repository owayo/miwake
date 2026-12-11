#!/bin/sh
# Install the OCR models of a miwake release and its default set (recognition model, line detector
# and detector scale) into the model directory.
#
#   MIWAKE_MODEL_DIR        model directory (default: ~/Library/Application Support/miwake/models)
#   MIWAKE_OCR_MODEL        recognition model: default, v5 or v6
#   MIWAKE_OCR_RELEASE_URL  where the release files are (default: the latest release)
#
# Everything is downloaded and checked against SHA256SUMS before a file of the directory is
# replaced. If a replacement fails, the files that were already replaced are put back.
set -eu

base=${MIWAKE_OCR_RELEASE_URL:-https://github.com/owayo/miwake/releases/latest/download}
dir=${MIWAKE_MODEL_DIR-"$HOME/Library/Application Support/miwake/models"}
selected=miwake-ocr-ja-current.mwk
detector=miwake-det-db-small.mwk
set_asset=OCR-DEFAULT-SET.txt
set_file=miwake-ocr-default.txt

mkdir -p -- "$dir"
stage=$(mktemp -d "$dir/.miwake-install.XXXXXX")

finish() {
    status=$?
    for name in "$selected" "$detector" "$set_file"; do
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
    rm -f -- "$stage/SHA256SUMS" "$stage/OCR-DEFAULT.txt" "$stage/OCR-MODEL-FAMILY.txt"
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

# listed ASSET: whether SHA256SUMS names the release file.
listed() {
    awk -v name="$1" '$2 == name { found=1 } END { exit !found }' "$stage/SHA256SUMS"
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

read_marker() {
    want=$(expected "$1") || return 1
    fetch "$1" "$1" || return 1
    [ "$(checksum "$stage/$1")" = "$want" ] || fail "SHA-256 mismatch for $1"
    cat "$stage/$1"
}

# set_value KEY: the value of a key of the staged default set (empty when it has none).
set_value() {
    sed -n "s/^[[:space:]]*$1[[:space:]]*=[[:space:]]*//p" "$stage/new-$set_file" |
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

fetch SHA256SUMS SHA256SUMS

name=miwake-ocr-ja.mwk
requested=${MIWAKE_OCR_MODEL:-default}
case "$requested" in default|v5|v6) ;; *) fail 'MIWAKE_OCR_MODEL must be default, v5 or v6' ;; esac
if [ "$requested" != default ] && listed OCR-MODEL-FAMILY.txt; then
    family=$(read_marker OCR-MODEL-FAMILY.txt)
    [ "$requested" = "$family" ] || fail "This release contains $family. Select a release with $requested using MIWAKE_OCR_RELEASE_URL."
    requested=default
fi
case "$requested" in
    v5) ;;
    v6) name=miwake-ocr-ja-v6.mwk ;;
    default)
        if listed OCR-DEFAULT.txt; then
            name=$(read_marker OCR-DEFAULT.txt)
        fi ;;
esac
case "$name" in miwake-ocr-ja.mwk|miwake-ocr-ja-v6.mwk) ;; *) fail 'Unknown default OCR model' ;; esac
listed "$name" || fail "This release does not include $name. Select a release that includes it with MIWAKE_OCR_RELEASE_URL."

# The default set names the files as this installer installs them. A set that names other files
# belongs to a newer installer.
with_detector=0
if listed "$detector"; then with_detector=1; fi
with_set=0
if listed "$set_asset"; then
    with_set=1
    set_sum=$(expected "$set_asset")
    fetch "$set_asset" "new-$set_file"
    [ "$(checksum "$stage/new-$set_file")" = "$set_sum" ] || fail "SHA-256 mismatch for $set_asset"
    set_recognition=$(set_value recognition)
    set_detector=$(set_value detector)
    if [ "$set_recognition" != "$selected" ] || { [ -n "$set_detector" ] && [ "$set_detector" != "$detector" ]; }; then
        fail 'This installer cannot install the default OCR set of this release. Get the current installer.'
    fi
    if [ -n "$set_detector" ] && [ "$with_detector" -eq 0 ]; then
        fail "The default OCR set of this release names $detector, but the release does not have it"
    fi
    [ ! -d "$dir/$set_file" ] || fail "$dir/$set_file is a directory"
    if [ -f "$dir/$set_file" ] && [ "$(checksum "$dir/$set_file")" = "$set_sum" ]; then
        rm -f -- "$stage/new-$set_file"
    fi
elif [ -e "$dir/$set_file" ]; then
    fail "$dir has a default OCR set ($set_file), but this release has none. Install into another directory (MIWAKE_MODEL_DIR), or remove $set_file first."
fi

stage_file "$name" "$selected"
if [ "$with_detector" -eq 1 ]; then
    stage_file "$detector" "$detector"
fi

place "$selected"
if [ "$with_detector" -eq 1 ]; then
    place "$detector"
fi
if [ "$with_set" -eq 1 ]; then
    place "$set_file"
fi
