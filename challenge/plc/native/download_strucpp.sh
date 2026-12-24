#!/usr/bin/env bash
# Download, SHA-256 verify, and extract the pinned Autonomy-Logic STruC++ v1.0.0 Linux x64 release.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
URL="https://github.com/Autonomy-Logic/STruCpp/releases/download/v1.0.0/strucpp-linux-x64.tar.gz"
EXPECTED_SHA256="611bd8bfe1efed094e6daceef19c5473856c2389c29a5e1ea876aa528d70875a"

DEST="$SCRIPT_DIR/.strucpp"
TARBALL_ARG=""

usage() {
    cat <<EOF
Usage: $0 [--dest DIR] [--tarball PATH] [-h|--help]

Download (or verify an existing) Autonomy-Logic STruC++ v1.0.0 Linux x64 tarball,
check its exact SHA-256 digest, and extract it cleanly.

Options:
  --dest DIR       Extraction directory (default: \$SCRIPT_DIR/.strucpp)
  --tarball PATH   Use an already-downloaded tarball (still checks SHA-256; skips curl)
  -h, --help       Show this help message and exit
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dest)
            if [[ $# -lt 2 ]]; then
                echo "Error: --dest requires a directory argument" >&2
                exit 2
            fi
            DEST="$2"
            shift 2
            ;;
        --tarball)
            if [[ $# -lt 2 ]]; then
                echo "Error: --tarball requires a path argument" >&2
                exit 2
            fi
            TARBALL_ARG="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Error: unknown argument '$1'" >&2
            usage >&2
            exit 2
            ;;
    esac
done

compute_sha256() {
    local file_path="$1"
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$file_path" | awk '{print $1}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$file_path" | awk '{print $1}'
    else
        echo "Error: neither sha256sum nor shasum is available." >&2
        exit 1
    fi
}

TMP_TARBALL=""
cleanup() {
    if [[ -n "$TMP_TARBALL" && -f "$TMP_TARBALL" ]]; then
        rm -f "$TMP_TARBALL"
    fi
}
trap cleanup EXIT

if [[ -n "$TARBALL_ARG" ]]; then
    if [[ ! -f "$TARBALL_ARG" ]]; then
        echo "Error: tarball not found: $TARBALL_ARG" >&2
        exit 1
    fi
    TARBALL_PATH="$TARBALL_ARG"
else
    if ! command -v curl >/dev/null 2>&1; then
        echo "Error: curl is required to download STruC++." >&2
        exit 1
    fi
    TMP_TARBALL="$(mktemp)"
    echo "Downloading STruC++ v1.0.0 from $URL ..."
    curl -fsSL "$URL" -o "$TMP_TARBALL"
    TARBALL_PATH="$TMP_TARBALL"
fi

ACTUAL_SHA256="$(compute_sha256 "$TARBALL_PATH")"
if [[ "$ACTUAL_SHA256" != "$EXPECTED_SHA256" ]]; then
    echo "Error: SHA-256 mismatch for $TARBALL_PATH" >&2
    echo "  expected: $EXPECTED_SHA256" >&2
    echo "  actual:   $ACTUAL_SHA256" >&2
    exit 1
fi

if ! command -v tar >/dev/null 2>&1; then
    echo "Error: tar is required to extract STruC++." >&2
    exit 1
fi

mkdir -p "$DEST"
DEST_ABS="$(cd "$DEST" && pwd)"
EXTRACT_TMP="$(mktemp -d "$DEST_ABS/.extract.XXXXXX")"
cleanup_extract() {
    if [[ -n "${EXTRACT_TMP:-}" && -d "$EXTRACT_TMP" ]]; then
        rm -rf "$EXTRACT_TMP"
    fi
    cleanup
}
trap cleanup_extract EXIT

tar -xzf "$TARBALL_PATH" -C "$EXTRACT_TMP"

TMP_BIN="$EXTRACT_TMP/strucpp/strucpp"
TMP_INC="$EXTRACT_TMP/strucpp/runtime/include"
if [[ ! -x "$TMP_BIN" ]]; then
    echo "Error: extracted STruC++ binary is missing or not executable: $TMP_BIN" >&2
    exit 1
fi
if [[ ! -f "$TMP_INC/iec_types.hpp" ]]; then
    echo "Error: extracted STruC++ runtime header missing: $TMP_INC/iec_types.hpp" >&2
    exit 1
fi
if ! "$TMP_BIN" --version >/dev/null 2>&1; then
    echo "Error: extracted STruC++ binary failed to run: $TMP_BIN --version" >&2
    exit 1
fi

rm -rf "$DEST_ABS/strucpp"
mv "$EXTRACT_TMP/strucpp" "$DEST_ABS/strucpp"

BIN_PATH="$DEST_ABS/strucpp/strucpp"
INC_DIR="$DEST_ABS/strucpp/runtime/include"

if [[ ! -x "$BIN_PATH" ]]; then
    echo "Error: extracted STruC++ binary is missing or not executable: $BIN_PATH" >&2
    exit 1
fi

if [[ ! -f "$INC_DIR/iec_types.hpp" ]]; then
    echo "Error: extracted STruC++ runtime header missing: $INC_DIR/iec_types.hpp" >&2
    exit 1
fi

echo "STRUCPP=$BIN_PATH"
echo "STRUCPP_RUNTIME_DIR=$INC_DIR"
echo "bash challenge/plc/native/build_plc.sh --strucpp $BIN_PATH --runtime-include $INC_DIR"
