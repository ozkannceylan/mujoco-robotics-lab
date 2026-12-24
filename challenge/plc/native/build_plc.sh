#!/usr/bin/env bash
# Build the native C++ PLC runtime from challenge/plc/twincat/*.st using STruC++ and g++.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
ST_DIR="$REPO_ROOT/challenge/plc/twincat"
BUILD_DIR="$SCRIPT_DIR/build"

STRUCPP_ARG=""
RUNTIME_INC_ARG=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --strucpp)
            if [[ $# -lt 2 ]]; then
                echo "Error: --strucpp requires a path argument" >&2
                exit 2
            fi
            STRUCPP_ARG="$2"
            shift 2
            ;;
        --runtime-include)
            if [[ $# -lt 2 ]]; then
                echo "Error: --runtime-include requires a path argument" >&2
                exit 2
            fi
            RUNTIME_INC_ARG="$2"
            shift 2
            ;;
        -h|--help)
            echo "Usage: $0 [--strucpp PATH] [--runtime-include PATH]"
            exit 0
            ;;
        *)
            echo "Error: unknown argument '$1'" >&2
            exit 2
            ;;
    esac
done

resolve_strucpp() {
    if [[ -n "$STRUCPP_ARG" ]]; then
        echo "$STRUCPP_ARG"
        return 0
    fi
    if [[ -n "${STRUCPP:-}" ]]; then
        echo "$STRUCPP"
        return 0
    fi
    if command -v strucpp >/dev/null 2>&1; then
        command -v strucpp
        return 0
    fi
    local sibling="$REPO_ROOT/../twincat-tooling/bin/strucpp"
    if [[ -x "$sibling" ]]; then
        echo "$sibling"
        return 0
    fi
    return 1
}

if ! STRUCPP_BIN="$(resolve_strucpp)"; then
    echo "Error: strucpp compiler not found. Pass --strucpp PATH, set STRUCPP, or add strucpp to PATH." >&2
    exit 1
fi

if [[ ! -x "$STRUCPP_BIN" ]]; then
    echo "Error: strucpp binary is not executable: $STRUCPP_BIN" >&2
    exit 1
fi

if ! command -v g++ >/dev/null 2>&1; then
    echo "Error: g++ compiler not found on PATH." >&2
    exit 1
fi

STRUCPP_REAL="$(readlink -f "$STRUCPP_BIN")"
STRUCPP_DIR="$(dirname "$STRUCPP_REAL")"

resolve_runtime_include() {
    if [[ -n "$RUNTIME_INC_ARG" ]]; then
        echo "$RUNTIME_INC_ARG"
        return 0
    fi
    if [[ -n "${STRUCPP_RUNTIME_DIR:-}" ]]; then
        echo "$STRUCPP_RUNTIME_DIR"
        return 0
    fi
    local candidates=(
        "$STRUCPP_DIR/runtime/include"
        "$STRUCPP_DIR/../runtime/include"
        "$STRUCPP_DIR/../share/strucpp/runtime/include"
        "$STRUCPP_DIR/../dl/strucpp/strucpp/runtime/include"
    )
    local cand
    for cand in "${candidates[@]}"; do
        if [[ -f "$cand/iec_types.hpp" ]]; then
            readlink -f "$cand"
            return 0
        fi
    done
    return 1
}

if ! RUNTIME_INC="$(resolve_runtime_include)"; then
    echo "Error: STruC++ runtime include directory not found." >&2
    echo "Pass --runtime-include PATH, set STRUCPP_RUNTIME_DIR, or place headers under runtime/include relative to strucpp ($STRUCPP_DIR)." >&2
    exit 1
fi

if [[ ! -f "$RUNTIME_INC/iec_types.hpp" ]]; then
    echo "Error: runtime include directory missing iec_types.hpp: $RUNTIME_INC" >&2
    exit 1
fi

for st_file in GVL_IO.st FB_ESTOP1.st FB_SpeedAndSensorMonitor.st FB_CommitGuard.st MAIN.st; do
    if [[ ! -f "$ST_DIR/$st_file" ]]; then
        echo "Error: missing ST source file: $ST_DIR/$st_file" >&2
        exit 1
    fi
done

mkdir -p "$BUILD_DIR"

echo "STruC++: $("$STRUCPP_BIN" --version | head -n 1)"
echo "g++: $(g++ --version | head -n 1)"
echo "Runtime headers: $RUNTIME_INC"

"$STRUCPP_BIN" \
    "$ST_DIR/GVL_IO.st" \
    "$ST_DIR/FB_ESTOP1.st" \
    "$ST_DIR/FB_SpeedAndSensorMonitor.st" \
    "$ST_DIR/FB_CommitGuard.st" \
    "$ST_DIR/MAIN.st" \
    -o "$BUILD_DIR/gen.cpp"

g++ -std=c++17 -O2 -I"$BUILD_DIR" -I"$RUNTIME_INC" \
    "$SCRIPT_DIR/plc_server.cpp" "$BUILD_DIR/gen.cpp" \
    -o "$BUILD_DIR/plc_runtime"

OUT_BIN="$BUILD_DIR/plc_runtime"
OUT_SIZE="$(wc -c < "$OUT_BIN" | tr -d '[:space:]')"
echo "Built: $OUT_BIN ($OUT_SIZE bytes)"
