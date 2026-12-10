#!/usr/bin/env bash
set -Eeuo pipefail

handle_error() {
    local status=$?
    local line=$1
    trap - ERR
    printf 'ERROR: image-comparison run failed at line %s (exit status %s).\n' \
        "$line" "$status" >&2
    exit "$status"
}
trap 'handle_error "$LINENO"' ERR

fail() {
    printf 'ERROR: %s\n' "$1" >&2
    exit 1
}

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$ROOT/.venv-image-comparison"
VENV_PYTHON="$VENV_DIR/bin/python"
DATA_DIR="$ROOT/data/image_comparison"
MANIFEST="$DATA_DIR/manifest.json"
CHECKSUMS="$DATA_DIR/SHA256SUMS"
ANALYSIS_SCRIPT="$ROOT/scripts/compare_real_sim_colab.py"
RESULTS_DIR="$ROOT/results/image_comparison"

if [[ "$(uname -s)" != "Linux" ]]; then
    fail "Image-comparison runs are supported on Linux."
fi
if [[ ! -f "$VENV_DIR/pyvenv.cfg" || ! -x "$VENV_PYTHON" ]]; then
    fail "Virtual environment not found. Run: bash setup_image_comparison.sh"
fi
if ! grep -qiE '^[[:space:]]*include-system-site-packages[[:space:]]*=[[:space:]]*false[[:space:]]*$' \
    "$VENV_DIR/pyvenv.cfg"; then
    fail "The virtual environment is not isolated. Run setup_image_comparison.sh in a clean repository clone."
fi
if [[ ! -d "$DATA_DIR/images" || ! -f "$MANIFEST" || ! -f "$CHECKSUMS" ]]; then
    fail "The approved image dataset or its manifest/checksum file is missing."
fi
if [[ ! -f "$ANALYSIS_SCRIPT" ]]; then
    fail "Analysis script not found: $ANALYSIS_SCRIPT"
fi

printf 'Verifying approved image dataset in %s...\n' "$DATA_DIR"
(
    cd -- "$DATA_DIR"
    sha256sum --check SHA256SUMS
)

"$VENV_PYTHON" - "$MANIFEST" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as file:
    manifest = json.load(file)

expected = ["E01", "E02", "E03", "E04", "E05", "E06"]
if list(manifest.get("experiments", {})) != expected:
    raise SystemExit("Manifest must contain experiments E01 through E06 in order.")
if len(manifest.get("images", {})) != 10:
    raise SystemExit("Manifest must record checksums for ten unique images.")
PY

printf 'Running all six experiments...\n'
"$VENV_PYTHON" "$ANALYSIS_SCRIPT"
printf 'Success. Results are in: %s\n' "$RESULTS_DIR"
