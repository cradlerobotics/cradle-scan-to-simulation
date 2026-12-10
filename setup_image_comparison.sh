#!/usr/bin/env bash
set -Eeuo pipefail

handle_error() {
    local status=$?
    local line=$1
    trap - ERR
    printf 'ERROR: setup failed at line %s (exit status %s).\n' \
        "$line" "$status" >&2
    exit "$status"
}
trap 'handle_error "$LINENO"' ERR

fail() {
    printf 'ERROR: %s\n' "$1" >&2
    exit 1
}

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_COMMAND="python3.10"
REQUIREMENTS="$ROOT/requirements-image-comparison.txt"
VENV_DIR="$ROOT/.venv-image-comparison"
VENV_PYTHON="$VENV_DIR/bin/python"
DATA_DIR="$ROOT/data/image_comparison"
MANIFEST="$DATA_DIR/manifest.json"
CHECKSUMS="$DATA_DIR/SHA256SUMS"
ANALYSIS_SCRIPT="$ROOT/scripts/compare_real_sim_colab.py"

printf '%s\n' 'Setting up image-comparison environment...'

if [[ "$(uname -s)" != "Linux" ]]; then
    fail "This setup supports Ubuntu 22.04 on Linux."
fi

if [[ ! -r /etc/os-release ]]; then
    fail "Cannot identify this Linux distribution; Ubuntu 22.04 is required."
fi
# shellcheck disable=SC1091
. /etc/os-release
if [[ "${ID:-}" != "ubuntu" || "${VERSION_ID:-}" != "22.04" ]]; then
    fail "Detected ${PRETTY_NAME:-an unsupported Linux distribution}; Ubuntu 22.04 is required."
fi
printf 'Detected %s.\n' "$PRETTY_NAME"

if ! command -v "$PYTHON_COMMAND" >/dev/null 2>&1; then
    printf '%s\n' \
        'Python 3.10 is missing. Install it manually on Ubuntu 22.04 with:' \
        '  sudo apt update' \
        '  sudo apt install -y python3.10 python3.10-venv python3-pip' >&2
    exit 1
fi

PYTHON_VERSION="$("$PYTHON_COMMAND" -c 'import sys; print(".".join(map(str, sys.version_info[:3])))')"
if [[ "$PYTHON_VERSION" != 3.10.* ]]; then
    fail "Found Python $PYTHON_VERSION; Python 3.10 is required."
fi
printf 'Found Python %s.\n' "$PYTHON_VERSION"

if ! "$PYTHON_COMMAND" -c 'import venv' >/dev/null 2>&1; then
    printf '%s\n' \
        'The Python 3.10 venv module is missing. Install it manually with:' \
        '  sudo apt update' \
        '  sudo apt install -y python3.10-venv' >&2
    exit 1
fi
printf 'Python venv module is available.\n'

if [[ ! -f "$REQUIREMENTS" ]]; then
    fail "Dependency file not found: $REQUIREMENTS"
fi
if [[ ! -f "$MANIFEST" ]]; then
    fail "Experiment manifest not found: $MANIFEST"
fi
if [[ ! -f "$CHECKSUMS" ]]; then
    fail "Image checksum file not found: $CHECKSUMS"
fi
if [[ ! -f "$ANALYSIS_SCRIPT" ]]; then
    fail "Analysis script not found: $ANALYSIS_SCRIPT"
fi

if [[ -e "$VENV_DIR" ]]; then
    if [[ ! -f "$VENV_DIR/pyvenv.cfg" || ! -x "$VENV_PYTHON" ]]; then
        fail "Found an incomplete environment at $VENV_DIR; it was left untouched."
    fi
    if ! grep -qiE '^[[:space:]]*include-system-site-packages[[:space:]]*=[[:space:]]*false[[:space:]]*$' \
        "$VENV_DIR/pyvenv.cfg"; then
        fail "Existing environment at $VENV_DIR is not isolated (system site packages are enabled); it was left untouched."
    fi
    VENV_VERSION="$("$VENV_PYTHON" -c 'import sys; print(".".join(map(str, sys.version_info[:3])))')"
    if [[ "$VENV_VERSION" != 3.10.* ]]; then
        fail "Existing environment uses Python $VENV_VERSION, not Python 3.10; it was left untouched."
    fi
    printf 'Reusing isolated Python %s environment: %s\n' \
        "$VENV_VERSION" "$VENV_DIR"
else
    printf 'Creating isolated environment: %s\n' "$VENV_DIR"
    "$PYTHON_COMMAND" -m venv "$VENV_DIR"
fi

printf 'Installing dependencies from %s...\n' "$REQUIREMENTS"
"$VENV_PYTHON" -m pip install -r "$REQUIREMENTS"

MATPLOTLIB_VERSION="$("$VENV_PYTHON" -c 'from importlib.metadata import version; print(version("matplotlib"))')"
if [[ "$MATPLOTLIB_VERSION" != "3.7.5" ]]; then
    printf 'Selecting the validated Matplotlib version 3.7.5...\n'
    "$VENV_PYTHON" -m pip install "matplotlib==3.7.5"
fi

"$VENV_PYTHON" - "$VENV_DIR" <<'PY'
from importlib.metadata import version
from pathlib import Path
import sys

import cv2
import matplotlib
import numpy
import scipy
import skimage

environment = Path(sys.argv[1]).resolve()
if Path(sys.prefix).resolve() != environment:
    raise SystemExit(
        f"Python is not running from the requested virtual environment: "
        f"{sys.prefix}"
    )
if sys.version_info[:2] != (3, 10):
    raise SystemExit(
        f"Expected Python 3.10, found {sys.version.split()[0]}."
    )

expected_distributions = {
    "opencv-python": "4.10.0.84",
    "numpy": "1.26.4",
    "scipy": "1.11.4",
    "scikit-image": "0.22.0",
    "matplotlib": "3.7.5",
}
actual_distributions = {
    name: version(name)
    for name in expected_distributions
}
for name, expected in expected_distributions.items():
    actual = actual_distributions[name]
    if actual != expected:
        raise SystemExit(
            f"Version check failed for {name}: expected {expected}, "
            f"found {actual}."
        )
    print(f"Verified {name} {actual}.")

if cv2.__version__ != "4.10.0":
    raise SystemExit(
        f"Expected OpenCV 4.10.0, found {cv2.__version__}."
    )
if numpy.__version__ != "1.26.4":
    raise SystemExit(f"Unexpected NumPy version: {numpy.__version__}.")
if scipy.__version__ != "1.11.4":
    raise SystemExit(f"Unexpected SciPy version: {scipy.__version__}.")
if skimage.__version__ != "0.22.0":
    raise SystemExit(
        f"Unexpected scikit-image version: {skimage.__version__}."
    )
if matplotlib.__version__ != "3.7.5":
    raise SystemExit(
        f"Unexpected Matplotlib version: {matplotlib.__version__}."
    )

for module in (cv2, numpy, scipy, skimage, matplotlib):
    module_path = Path(module.__file__).resolve()
    if not module_path.is_relative_to(environment):
        raise SystemExit(
            f"{module.__name__} is not loaded from the isolated "
            f"environment: {module_path}"
        )
PY

CHECKSUM_COUNT="$(grep -cE '^[[:xdigit:]]{64}  images/[^/]+\.png$' "$CHECKSUMS" || true)"
if [[ "$CHECKSUM_COUNT" -ne 10 ]]; then
    fail "Expected checksums for exactly 10 published images; found $CHECKSUM_COUNT."
fi
printf 'Verifying all ten published image checksums...\n'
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
print("Verified experiment manifest (E01-E06, ten unique images).")
PY

printf 'Verified analysis script: %s\n' "$ANALYSIS_SCRIPT"
printf '%s\n' \
    'Setup complete. Activate the environment with:' \
    '  source .venv-image-comparison/bin/activate' \
    'Then run all six experiments with:' \
    '  bash run_image_comparison.sh'
