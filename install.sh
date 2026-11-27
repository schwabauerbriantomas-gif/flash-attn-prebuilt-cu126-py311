#!/usr/bin/env bash
# Install prebuilt flash-attn 2.8.3.post1 (torch 2.13.0+cu126 / CUDA 12.6 / Python 3.11 / Linux x86_64)
# from the pip-installable wheel published on the GitHub release.
#
#   PYTHON=/path/to/venv/bin/python ./install.sh
#
# Every pre-flight check runs BEFORE the ~112 MB download so a wrong interpreter,
# wrong torch build or unsupported GPU fails fast with an actionable message.
set -euo pipefail

PYTHON="${PYTHON:-python3}"
WHEEL="flash_attn-2.8.3.post1+cu126torch2.13.0cxx11abiTRUE-cp311-cp311-linux_x86_64.whl"
WHEEL_SHA256="ef547dd0ad40de0ebfef9224b53145fd8ece1872c6990a5af37282046a9cc4af"
WHEEL_URL="https://github.com/schwabauerbriantomas-gif/flash-attn-prebuilt-cu126-py311/releases/download/v2.8.3/${WHEEL}"
TORCH_VERSION="2.13.0"
TORCH_CUDA="12.6"

die() { echo "ERROR: $*" >&2; exit 1; }

# --- pre-flight ----------------------------------------------------------------
[[ "$(uname -m)" == "x86_64" ]] || die "this build is x86_64 only (uname -m: $(uname -m))"
"$PYTHON" - <<'EOF' || exit 1
import sys
if sys.version_info[:2] != (3, 11):
    sys.exit(f"ERROR: this build is for Python 3.11 (cpython-311 ABI); {sys.version.split()[0]} is not compatible")
EOF
"$PYTHON" - <<EOF || exit 1
try:
    import torch
except ImportError:
    raise SystemExit("ERROR: torch is not installed in this interpreter. Install it first:\n"
                     "  $PYTHON -m pip install torch==${TORCH_VERSION}+cu${TORCH_CUDA/./} --index-url https://download.pytorch.org/whl/cu126")
if torch.__version__.split("+")[0] != "${TORCH_VERSION}":
    raise SystemExit(f"ERROR: this build is ABI-locked to torch ${TORCH_VERSION}, found {torch.__version__}")
if torch.version.cuda != "${TORCH_CUDA}":
    raise SystemExit(f"ERROR: this build needs torch with CUDA ${TORCH_CUDA} (libcudart.so.12); "
                     f"found torch {torch.__version__} / CUDA {torch.version.cuda}\n"
                     "  pip install torch==${TORCH_VERSION}+cu${TORCH_CUDA/./} --index-url https://download.pytorch.org/whl/cu126")
if torch.cuda.is_available():
    cc = torch.cuda.get_device_capability(0)
    if cc not in {(8, 0), (8, 6), (8, 9), (9, 0)}:
        raise SystemExit(f"ERROR: {torch.cuda.get_device_name(0)} (sm_{cc[0]}{cc[1]}) is not covered by this build "
                         "(kernels compiled for sm_80/sm_90 only: Ampere, Ada, Hopper)")
else:
    print("WARNING: no CUDA device visible to torch — installing anyway (kernel check skipped)")
EOF
"$PYTHON" -m pip --version >/dev/null 2>&1 || die "pip is required but '\$PYTHON -m pip' is not available"

# --- download + verify ---------------------------------------------------------
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
echo "Downloading ${WHEEL} (~112 MB)..."
curl -fL --retry 3 -o "${TMP}/${WHEEL}" "${WHEEL_URL}" \
  || die "download failed — is ${WHEEL} uploaded to the v2.8.3 release? (${WHEEL_URL})"
echo "${WHEEL_SHA256}  ${TMP}/${WHEEL}" | sha256sum -c - || die "SHA-256 mismatch: download corrupted or release asset changed"

# --- install -------------------------------------------------------------------
echo "Installing into $("$PYTHON" -c 'import sys; print(sys.prefix)') ..."
# --no-deps: torch was validated above; never let pip "fix" it by pulling another build.
"$PYTHON" -m pip install --no-deps --force-reinstall "${TMP}/${WHEEL}"

# --- verify --------------------------------------------------------------------
"$PYTHON" - <<'EOF'
import torch, flash_attn
from flash_attn import flash_attn_func
assert torch.cuda.is_available(), "CUDA device not visible to torch"
q = torch.randn(1, 128, 8, 64, dtype=torch.float16, device="cuda")
assert flash_attn_func(q, q, q).shape == q.shape
print(f"✅ flash-attn {flash_attn.__version__} works on {torch.cuda.get_device_name(0)} (torch {torch.__version__})")
EOF
