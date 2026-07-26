#!/bin/bash
# Install prebuilt flash-attn 2.8.3.post1 for torch 2.13.0+cu126 / Python 3.11
set -e

PYTHON=${PYTHON:-python3}
SITE=$($PYTHON -c "import site; print(site.getsitepackages()[0])")
VERSION="2.8.3.post1"
SO_FILE="flash_attn_2_cuda.cpython-311-x86_64-linux-gnu.so"
RELEASE_URL="https://github.com/schwabauerbriantomas-gif/flash-attn-prebuilt-cu126-py311/releases/download/v2.8.3"

echo "Installing flash-attn ${VERSION} to ${SITE}"
echo ""

# Create temp dir
TMPDIR=$(mktemp -d)
cd "$TMPDIR"

# Download the .so from GitHub Releases
echo "Downloading compiled kernel (394MB)..."
curl -L -o "${SO_FILE}" "${RELEASE_URL}/${SO_FILE}"

# Clone the Python package
echo "Downloading Python package..."
git clone --depth 1 https://github.com/schwabauerbriantomas-gif/flash-attn-prebuilt-cu126-py311.git repo
cp -r repo/prebuilt/flash_attn "${SITE}/"
cp -r "repo/prebuilt/flash_attn-${VERSION}.dist-info" "${SITE}/"
cp "${SO_FILE}" "${SITE}/"

# Cleanup
cd /
rm -rf "$TMPDIR"

# Verify
echo ""
echo "Verifying..."
$PYTHON -c "import flash_attn; print(f'flash-attn {flash_attn.__version__} installed successfully!')"

echo ""
echo "✅ Done!"
