# flash-attn prebuilt — torch 2.13.0+cu126 · Python 3.11 · Linux x86_64

Prebuilt **[flash-attn 2.8.3.post1](https://github.com/Dao-AILab/flash-attention/releases/tag/v2.8.3)** for the combination
**PyTorch 2.13.0+cu126 / CUDA 12.6 / Python 3.11 / Linux x86_64**.

> ⚠️ This combination has no official wheel on PyPI or on the [flash-attention releases page](https://github.com/Dao-AILab/flash-attention/releases)
> (checked 2026-11-27: upstream `v2.8.3` ships torch 2.4–2.10, `v2.8.3.post2` ships torch 2.4–2.8). PyPI only publishes the sdist, so
> `pip install flash-attn` on this combination compiles from source: with build isolation it fails at once (`No module named 'torch'`),
> without it takes ~2.5 h with `MAX_JOBS=1` on a 16 GB machine and needs a CUDA 12.6 toolkit.

## What you get

A pip-installable wheel (~112 MiB) attached to the [v2.8.3 release](https://github.com/schwabauerbriantomas-gif/flash-attn-prebuilt-cu126-py311/releases/tag/v2.8.3),
plus this repo with the installer, a smoke test and a reference copy of the Python package.

| Component | Version |
|-----------|---------|
| flash-attn | **2.8.3.post1** (upstream tag `v2.8.3`, commit `060c9188`) |
| PyTorch | **2.13.0+cu126** (C++11 ABI = TRUE) |
| CUDA | **12.6** (`libcudart.so.12`) |
| Python | **3.11** (`cpython-311` ABI) |
| Platform | Linux **x86_64**, glibc ≥ 2.32 (Ubuntu 22.04 / Debian 12 or newer) |
| GPU support | **Ampere, Ada and Hopper only** — see the matrix below |

### GPU compatibility (read this first)

The CUDA kernels were compiled for **`sm_80` and `sm_90` only, with no PTX** (verified by scanning the fatbin: 144 cubins, 72 per arch).
SASS is forward-compatible inside one major compute capability, so:

| Runs native SASS | Runs `sm_80` SASS (binary-compatible) | ❌ Not supported |
|---|---|---|
| A100 (sm_80) · H100 / H200 (sm_90) | RTX 30xx (sm_86) · RTX 40xx (sm_89) · A10 / A40 / L4 / L40S | RTX 50xx (sm_120) · B200 (sm_100) · T4 / RTX 20xx (sm_75) · V100 (sm_70) |

Unsupported GPUs fail with `CUDA error: no kernel image is available for execution on the device`. For Blackwell use the CuTe-DSL
backend (`flash_attn.cute`, pure Python, included in the package) or a CUDA ≥ 12.8 build.

## Install

### Prerequisite: the *right* torch

The binary is ABI-locked to `torch 2.13.0+cu126`. Note that `pip install torch==2.13.0` from PyPI gives you the **CUDA 13** build,
which fails later with `ImportError: libcudart.so.12`. Install the cu126 build explicitly:

```bash
pip install torch==2.13.0+cu126 --index-url https://download.pytorch.org/whl/cu126
```

With `uv pip`, run that command on its own (no `--extra-index-url https://pypi.org/simple` in the same call): uv's default
`first-index` strategy hides the `+cu126` build as soon as PyPI also lists `torch`, and you end up with the CUDA 13 build.

### Option A — pip (recommended)

```bash
pip install https://github.com/schwabauerbriantomas-gif/flash-attn-prebuilt-cu126-py311/releases/download/v2.8.3/flash_attn-2.8.3.post1+cu126torch2.13.0cxx11abiTRUE-cp311-cp311-linux_x86_64.whl
```

The wheel declares `torch==2.13.0+cu126`, so pip refuses an incompatible environment up front instead of failing at import.
`pip uninstall flash-attn` removes it cleanly.

### Option B — install script

Pre-checks Python / torch / CUDA / GPU, downloads the wheel, verifies the SHA-256, installs and runs a forward pass:

```bash
curl -fsSL https://raw.githubusercontent.com/schwabauerbriantomas-gif/flash-attn-prebuilt-cu126-py311/main/install.sh | bash
# or, inside a venv after cloning:
PYTHON=/path/to/venv/bin/python ./install.sh
```

### Option C — manual copy (no pip)

```bash
SITE=$(python -c "import site; print(site.getsitepackages()[0])")
curl -fL -o flash_attn_2_cuda.cpython-311-x86_64-linux-gnu.so \
  https://github.com/schwabauerbriantomas-gif/flash-attn-prebuilt-cu126-py311/releases/download/v2.8.3/flash_attn_2_cuda.cpython-311-x86_64-linux-gnu.so
echo "335e1c4de4deb03812c48ab02243e9fc90e1522de84c77639006c244e8893a5e  flash_attn_2_cuda.cpython-311-x86_64-linux-gnu.so" | sha256sum -c -
cp -r prebuilt/flash_attn prebuilt/hopper "$SITE/"
cp flash_attn_2_cuda.cpython-311-x86_64-linux-gnu.so "$SITE/"
```

Works without pip, and `pip uninstall flash-attn` still removes it through the copied `dist-info` — but there are no
pre-flight checks (Python/torch/CUDA/GPU) and pip can neither upgrade nor repair it. Prefer A or B.

## Verify

```python
import torch, flash_attn
from flash_attn import flash_attn_func

assert torch.__version__.startswith("2.13.0+cu126"), torch.__version__
print(flash_attn.__version__)                 # 2.8.3.post1+cu126torch2.13.0cxx11abiTRUE

q = torch.randn(1, 128, 8, 64, dtype=torch.float16, device="cuda")
out = flash_attn_func(q, q, q)
print(out.shape)                              # torch.Size([1, 128, 8, 64])
```

For the full check (fp16/bf16 forward against SDPA, backward, varlen, kv-packed):

```bash
python tests/smoke_test.py
```

## Build info

- **Source**: [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention) `v2.8.3` → `060c9188beec3a8b62b33a3bfa6d5d2d44975fab` (PyPI sdist `flash_attn-2.8.3.post1.tar.gz`)
- **Build env**: WSL2 Ubuntu 24.04 (host compiler GCC 13.3.0), Python 3.11, torch 2.13.0+cu126, CUDA toolkit 12.6, `MAX_JOBS=1`, RTX 3090
- **Arch flags**: upstream defaults → `-gencode arch=compute_80,code=sm_80` and `arch=compute_90,code=sm_90`
  (`sm_100` / `sm_120` require CUDA ≥ 12.8, so they were not built)
- **Runtime link requirements** (from `readelf -d` / `objdump -T`): `libtorch_python.so`, `libtorch_cuda.so`, `libtorch_cpu.so`,
  `libc10.so`, `libc10_cuda.so`, `libcudart.so.12`, `libstdc++.so.6` (GLIBCXX ≤ 3.4.21), glibc ≤ 2.32
- **ELF BuildID**: `b6755215c01229a64b51e00992c9cb578182076d`
- **`.so`**: 412 114 824 bytes (393 MiB) · SHA-256 `335e1c4de4deb03812c48ab02243e9fc90e1522de84c77639006c244e8893a5e` — identical to the entry in the wheel `RECORD`
- **`.whl`**: 117 141 575 bytes (112 MiB) · SHA-256 `ef547dd0ad40de0ebfef9224b53145fd8ece1872c6990a5af37282046a9cc4af` — assembled from hash-verified parts with `tools/repack_wheel.py` (deterministic: two runs give identical bytes)

### Reproduce the build

Recipe for a from-scratch build (~2.5 h on a Ryzen 5 3400G; needs `nvcc` from CUDA 12.6 on `PATH`):

```bash
uv venv --python 3.11 fa-env && source fa-env/bin/activate
uv pip install torch==2.13.0+cu126 --index-url https://download.pytorch.org/whl/cu126
uv pip install psutil packaging ninja setuptools wheel
FLASH_ATTN_FORCE_BUILD=TRUE FLASH_ATTN_LOCAL_VERSION=cu126torch2.13.0cxx11abiTRUE MAX_JOBS=1 \
  pip wheel --no-build-isolation --no-deps -w dist "flash-attn==2.8.3.post1" --no-binary flash-attn
pip install --no-deps dist/flash_attn-*.whl && python tests/smoke_test.py
```

`FLASH_ATTN_CUDA_ARCHS` (default `80;90;100;120`) controls the `-gencode` list; with CUDA 12.6 only `80` and `90` apply.

## Why this exists

Compiled to run [microsoft/Mage-Flow](https://huggingface.co/microsoft/Mage-Flow) on an RTX 3090. Its install instructions use
`uv pip install --no-build-isolation flash-attn==2.8.3` with `torch==2.13.0` from the `cu126` index, which triggers the full source build.
On that machine Mage-Flow generation went from ~4.4 s/image with the PyTorch SDPA fallback to ~0.6 s/image with flash-attn — an informal
single-machine measurement, not a controlled benchmark.

## Troubleshooting

| Symptom | Cause |
|---|---|
| `ImportError: libcudart.so.12: cannot open shared object file` | torch is not the cu126 build (`python -c "import torch; print(torch.version.cuda)"` must print `12.6`) |
| `CUDA error: no kernel image is available for execution on the device` | GPU is not Ampere / Ada / Hopper (see the matrix) |
| `No module named 'flash_attn_2_cuda'` | interpreter is not Python 3.11, or the `.so` is missing (Option C) |
| `undefined symbol: _ZN3c10…` | torch is not 2.13.0 (C++ ABI mismatch) |
| `No matching distribution found for torch==2.13.0+cu126` | add `--index-url https://download.pytorch.org/whl/cu126`, or `--no-deps` if torch is already correct |

## Contributing

Built another combination (cu124, cu128, py3.12, sm_120 …)? Open an issue with the exact torch × CUDA × Python × arch matrix and a download
link. Binaries go into a GitHub **Release**, never into a commit (git ignores `*.so` / `*.whl`; GitHub rejects files > 100 MB anyway).

## License

BSD-3-Clause — the original license of [flash-attention](https://github.com/Dao-AILab/flash-attention) by Tri Dao and contributors.
See [LICENSE](LICENSE).
