# flash-attn Prebuilt — CUDA 12.6 / PyTorch 2.13 / Python 3.11

Prebuilt `flash-attn 2.8.3.post1` for the combination **PyTorch 2.13.0+cu126 / CUDA 12.6 / Python 3.11 (Linux x86_64)**.

> ⚠️ **This exact combination has no official prebuilt wheel** on PyPI or the [flash-attention releases page](https://github.com/Dao-AILab/flash-attention/releases). Compiling from source takes 1–3 hours with `MAX_JOBS=1` and frequently fails on WSL2 or constrained environments.

This repo provides the compiled `.so` and full Python package so you can skip compilation entirely.

## Specs

| Component | Version |
|-----------|---------|
| flash-attn | **2.8.3.post1** |
| PyTorch | **2.13.0+cu126** |
| CUDA | **12.6** |
| Python | **3.11** |
| Platform | **Linux x86_64** (ELF 64-bit, GNU/Linux) |
| GPU | Compiled on RTX 3090 (Ampere, sm_86) — compatible with all CUDA 12.6 GPUs |

## Quick Install

### Option A: Direct copy (fastest)

```bash
# Clone
git clone https://github.com/schwabauerbriantomas-gif/flash-attn-prebuilt-cu126-py311.git
cd flash-attn-prebuilt-cu126-py311

# Copy into your venv's site-packages
SITE=$(python -c "import site; print(site.getsitepackages()[0])")
cp -r prebuilt/flash_attn "$SITE/"
cp -r prebuilt/flash_attn-2.8.3.post1.dist-info "$SITE/"
cp prebuilt/linux_x86_64_py311_cu126_torch213/flash_attn_2_cuda.cpython-311-x86_64-linux-gnu.so "$SITE/"

# Verify
python -c "import flash_attn; print(flash_attn.__version__)"
# Should print: 2.8.3.post1
```

### Option B: pip install from repo

```bash
pip install git+https://github.com/schwabauerbriantomas-gif/flash-attn-prebuilt-cu126-py311.git
```

## Verify it works

```python
import torch
from flash_attn import flash_attn_func

# Simple test
q = torch.randn(1, 128, 8, 64, dtype=torch.float16, device="cuda")
k = torch.randn(1, 128, 8, 64, dtype=torch.float16, device="cuda")
v = torch.randn(1, 128, 8, 64, dtype=torch.float16, device="cuda")

out = flash_attn_func(q, k, v)
print(f"Output shape: {out.shape}")  # torch.Size([1, 128, 8, 64])
print("✅ flash-attn working!")
```

## Build Info

- **Compiled from**: [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention) v2.8.3
- **Build env**: WSL2 Ubuntu, Python 3.11, torch 2.13.0+cu126, CUDA toolkit 12.6
- **Build flags**: `MAX_JOBS=1` (low memory), `nvcc` from CUDA 12.6
- **Build time**: ~2.5 hours on Ryzen 5 3400G (4C/8T)
- **BuildID**: `b6755215c01229a64b51e00992c9cb578182076d`

## Why this exists

If you've ever tried `pip install flash-attn` and gotten:

```
ERROR: Could not find a version that satisfies the requirement flash-attn
```

...or waited 3 hours for `nvcc` to compile hundreds of CUDA kernels only to run out of memory — this repo is for you.

The official flash-attention releases only provide wheels for specific PyTorch × CUDA × Python combinations. **torch 2.13 + cu126 + py311** falls outside their matrix, leaving source compilation as the only option.

## Use Case: Mage-Flow

This was compiled specifically to run [Microsoft Mage-Flow](https://huggingface.co/microsoft/Mage-Flow) on an RTX 3090. Mage-Flow requires `flash-attn==2.8.3` and `torch==2.13`, but no prebuilt wheel existed for the CUDA 12.6 variant.

Without flash-attn, Mage-Flow falls back to PyTorch SDPA (~4.4s/image). With flash-attn, generation drops to ~0.6s/image — a **7x speedup**.

## License

flash-attn is licensed under BSD-3-Clause. See [LICENSE](LICENSE) from the original project.

## Contributing

If you have wheels for other combinations (cu124, cu128, py3.12, etc.), PRs welcome!

## Credits

Compiled by Brian Schwabauer. Original work by [Tri Dao](https://github.com/tridao) and the Dao-AILab team.
