#!/usr/bin/env python3
"""Smoke test for the prebuilt flash-attn (torch 2.13.0+cu126 / py3.11 / sm_80+sm_90).

Run:  python tests/smoke_test.py
Checks the environment first (fails fast with the exact mismatch), then exercises the
CUDA extension: fp16/bf16 forward against PyTorch SDPA, backward, varlen and kv-packed paths.
Exit code 0 only if everything passes.
"""
import sys

import torch

EXPECTED_TORCH = "2.13.0"
EXPECTED_CUDA = "12.6"
SUPPORTED_CC = {(8, 0), (8, 6), (8, 9), (9, 0)}
# Inputs ~N(0,1), headdim 64: outputs are O(0.1). fp16 error ~1e-3, bf16 ~1e-2 against SDPA.
TOL = {torch.float16: 1e-2, torch.bfloat16: 5e-2}


def fail(msg: str) -> None:
    print(f"❌ {msg}")
    sys.exit(1)


# --- environment -----------------------------------------------------------------
if sys.version_info[:2] != (3, 11):
    fail(f"Python 3.11 required (cpython-311 build), found {sys.version.split()[0]}")
if torch.__version__.split("+")[0] != EXPECTED_TORCH:
    fail(f"torch {EXPECTED_TORCH} required, found {torch.__version__}")
if torch.version.cuda != EXPECTED_CUDA:
    fail(f"torch built with CUDA {EXPECTED_CUDA} required (libcudart.so.12), found CUDA {torch.version.cuda}")
if not torch.cuda.is_available():
    fail("no CUDA device visible to torch")
cc = torch.cuda.get_device_capability(0)
if cc not in SUPPORTED_CC:
    fail(f"{torch.cuda.get_device_name(0)} (sm_{cc[0]}{cc[1]}) is not covered (kernels compiled for sm_80/sm_90 only)")

import flash_attn  # noqa: E402
from flash_attn import flash_attn_func, flash_attn_kvpacked_func, flash_attn_varlen_func  # noqa: E402

if flash_attn.__version__.split("+")[0] != "2.8.3.post1":
    fail(f"flash-attn 2.8.3.post1 expected, found {flash_attn.__version__}")
print(f"flash-attn {flash_attn.__version__} · torch {torch.__version__} · {torch.cuda.get_device_name(0)} (sm_{cc[0]}{cc[1]})")

# --- forward vs SDPA (fp16 / bf16) ---------------------------------------------------
torch.manual_seed(0)
q = torch.randn(2, 512, 8, 64, device="cuda")
k = torch.randn(2, 512, 8, 64, device="cuda")
v = torch.randn(2, 512, 8, 64, device="cuda")
for dtype, tol in TOL.items():
    qd, kd, vd = q.to(dtype), k.to(dtype), v.to(dtype)
    out = flash_attn_func(qd, kd, vd)
    ref = torch.nn.functional.scaled_dot_product_attention(
        qd.transpose(1, 2), kd.transpose(1, 2), vd.transpose(1, 2)
    ).transpose(1, 2)
    err = (out.float() - ref.float()).abs().max().item()
    print(f"forward {str(dtype):15s} max|fa2 - sdpa| = {err:.2e}  (tol {tol:.0e})")
    if out.shape != qd.shape or not torch.isfinite(out).all() or err > tol:
        fail(f"{dtype} forward mismatch (shape {tuple(out.shape)}, max err {err:.2e})")

# --- backward -----------------------------------------------------------------------
qg = q.to(torch.float16).requires_grad_(True)
flash_attn_func(qg, k.to(torch.float16), v.to(torch.float16)).sum().backward()
if qg.grad is None or not torch.isfinite(qg.grad).all():
    fail("backward produced no finite gradient")
print("backward fp16      grad finite =", bool(torch.isfinite(qg.grad).all()))

# --- varlen ----------------------------------------------------------------------------
qf, kf, vf = (t.flatten(0, 1).to(torch.float16) for t in (q, k, v))
cu = torch.arange(0, 1025, 256, dtype=torch.int32, device="cuda")
out = flash_attn_varlen_func(qf, kf, vf, cu, cu, 256, 256)
if tuple(out.shape) != tuple(qf.shape) or not torch.isfinite(out).all():
    fail("varlen forward failed")
print("varlen             OK  shape", tuple(out.shape))

# --- kv-packed ------------------------------------------------------------------------
qk = torch.randn(2, 512, 8, 2, 64, dtype=torch.float16, device="cuda")
out = flash_attn_kvpacked_func(q.to(torch.float16), qk)
if tuple(out.shape) != (2, 512, 8, 64) or not torch.isfinite(out).all():
    fail("kvpacked forward failed")
print("kvpacked           OK  shape", tuple(out.shape))

print("✅ all checks passed")
