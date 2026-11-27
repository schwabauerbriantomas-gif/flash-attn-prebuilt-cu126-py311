#!/usr/bin/env python3
"""Assemble the pip-installable wheel for the release from hash-verified parts.

    python tools/repack_wheel.py --so flash_attn_2_cuda.cpython-311-x86_64-linux-gnu.so \
        --sdist flash_attn-2.8.3.post1.tar.gz --out dist

Parts and how each one is verified before packing:
  * flash_attn/**   : prebuilt/ in this repo — every file checked against the original dist-info RECORD
  * hopper/**       : top-level package of the same upstream sdist — checked against the same RECORD
  * the .so         : release asset — checked against the RECORD entry (sha256 + size)
Installer artifacts (INSTALLER / REQUESTED / uv_build.json) are dropped, RECORD is regenerated,
the version gets the upstream-style local tag and torch is pinned to the ABI it was built against.
Deterministic: fixed timestamps, sorted entries — same inputs give the same wheel bytes.
"""
import argparse
import base64
import hashlib
import os
import tarfile
import tempfile
import zipfile

VERSION = "2.8.3.post1"
LOCAL_TAG = "cu126torch2.13.0cxx11abiTRUE"
TORCH_PIN = "torch==2.13.0+cu126"
SO_NAME = "flash_attn_2_cuda.cpython-311-x86_64-linux-gnu.so"
REPO_URL = "https://github.com/schwabauerbriantomas-gif/flash-attn-prebuilt-cu126-py311"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def digest(data: bytes) -> str:
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--so", required=True, help="compiled extension (release asset)")
    ap.add_argument("--sdist", required=True, help="official flash_attn-%s.tar.gz" % VERSION)
    ap.add_argument("--out", default="dist")
    args = ap.parse_args()

    prebuilt = os.path.join(ROOT, "prebuilt")
    orig_dist_info = os.path.join(prebuilt, f"flash_attn-{VERSION}.dist-info")
    orig = {}
    for line in open(os.path.join(orig_dist_info, "RECORD")):
        path, h, size = line.rstrip("\n").rsplit(",", 2)
        orig[path] = (h, int(size)) if h else None

    files: dict[str, bytes] = {}
    for dirpath, dirs, names in os.walk(os.path.join(prebuilt, "flash_attn")):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for n in names:
            if n.endswith(".py"):
                full = os.path.join(dirpath, n)
                files[os.path.relpath(full, prebuilt)] = open(full, "rb").read()
    with tarfile.open(args.sdist) as tf:
        prefix = tf.getnames()[0].split("/")[0]
        for m in tf.getmembers():
            if m.name.startswith(f"{prefix}/hopper/") and m.name.endswith(".py"):
                fh = tf.extractfile(m)
                assert fh is not None, m.name
                files["hopper/" + os.path.basename(m.name)] = fh.read()
    files[SO_NAME] = open(args.so, "rb").read()

    bad = [p for p, d in files.items() if orig.get(p) is None or digest(d) != orig[p][0] or len(d) != orig[p][1]]
    if bad:
        raise SystemExit(f"REFUSING to pack — hash/size mismatch against the original RECORD: {bad}")
    print(f"verified {len(files)} package files against the original RECORD")

    full_version = f"{VERSION}+{LOCAL_TAG}"
    meta = open(os.path.join(orig_dist_info, "METADATA")).read()
    for old, new in ((f"Version: {VERSION}\n", f"Version: {full_version}\n"),
                     ("Requires-Dist: torch\n", f"Requires-Dist: {TORCH_PIN}\n"),
                     ("Home-page: https://github.com/Dao-AILab/flash-attention\n",
                      "Home-page: https://github.com/Dao-AILab/flash-attention\n"
                      f"Project-URL: Repository, {REPO_URL}\n"
                      "Project-URL: Upstream, https://github.com/Dao-AILab/flash-attention\n")):
        if old not in meta:
            raise SystemExit(f"unexpected METADATA, missing: {old!r}")
        meta = meta.replace(old, new, 1)

    dist_info = f"flash_attn-{full_version}.dist-info"
    files[f"{dist_info}/METADATA"] = meta.encode()
    files[f"{dist_info}/WHEEL"] = (b"Wheel-Version: 1.0\nGenerator: flash-attn-prebuilt-repack\n"
                                   b"Root-Is-Purelib: false\nTag: cp311-cp311-linux_x86_64\n")
    files[f"{dist_info}/top_level.txt"] = open(os.path.join(orig_dist_info, "top_level.txt"), "rb").read()
    for lic in ("LICENSE", "AUTHORS"):
        files[f"{dist_info}/licenses/{lic}"] = open(os.path.join(orig_dist_info, "licenses", lic), "rb").read()
    record = "".join(f"{p},{digest(d)},{len(d)}\n" for p, d in sorted(files.items())) + f"{dist_info}/RECORD,,\n"
    files[f"{dist_info}/RECORD"] = record.encode()

    os.makedirs(args.out, exist_ok=True)
    out = os.path.join(args.out, f"flash_attn-{full_version}-cp311-cp311-linux_x86_64.whl")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p, d in sorted(files.items()):
            zi = zipfile.ZipInfo(p, date_time=(1980, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = (0o755 if p.endswith(".so") else 0o644) << 16
            z.writestr(zi, d)
    with open(out, "rb") as f:
        print(f"wrote {out}  {os.path.getsize(out)} bytes\nsha256 {hashlib.sha256(f.read()).hexdigest()}")
    print("update WHEEL_SHA256 in install.sh and the Build info table in README.md, then upload to the release")


if __name__ == "__main__":
    main()
