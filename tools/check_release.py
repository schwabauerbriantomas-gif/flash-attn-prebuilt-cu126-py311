#!/usr/bin/env python3
"""Check that the checksums and download URLs documented in README.md / install.sh match the
assets actually published on the GitHub release (uses the public API, no token needed).

Exit code 1 on any drift, so the docs cannot silently go stale after a re-upload.
"""
import json
import os
import re
import sys
import urllib.parse
import urllib.request

REPO = "schwabauerbriantomas-gif/flash-attn-prebuilt-cu126-py311"
TAG = "v2.8.3"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
readme = open(os.path.join(ROOT, "README.md")).read()
installer = open(os.path.join(ROOT, "install.sh")).read()

req = urllib.request.Request(f"https://api.github.com/repos/{REPO}/releases/tags/{TAG}",
                             headers={"User-Agent": "check_release", "Accept": "application/vnd.github+json"})
try:
    release = json.loads(urllib.request.urlopen(req, timeout=30).read().decode())
except urllib.error.HTTPError as e:
    sys.exit(f"release {TAG} not readable: HTTP {e.code}")

assets = {a["name"]: a for a in release["assets"]}
problems = []
SO = "flash_attn_2_cuda.cpython-311-x86_64-linux-gnu.so"
WHEEL = "flash_attn-2.8.3.post1+cu126torch2.13.0cxx11abiTRUE-cp311-cp311-linux_x86_64.whl"
for name, doc in ((SO, readme), (WHEEL, readme + installer)):
    a = assets.get(name)
    if a is None:
        problems.append(f"asset not published on {TAG}: {name}")
        continue
    digest = (a.get("digest") or "").removeprefix("sha256:")
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        problems.append(f"GitHub reports no sha256 digest for {name}")
    elif digest not in doc:
        problems.append(f"{name}: published sha256 {digest} is not the one documented in the repo")
    if urllib.parse.unquote(a["browser_download_url"]) not in doc:  # GitHub returns '+' as %2B
        problems.append(f"{name}: download URL {a['browser_download_url']} not documented")
    print(f"{name}\n  size   {a['size']} bytes\n  sha256 {digest}\n  downloads so far: {a['download_count']}")

if problems:
    print("\nDOC DRIFT:")
    for p in problems:
        print("  -", p)
    sys.exit(1)
print("\nrelease assets match the documented checksums and URLs")
