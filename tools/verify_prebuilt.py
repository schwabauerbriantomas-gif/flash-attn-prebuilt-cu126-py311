#!/usr/bin/env python3
"""Verify that prebuilt/ is a faithful and complete copy of the wheel's pure-Python content.

1. Every file under prebuilt/ must match the hash and size recorded in the dist-info RECORD.
2. Every RECORD entry must exist under prebuilt/, except the compiled .so (it lives in the
   GitHub release) and the RECORD itself.

Exit code 1 on any problem. Used by CI (tools/check_release.py covers the release assets).
"""
import base64
import hashlib
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "prebuilt")
DIST_INFO = [d for d in os.listdir(ROOT) if d.endswith(".dist-info")]
if len(DIST_INFO) != 1:
    sys.exit(f"expected exactly one .dist-info under {ROOT}, found {DIST_INFO}")
RECORD = os.path.join(ROOT, DIST_INFO[0], "RECORD")


def digest(path: str) -> tuple[str, int]:
    data = open(path, "rb").read()
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode(), len(data)


problems: list[str] = []
recorded: set[str] = set()
for line in open(RECORD):
    if not line.strip():
        continue
    path, expected_hash, expected_size = line.rstrip("\n").rsplit(",", 2)
    recorded.add(path)
    if not expected_hash:  # RECORD itself
        continue
    full = os.path.join(ROOT, path)
    if not os.path.exists(full):
        if path.endswith(".so"):
            continue  # compiled extension ships via the GitHub release
        problems.append(f"missing from prebuilt/: {path}")
        continue
    got_hash, got_size = digest(full)
    if got_hash != expected_hash or got_size != int(expected_size):
        problems.append(f"hash/size mismatch: {path} ({got_hash}, {got_size} != {expected_hash}, {expected_size})")

for dirpath, dirs, files in os.walk(ROOT):
    dirs[:] = [d for d in dirs if d != "__pycache__"]  # bytecode caches are never part of a wheel
    for f in files:
        rel = os.path.relpath(os.path.join(dirpath, f), ROOT)
        if rel not in recorded:
            problems.append(f"not in RECORD: {rel}")

if problems:
    print("prebuilt/ does not match the wheel RECORD:")
    for p in problems:
        print("  -", p)
    sys.exit(1)
print(f"prebuilt/ OK: {len(recorded)} RECORD entries consistent (compiled .so expected from the release)")
