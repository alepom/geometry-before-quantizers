"""Freeze a protocol: write <protocol>.lock with the SHA256 of the protocol and of the code it depends on.

  .venv/bin/python -I scripts/freeze.py protocol-v1          # write protocol-v1.lock
  .venv/bin/python -I scripts/freeze.py protocol-v1 --check  # verify the files still match the lock

The patterns and the hashing live in src/geoq/lock.py, which run.py also uses to stamp each result.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geoq import lock  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("protocol")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        diff = lock.changed(a.protocol)
        print("ok: nessuna differenza" if not diff else "differenze:\n  " + "\n  ".join(diff))
        sys.exit(1 if diff else 0)
    lp = lock.write(a.protocol)
    print(f"{lp.name}: {len(lock.hashes(a.protocol))} file, sha256 {lock.lock_sha256(a.protocol)}")


if __name__ == "__main__":
    main()
