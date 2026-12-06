"""Protocol lock: the SHA256 of a protocol and of every file it depends on.

Shared by scripts/freeze.py (writes and checks the lock) and run.py (stamps each result). A result is stamped with
the digest of the lock only if every locked file still matches it and no new file matching the patterns has
appeared; otherwise with "dirty:<digest>", which the confirmatory run rejects (protocol v1).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from . import config

PROTOCOL = "protocol-v1"
# data/*/meta.json hold the hashes of each corpus and of each query sample
PATTERNS = ["{protocol}.md", "configs/*.yaml", "src/geoq/**/*.py", "scripts/pipeline.sh", "scripts/freeze.py",
            "pyproject.toml", "requirements-frozen.txt", "data/*/meta.json"]


def _root(root: Path | None) -> Path:
    return Path(root) if root is not None else config.ROOT


def files(protocol: str = PROTOCOL, root: Path | None = None) -> list[Path]:
    r = _root(root)
    out = set()
    for p in PATTERNS:
        out.update(f for f in r.glob(p.format(protocol=protocol)) if f.is_file() and "__pycache__" not in f.parts)
    return sorted(out)


def digest(f: Path) -> str:
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()


def hashes(protocol: str = PROTOCOL, root: Path | None = None) -> dict[str, str]:
    r = _root(root)
    return {str(f.relative_to(r)): digest(f) for f in files(protocol, r)}


def lock_path(protocol: str = PROTOCOL, root: Path | None = None) -> Path:
    return _root(root) / f"{protocol}.lock"


def write(protocol: str = PROTOCOL, root: Path | None = None) -> Path:
    lp = lock_path(protocol, root)
    lp.write_text(json.dumps({"format": f"geoq/{protocol}@1", "files": hashes(protocol, root)}, indent=2) + "\n")
    return lp


def changed(protocol: str = PROTOCOL, root: Path | None = None) -> list[str]:
    """Files that differ from the lock, were removed, or were added since (empty if the code is the frozen one)."""
    old = json.loads(lock_path(protocol, root).read_text())["files"]
    cur = hashes(protocol, root)
    return sorted(k for k in old.keys() | cur.keys() if old.get(k) != cur.get(k))


def lock_sha256(protocol: str = PROTOCOL, root: Path | None = None) -> str | None:
    lp = lock_path(protocol, root)
    return digest(lp) if lp.exists() else None


def stamp(protocol: str = PROTOCOL, root: Path | None = None) -> str | None:
    """None before the freeze; the lock digest if the code is the frozen one; "dirty:<digest>" otherwise."""
    sha = lock_sha256(protocol, root)
    if sha is None:
        return None
    return sha if not changed(protocol, root) else f"dirty:{sha}"
