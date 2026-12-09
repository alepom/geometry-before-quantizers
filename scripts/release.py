"""Pacchetti per Zenodo (passi in publication/GUIDA_PUBBLICAZIONE_IT.md).

  .venv/bin/python -I scripts/release.py protocol           # subito: il protocollo congelato, per un deposito datato
  .venv/bin/python -I scripts/release.py final --dry-run    # cosa entrerebbe nei pacchetti finali
  .venv/bin/python -I scripts/release.py final              # dopo l'analisi confermativa: paper, software e risultati

Scrive release/<nome>/ con gli zip, un README per il deposito e SHA256SUMS.txt. Prende i file da git (mai dalla copia
di lavoro), quindi pubblica solo ciò che è nei commit. Non legge nessun risultato: conta solo i marker delle passate.
Vive fuori dai pattern del lock, quindi non cambia il timbro dei risultati nuovi.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from geoq import confirm  # noqa: E402
from geoq import lock as glock  # noqa: E402

TAG = "protocol-v1"
OUT = ROOT / "release"
# what the frozen protocol is made of: the locked patterns of src/geoq/lock.py, its amendments and its tests
PROTOCOL_PATHS = ["protocol-v1.md", "protocol-v1.lock", "DEVIATIONS.md", "configs", "src", "scripts/pipeline.sh",
                  "scripts/freeze.py", "pyproject.toml", "requirements-frozen.txt", "data", "tests"]
# decided by the author on 9 December 2026: the proposal stays private (removed from the history before the first
# push); pilot/ is published, as the evidence of deviation D1
PUBLISH = {"PROPOSTA-PAPER.md": False, "pilot": True}


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def lock_digest_at(ref: str) -> str:
    blob = subprocess.run(["git", "show", f"{ref}:{TAG}.lock"], cwd=ROOT, check=True, capture_output=True).stdout
    return hashlib.sha256(blob).hexdigest()


def freezes() -> list[dict]:
    """The freeze and each re-freeze: tag, commit, date and lock digest."""
    tags = [TAG] + sorted(git("tag", "--list", f"{TAG}-dev*").split(), key=lambda s: int(s.rsplit("dev", 1)[1]))
    return [{"tag": t, "commit": git("rev-list", "-n", "1", t),
             "date": git("log", "-1", "--format=%cI", t), "lock_sha256": lock_digest_at(t)} for t in tags]


def archive(ref: str, prefix: str, paths: list[str], dest: Path) -> None:
    subprocess.run(["git", "archive", "--format=zip", f"--prefix={prefix}/", "-o", str(dest), ref, "--", *paths],
                   cwd=ROOT, check=True)


def verify_lock(zip_path: Path, prefix: str) -> list[str]:
    """Unpack the archive and check its files against its own lock, as a reader would."""
    with tempfile.TemporaryDirectory() as tmp:
        zipfile.ZipFile(zip_path).extractall(tmp)
        return glock.changed(TAG, root=Path(tmp) / prefix)


def progress() -> dict:
    """Pass markers of the confirmatory pairs: counts only, no result is opened."""
    runs = ROOT / "results" / "runs"
    pairs = confirm.preregistered_pairs()
    return {p: sum((runs / d / m / f".pass_{p}").exists() for d, m in pairs) for p in confirm.PASSES} | \
        {"pairs": len(pairs)}


def write_sums(folder: Path) -> None:
    files = sorted(f for f in folder.iterdir() if f.is_file() and f.name != "SHA256SUMS.txt")
    (folder / "SHA256SUMS.txt").write_text("".join(f"{sha256(f)}  {f.name}\n" for f in files))


def protocol_bundle(out: Path = OUT) -> Path:
    fz = freezes()
    last = fz[-1]
    if glock.lock_sha256() != last["lock_sha256"] or glock.changed():
        raise SystemExit(f"the lock on disk is not the one committed at {last['tag']}: commit and tag it first")
    folder = out / last["tag"]
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    prefix = f"geoq-{last['tag']}"
    zp = folder / f"{prefix}.zip"
    archive(last["tag"], prefix, PROTOCOL_PATHS, zp)
    diff = verify_lock(zp, prefix)
    if diff:
        raise SystemExit(f"the archive does not match its lock: {diff[:5]}")
    pr = progress()
    lines = [
        "# Protocol v1 of \"Geometry Before Quantizers\" (preregistration deposit)", "",
        "This archive holds the preregistered protocol of the study, frozen before any confirmatory analysis: the",
        "protocol text (`protocol-v1.md`), its lock (`protocol-v1.lock`: the SHA256 of every file the analysis depends",
        "on), its declared amendments (`DEVIATIONS.md`), and the harness, configurations, run script and tests it locks.",
        "", "## Freezes", "",
        "| Git tag | Commit | Date | SHA256 of protocol-v1.lock |", "|---|---|---|---|",
        *[f"| `{f['tag']}` | `{f['commit'][:12]}` | {f['date'][:10]} | `{f['lock_sha256']}` |" for f in fz], "",
        "The first row is the freeze; each later row is a re-freeze after a deviation declared in `DEVIATIONS.md`.",
        "Results stamped with any of these digests are accepted by the analysis.", "",
        f"## State at this deposit ({date.today():%-d %B %Y})", "",
        "No confirmatory analysis has been run, and no confirmatory result has been read. The confirmatory analysis",
        f"runs once, when the grid has finished on all {pr['pairs']} preregistered (collection, model) pairs, or on",
        "31 January 2027 on the pairs finished by then. Progress of the grid on those pairs, counted from the pass",
        f"markers only: quick {pr['quick']}, full {pr['full']}, OPQ {pr['opq']} of {pr['pairs']}.", "",
        "## How to verify", "",
        "```bash", f"unzip {zp.name} && cd {prefix}",
        "python scripts/freeze.py protocol-v1 --check    # prints: ok: nessuna differenza", "```", "",
        "The check recomputes the SHA256 of every locked file and compares it with the lock. The digest of the lock",
        "itself is the one in the table above and the one stamped on every result file of the study.",
    ]
    (folder / "README.md").write_text("\n".join(lines) + "\n")
    (folder / "freezes.json").write_text(json.dumps({"freezes": fz, "progress_at_deposit": pr}, indent=2) + "\n")
    write_sums(folder)
    return folder


def final_bundle(dry_run: bool, out: Path = OUT) -> Path | None:
    undecided = [k for k, v in PUBLISH.items() if v is None]
    excluded = [k for k, v in PUBLISH.items() if v is False]
    conf = ROOT / "results" / "confirm" / "confirmatory.json"
    problems = []
    if undecided:
        problems.append(f"decide whether to publish {undecided} (PUBLISH in this script)")
    if not conf.exists():
        problems.append("the confirmatory analysis has not run (results/confirm/confirmatory.json is missing)")
    numbers = ROOT / "paper" / "generated" / "numbers.tex"
    if numbers.exists() and r"\pending{}" in numbers.read_text():
        problems.append("paper/generated/numbers.tex still has pending macros: run scripts/paper_numbers.py")
    if (ROOT / "paper" / "generated" / "meta.tex").exists() and r"\decide{" in (ROOT / "paper" / "generated" / "meta.tex").read_text():
        problems.append("author decisions missing in scripts/paper_numbers.py (licence, repository, DOIs)")
    dirty = [l for l in git("status", "--porcelain").splitlines() if l]
    if dirty:
        problems.append(f"{len(dirty)} uncommitted paths: the packages are built from git, commit first")
    if not (ROOT / "paper" / "main.pdf").exists():
        problems.append("paper/main.pdf is missing: compile the paper")
    tracked = git("ls-files").splitlines()
    keep = [p for p in tracked if not any(p == e or p.startswith(e + "/") for e in excluded + undecided)]
    print(f"software package: {len(keep)} of {len(tracked)} tracked files"
          + (f"; left out: {excluded + undecided}" if excluded + undecided else ""))
    for top in sorted({p.split("/")[0] for p in keep}):
        print(f"  {top}: {sum(1 for p in keep if p.split('/')[0] == top)}")
    print("paper package: paper/main.pdf and the LaTeX sources of paper/ (git)")
    if problems:
        print("not ready:\n  " + "\n  ".join(problems))
        if not dry_run:
            raise SystemExit(1)
    if dry_run:
        return None
    ref = git("rev-parse", "HEAD")
    folder = out / f"final-{ref[:12]}"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    shutil.copy2(ROOT / "paper" / "main.pdf", folder / "geometry-before-quantizers.pdf")
    archive(ref, "geometry-before-quantizers-latex", ["paper"], folder / "geometry-before-quantizers-latex.zip")
    exclude = [f":(exclude){e}" for e in excluded]
    archive(ref, "geoq", [".", *exclude], folder / "geoq.zip")
    if verify_lock(folder / "geoq.zip", "geoq"):
        raise SystemExit("the software package does not match its lock")
    write_sums(folder)
    return folder


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["protocol", "final"])
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.what == "protocol":
        f = protocol_bundle()
        print(f"written: {f.relative_to(ROOT)}/")
        for line in (f / "SHA256SUMS.txt").read_text().splitlines():
            print("  " + line)
    else:
        f = final_bundle(a.dry_run)
        if f:
            print(f"written: {f.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
