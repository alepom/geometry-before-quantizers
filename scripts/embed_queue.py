"""Embedding mancanti delle coppie confermative, uno alla volta sulla GPU (protocollo v1; nota O1 in DEVIATIONS.md).

Stesso comando del ciclo di embedding di scripts/pipeline.sh (`geoq.embed run --models M --datasets D`), ma solo per le
coppie confermative e in un ordine che accorcia la griglia: prima Quora, poi ESCI, poi il resto, e dentro ogni
collezione i modelli più larghi. Prima di partire aspetta che nessun altro geoq.embed sia in corso; un file di
embedding che non si apre o ha il numero di righe sbagliato (un'interruzione a metà scrittura) viene rifatto.

  setsid nohup .venv/bin/python -I scripts/embed_queue.py > logs/embed_queue.out 2>&1 < /dev/null &
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from geoq import config, confirm  # noqa: E402

EMB = ROOT / "cache" / "emb"
# the WSL disk is a file on C:, which is nearly full: room = free space inside that file + free space on C:
VHDX = sorted(Path("/mnt/c/Users").glob("*/AppData/Local/wsl/*/ext4.vhdx"))
MARGIN_GB = 4.0
ORDER = ["quora", "esci-us", "trec-covid", "fiqa", "scidocs"]


def log(msg: str) -> None:
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(ROOT / "logs" / "pipeline.log", "a") as f:
        f.write(line + "\n")


def other_embed_running() -> bool:
    out = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout
    return any("geoq.embed" in line.split() for line in out.splitlines())


def room_gb() -> float:
    """Space new files can take before the virtual disk has to grow past the free space of C:."""
    import shutil as sh
    target = EMB.resolve()
    if str(target).startswith("/mnt/"):           # the cache lives on a Windows drive (external disk): its free space
        return sh.disk_usage(target).free / 1e9
    c_free = sh.disk_usage("/mnt/c").free
    if not VHDX:
        return c_free / 1e9
    inside_used = sh.disk_usage("/").used
    slack = max(0, VHDX[0].stat().st_size - inside_used)
    return (slack + c_free) / 1e9


def need_gb(d: str, m: str, models: dict) -> float:
    n_docs = json.loads((ROOT / "data" / d / "meta.json").read_text())["n_docs"]
    return n_docs * int(models[m]["dim"]) * 4 / 1e9


def complete(d: str, m: str) -> bool:
    e = EMB / d / m
    try:
        n_docs = json.loads((ROOT / "data" / d / "meta.json").read_text())["n_docs"]
        x = np.load(e / "corpus.npy", mmap_mode="r")
        q = np.load(e / "queries.npy", mmap_mode="r")
        return x.shape[0] == n_docs and q.shape[0] > 0
    except (OSError, ValueError, KeyError):
        return False


def main() -> None:
    models = config.models()
    todo = [(d, m) for d, m in confirm.preregistered_pairs() if models[m]["provider"] == "st"]
    todo.sort(key=lambda p: (ORDER.index(p[0]), -int(models[p[1]].get("dim", 0) or 0)))
    while other_embed_running():
        time.sleep(30)
    for d, m in todo:
        e = EMB / d / m
        if (e / ".failed").exists() or complete(d, m):
            continue
        if (e / "corpus.npy").exists():
            log(f"embedding incompleto {m} / {d}: rifatto")
            shutil.rmtree(e)
        waited = False
        while room_gb() < need_gb(d, m, models) + MARGIN_GB:
            if not waited:
                log(f"embedding {m} / {d} in attesa di spazio su disco: servono {need_gb(d, m, models):.1f} GB "
                    f"+ {MARGIN_GB:.0f} di margine, liberi {room_gb():.1f}")
                waited = True
            time.sleep(120)
        log(f"embedding {m} / {d}")
        with open(ROOT / "logs" / "embed.log", "a") as f:
            rc = subprocess.run([str(ROOT / ".venv/bin/python"), "-I", "-m", "geoq.embed", "run", "--models", m,
                                 "--datasets", d], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
        if rc == 3:
            log(f"saltato {m} / {d}: non disponibile ora (vedi logs/embed.log)")
        elif rc != 0:
            log(f"ERRORE embedding {m} / {d} (vedi logs/embed.log)")
            e.mkdir(parents=True, exist_ok=True)
            (e / ".failed").touch()
    log("embedding delle coppie confermative completati")


if __name__ == "__main__":
    main()
