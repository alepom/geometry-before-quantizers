"""Griglia in parallelo sulle coppie confermative (protocollo v1; nota operativa O1 in DEVIATIONS.md).

Esegue gli stessi comandi di scripts/pipeline.sh e scrive gli stessi marker (.pass_<passata>, .pass_<passata>.failed),
ma organizza il lavoro in un altro modo:
- un processo per coppia e passata, molti processi insieme, pochi thread ciascuno (OMP/BLAS): FAISS addestra PQ e
  OPQ molto più in fretta che con tutti i thread in competizione;
- le passate di una coppia in fila (quick → full → opq), così le coppie complete arrivano presto;
- prima le coppie più costose; un budget di memoria decide quante girano insieme;
- l'output standard (metriche) va in logs/run.log, che resta non letto (protocollo v1); l'errore standard (avvisi,
  traceback) va in logs/grid_err/, l'avanzamento in logs/pipeline.log, nello stesso formato della pipeline.

  setsid nohup .venv/bin/python -I scripts/parallel_grid.py --workers 19 --mem-gb 10 > logs/grid_parallel.out 2>&1 &
  .venv/bin/python -I scripts/parallel_grid.py --dry-run            # cosa farebbe adesso
  touch logs/grid_parallel.stop                                      # finisce le passate in corso ed esce

Prima di ogni passata controlla che i file già scritti della coppia si leggano (JSON e NPZ, senza guardarne i
valori): un file troncato da un'interruzione viene cancellato e ricalcolato. Vive fuori dai pattern del lock.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from geoq import config as gconfig  # noqa: E402
from geoq import confirm  # noqa: E402
from geoq import lock as glock  # noqa: E402

PY = [str(ROOT / ".venv" / "bin" / "python"), "-I"]
RUNS = ROOT / "results" / "runs"
EMB = ROOT / "cache" / "emb"
LOGS = ROOT / "logs"
# the three passes of scripts/pipeline.sh, with the same arguments to geoq.run (checked against the script below)
PASSES = [("quick", ["--grid", "quick"]), ("full", ["--grid", "methods", "--skip", "opq"]),
          ("opq", ["--grid", "methods", "--only", "opq"])]
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS")


def log(msg: str) -> None:
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(LOGS / "pipeline.log", "a") as f:
        f.write(line + "\n")


def check_same_passes() -> None:
    text = (ROOT / "scripts" / "pipeline.sh").read_text()
    for name, args in PASSES:
        if f"grid_pass {name} {' '.join(args)}" not in text:
            raise SystemExit(f"pass '{name}' differs from scripts/pipeline.sh: refusing to run")


def running_cmds() -> list[str]:
    out = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout
    return out.splitlines()


def mem_total_gb() -> float:
    for line in open("/proc/meminfo"):
        if line.startswith("MemTotal:"):
            return int(line.split()[1]) / 1048576
    return 0.0


def pass_of(tok: list[str]) -> str:
    if "--only" in tok:
        return "opq"
    return "quick" if tok[tok.index("--grid") + 1] == "quick" else "full"


def committed_gb() -> tuple[float, bool]:
    """Peak memory every geoq.run alive may reach (this runner's or not), and whether an embedding is running."""
    out = subprocess.run(["ps", "-eo", "args="], capture_output=True, text=True).stdout
    total, embedding = 0.0, False
    for line in out.splitlines():
        tok = line.split()
        if "geoq.embed" in tok:
            embedding = True
        if "geoq.run" not in tok or "--datasets" not in tok or "--models" not in tok or "--grid" not in tok:
            continue
        d, m = tok[tok.index("--datasets") + 1], tok[tok.index("--models") + 1]
        try:
            n, dim = size(d, m)
        except (OSError, ValueError):
            total += 4.0                     # unknown pair: assume a mid-size one
            continue
        total += peak_gb(n, dim, pass_of(tok))
    return total, embedding


def busy_elsewhere(d: str, m: str, cmds: list[str]) -> bool:
    """A geoq.run or geoq.embed of this pair started by someone else (e.g. the old pipeline) is still alive."""
    for c in cmds:
        tok = c.split()
        if ("geoq.run" in tok or "geoq.embed" in tok) and d in tok and m in tok:
            return True
    return False


def ready(d: str, m: str) -> bool:
    e = EMB / d / m
    return (e / "corpus.npy").exists() and (e / "queries.npy").exists() and not (e / ".failed").exists()


def size(d: str, m: str) -> tuple[int, int]:
    x = np.load(EMB / d / m / "corpus.npy", mmap_mode="r")
    return int(x.shape[0]), int(x.shape[1])


# peak of geoq.run, in multiples of the corpus in float32, per pass (from the code): the corpus plus one centred copy
# in geometry and in the predictor (quick, ~2.4 observed), plus a second temporary in the asymmetric binary code's
# fit, np.abs(X - mu) (full, 3), plus the rotated copy FAISS makes when adding to OPQ (opq). Rounded up.
PEAK = {"quick": 2.6, "full": 3.1, "opq": 2.4}
OVERHEAD_GB = 1.3                            # interpreter, libraries, the dataset, the exact top-k (~1.2 observed)
# OPQ training (FAISS OPQMatrix, 50k sample) holds several copies of the sample beside the corpus: on small corpora it
# is the peak (7 Dec, peak RSS after hours of OPQ: 4.1 GB on FiQA at 3,072 dimensions, 2.5 on SCIDOCS; four copies
# give 4.5 and 2.9), not the rotated copy of the corpus
OPQ_SAMPLE, OPQ_SAMPLE_COPIES = 50_000, 4


def peak_gb(n: int, dim: int, pass_name: str) -> float:
    corpus = n * dim * 4 / 1e9
    if pass_name == "opq":
        train = corpus + OPQ_SAMPLE_COPIES * min(n, OPQ_SAMPLE) * dim * 4 / 1e9
        return max(PEAK["opq"] * corpus, train) + OVERHEAD_GB
    return PEAK[pass_name] * corpus + OVERHEAD_GB


def pass_complete(d: str, m: str, name: str) -> bool:
    """Every file the pass writes is already there (e.g. its process ended while no runner watched it): geoq.run
    would skip them all and exit, so the marker can be written without running it. Existence only, values unread."""
    args = dict(PASSES)[name]
    _, specs = gconfig.grid(args[args.index("--grid") + 1])
    if "--only" in args:
        specs = [s for s in specs if s["method"] in args[args.index("--only") + 1:]]
    if "--skip" in args:
        specs = [s for s in specs if s["method"] not in args[args.index("--skip") + 1:]]
    out = RUNS / d / m
    need = [out / f"{gconfig.run_id(s)}.json" for s in specs]
    need += [out / "float32.json", gconfig.RESULTS / "geometry" / f"{d}__{m}.json"]
    return all(p.exists() for p in need)


def foreign_runs(mine: set[int]) -> dict[int, tuple[str, str, str, int, float]]:
    """geoq.run processes not started by this runner (e.g. left by a previous one): pid → (d, m, pass, threads, t0)."""
    out = {}
    for p in Path("/proc").iterdir():
        if not p.name.isdigit() or int(p.name) in mine:
            continue
        try:
            tok = [t.decode() for t in (p / "cmdline").read_bytes().split(b"\0") if t]
            if "geoq.run" not in tok or "--datasets" not in tok or "--models" not in tok or "--grid" not in tok:
                continue
            env = dict(e.split("=", 1) for e in (p / "environ").read_bytes().decode(errors="ignore").split("\0")
                       if "=" in e)
            t0 = p.stat().st_mtime
        except (OSError, ValueError):
            continue
        out[int(p.name)] = (tok[tok.index("--datasets") + 1], tok[tok.index("--models") + 1], pass_of(tok),
                            int(env.get("OMP_NUM_THREADS", "1") or 1), t0)
    return out


def repair(d: str, m: str) -> list[str]:
    """Delete result files a kill may have truncated (they would otherwise be skipped as done). Values are not read."""
    removed = []
    folder = RUNS / d / m
    for f in sorted(folder.glob("*.json")) if folder.exists() else []:
        try:
            json.loads(f.read_text())
            ok = True
        except (ValueError, UnicodeDecodeError):
            ok = False
        npz = f.with_suffix(".npz")
        if ok and npz.exists():
            try:
                zipfile.ZipFile(npz).testzip()
            except (zipfile.BadZipFile, OSError):
                ok = False
        if not ok:
            for g in (f, npz):
                g.unlink(missing_ok=True)
            removed.append(f.name)
    return removed


class Task:
    def __init__(self, d: str, m: str):
        self.d, self.m = d, m
        self.n, self.dim = size(d, m)
        self.threads = 1
        self.proc: subprocess.Popen | None = None
        self.pass_name = ""
        self.t0 = 0.0
        self.kills = 0

    @property
    def folder(self) -> Path:
        return RUNS / self.d / self.m

    def next_pass(self) -> tuple[str, list[str]] | None:
        for name, args in PASSES:
            if (self.folder / f".pass_{name}.failed").exists():
                return None                       # a failed pass stops the pair, as in pipeline.sh
            if not (self.folder / f".pass_{name}").exists():
                return name, args
        return None

    def peak(self) -> float:
        nxt = self.next_pass()
        return peak_gb(self.n, self.dim, nxt[0]) if nxt else 0.0

    def plan_threads(self) -> int:
        # big corpora spend most of their time in BLAS (search, predictor) and run with few others beside them: more
        # threads help; FAISS training does not scale with threads, so small pairs stay single-threaded, and so does
        # every OPQ pass, which is mostly training (about 10 times slower per unit of work with threads in contention)
        nxt = self.next_pass()
        if nxt and nxt[0] == "opq":
            return 1
        p = self.peak()
        # large corpora: the CPU is idle while memory caps how many run, so their BLAS gets the spare threads; above
        # 15 GB (Quora at 3,072 dimensions) the pass runs alone, so it gets the P-cores
        return 12 if p > 15 else 8 if p > 10 else 6 if self.n >= 400_000 else 4 if self.n >= 150_000 else 1

    def cost(self) -> float:
        # OPQ and PQ grow with the width, everything else with corpus size times width
        return self.dim * 4_000 + self.n * self.dim / 50

    def start(self) -> None:
        name, args = self.next_pass()
        mem = self.peak()
        self.threads = self.plan_threads()
        fixed = repair(self.d, self.m)
        if fixed:
            log(f"riparati {len(fixed)} file troncati in {self.d} × {self.m}: {', '.join(fixed[:5])}")
        self.folder.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        env.update({v: str(self.threads) for v in THREAD_VARS})
        (LOGS / "grid_err").mkdir(exist_ok=True)
        out = open(LOGS / "run.log", "a")
        err = open(LOGS / "grid_err" / f"{self.d}__{self.m}__{name}.log", "a")
        cmd = PY + ["-m", "geoq.run", "--datasets", self.d, "--models", self.m, *args]
        self.proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=out, stderr=err, preexec_fn=lambda: os.nice(5))
        self.pass_name, self.t0 = name, time.time()
        log(f"griglia [{name}] {self.d} × {self.m} (parallelo, {self.threads} thread, picco ~{mem:.1f} GB)")

    def poll(self) -> bool:
        """True when the running pass has ended (marker written)."""
        try:
            pid, status, ru = os.wait4(self.proc.pid, os.WNOHANG)
        except ChildProcessError:
            pid, status, ru = self.proc.pid, None, None
        if pid == 0:
            return False
        rc = os.waitstatus_to_exitcode(status) if status is not None else self.proc.poll()
        self.proc.returncode = rc
        mins = (time.time() - self.t0) / 60
        if rc == 0:
            (self.folder / f".pass_{self.pass_name}").touch()
            peak = f", picco {ru.ru_maxrss / 1048576:.1f} GB" if ru else ""
            log(f"fatto [{self.pass_name}] {self.d} × {self.m} in {mins:.0f} min ({self.threads} thread{peak})")
        elif rc < 0 and self.kills < 2:
            # killed by a signal (out of memory, a WSL restart): the environment failed, not the code; run it again
            self.kills += 1
            log(f"interrotto [{self.pass_name}] {self.d} × {self.m} (segnale {-rc}, tentativo {self.kills}): "
                "verrà ripreso")
        else:
            (self.folder / f".pass_{self.pass_name}.failed").touch()
            log(f"ERRORE griglia [{self.pass_name}] {self.d} × {self.m} (codice {rc}; "
                f"vedi logs/grid_err/{self.d}__{self.m}__{self.pass_name}.log)")
        self.proc = None
        return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=19, help="processi in parallelo (somma dei thread)")
    ap.add_argument("--reserve-gb", type=float, default=1.0, help="memoria lasciata al sistema")
    ap.add_argument("--embed-gb", type=float, default=3.5, help="memoria tenuta per l'embedding, se è in corso")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    check_same_passes()
    st = glock.stamp()
    if st is None or st.startswith("dirty:"):
        raise SystemExit(f"the code is not the frozen one ({st}): python scripts/freeze.py protocol-v1 --check")
    pairs = confirm.preregistered_pairs()
    if a.dry_run:
        todo = [(d, m) for d, m in pairs if ready(d, m)]
        print(f"{len(pairs)} coppie confermative; embedding pronti per {len(todo)}")
        tasks = sorted((Task(d, m) for d, m in todo), key=lambda t: -t.cost())
        for t in tasks:
            nxt = t.next_pass()
            print(f"  {t.d:10s} {t.m:34s} n={t.n:>7,} d={t.dim:>4} picco ~{t.peak():4.1f} GB "
                  f"{t.plan_threads()} thr  prossima: {nxt[0] if nxt else '-'}")
        return
    (LOGS / "grid_parallel.pid").write_text(str(os.getpid()))
    log(f"avvio griglia parallela: {len(pairs)} coppie confermative, {a.workers} thread, "
        f"memoria {mem_total_gb():.0f} GB meno {a.reserve_gb:.1f} per il sistema e {a.embed_gb:.1f} per l'embedding")
    tasks: dict[tuple[str, str], Task] = {}
    running: list[Task] = []
    seen_foreign: dict[int, tuple[str, str, str, int, float]] = {}
    while True:
        for t in [t for t in running if t.poll()]:
            running.remove(t)
        # passes left running by a previous runner: their threads count, and when they end their pass is started
        # again here, which skips every configuration already written and only adds the marker
        foreign = foreign_runs({t.proc.pid for t in running if t.proc})
        for pid, (d, m, name, _, t0) in seen_foreign.items():
            if pid not in foreign:
                log(f"finito fuori dal lanciatore [{name}] {d} × {m} dopo {(time.time() - t0) / 60:.0f} min "
                    "(la passata riparte qui solo per il marker)")
        seen_foreign = foreign
        cmds = running_cmds()
        for d, m in pairs:
            if (d, m) not in tasks and ready(d, m) and not busy_elsewhere(d, m, cmds):
                tasks[(d, m)] = Task(d, m)
        mine = {(t.d, t.m) for t in running}
        for k, t in tasks.items():
            if k in mine or busy_elsewhere(t.d, t.m, cmds):
                continue
            while (nxt := t.next_pass()) and not repair(t.d, t.m) and pass_complete(t.d, t.m, nxt[0]):
                (t.folder / f".pass_{nxt[0]}").touch()
                log(f"fatto [{nxt[0]}] {t.d} × {t.m}: tutti i file della passata già scritti, marker aggiunto")
        queue = sorted((t for k, t in tasks.items() if k not in mine and t.next_pass()
                        and not busy_elsewhere(t.d, t.m, cmds)), key=lambda t: -t.cost())
        stopping = (LOGS / "grid_parallel.stop").exists()
        if stopping:
            queue = []                      # drain: finish what runs, start nothing new, then exit
            if not running:
                log("griglia parallela fermata (logs/grid_parallel.stop)")
                (LOGS / "grid_parallel.stop").unlink()
                (LOGS / "grid_parallel.pid").unlink(missing_ok=True)
                return
        used_thr = sum(t.threads for t in running) + sum(f[3] for f in foreign.values())
        # every process alive may reach its peak at the same moment: their peaks must fit in RAM (swap is only a cushion)
        committed, embedding = committed_gb()
        budget = mem_total_gb() - a.reserve_gb - (a.embed_gb if embedding else 0.0)
        workers = a.workers
        # optional limits read at every round (e.g. lighter by day): {"workers": 6, "mem_gb": 12}
        try:
            lim = json.loads((LOGS / "grid_parallel.limits.json").read_text())
            workers = int(lim.get("workers", workers))
            budget = min(budget, float(lim.get("mem_gb", budget)))
        except (OSError, ValueError):
            pass
        for t in queue:
            need, thr = t.peak(), t.plan_threads()
            if used_thr + thr <= workers and committed + need <= budget:
                t.start()
                running.append(t)
                used_thr += t.threads
                committed += need
        pending_emb = [p for p in pairs if not ready(*p) and not (EMB / p[0] / p[1] / ".failed").exists()]
        if not running and not foreign and not queue and not pending_emb and not stopping:
            done = sum(1 for p in pairs if all((RUNS / p[0] / p[1] / f".pass_{n}").exists() for n, _ in PASSES))
            log(f"griglia confermativa completata: {done} coppie su {len(pairs)} con tutte e tre le passate")
            (LOGS / "grid_parallel.pid").unlink(missing_ok=True)
            return
        time.sleep(20)


if __name__ == "__main__":
    main()
