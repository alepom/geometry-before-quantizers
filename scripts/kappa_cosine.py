"""Post hoc check of the anisotropic noise of TurboQuant-mse (method section, eq. noisevar), added in version 2.

For centered TurboQuant the noise of a score q^T x has variance proportional to 1 + (rho_b - 1) cos^2(q, x - mu), so
the constant calibrated on the top documents should be kappa_top / kappa_b = 1 + (rho_b - 1) * mean cos^2 over the
same documents. This script rebuilds the calibration sample of src/geoq/run.py exactly (the same 200 queries, drawn
with the grid seed, and their 200 exact nearest documents; mu = mean of the documents) and stores, per pair, the mean
cos^2 at each rank 1..200. It reads embeddings and the exact top-k cache only; it writes nothing the harness reads.

  OMP_NUM_THREADS=1 nice .venv/bin/python -I scripts/kappa_cosine.py      # resumes: pairs already done are skipped
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from geoq import config, confirm  # noqa: E402

OUT = ROOT / "results" / "posthoc" / "kappa_cosine.json"
N_TOP = 200          # predictor.calibrate(n_top=200)
CHUNK = 20_000


def pair(dataset: str, model: str, st: dict) -> dict | None:
    ed = config.CACHE / "emb" / dataset / model
    gp = config.CACHE / "exact" / dataset / f"{model}.npz"
    if not (ed / "corpus.npy").exists() or not gp.exists():
        return None
    X = np.load(ed / "corpus.npy", mmap_mode="r")
    Q = np.load(ed / "queries.npy").astype(np.float32, copy=False)
    n, d = X.shape
    acc = np.zeros(d, np.float64)
    for s in range(0, n, CHUNK):                       # mu = X.mean(0), read in blocks from the external disk
        acc += np.asarray(X[s:s + CHUNK], np.float64).sum(0)
    mu = (acc / n).astype(np.float32)
    rng = np.random.default_rng(st.get("seed", 0))     # same draw as run.py
    cal = rng.choice(len(Q), min(len(Q), int(st.get("predict_queries", 200))), replace=False)
    ids = np.load(gp)["ids"][cal, :N_TOP]
    uniq, inv = np.unique(ids, return_inverse=True)
    Xc = np.asarray(X[uniq], np.float32) - mu
    Xc /= np.maximum(np.linalg.norm(Xc, axis=1, keepdims=True), 1e-12)
    q = Q[cal] / np.maximum(np.linalg.norm(Q[cal], axis=1, keepdims=True), 1e-12)
    cos = np.einsum("qd,qkd->qk", q, Xc[inv.reshape(ids.shape)])
    c2 = cos.astype(np.float64) ** 2
    return {"dataset": dataset, "model": model, "n": int(n), "d": int(d), "n_cal": int(len(cal)),
            "cos2_by_rank": [round(float(v), 6) for v in c2.mean(0)],
            "cos2_mean_top": float(c2.mean()), "cos_mean_top": float(cos.mean())}


def main() -> None:
    st, _ = config.grid("methods")
    done = json.loads(OUT.read_text()) if OUT.exists() else {}
    pairs = sorted(set(map(tuple, confirm.exploratory_pairs())) | set(map(tuple, confirm.preregistered_pairs())),
                   key=lambda p: (p[0] not in confirm.EXPLORATORY, p))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    for ds, m in pairs:
        key = f"{ds}/{m}"
        if key in done:
            continue
        t = time.time()
        r = pair(ds, m, st)
        if r is None:
            print(f"skip {key}: embeddings or exact top-k missing", flush=True)
            continue
        done[key] = r
        OUT.write_text(json.dumps(done, indent=0) + "\n")
        print(f"{key}: mean cos2 top-{N_TOP} {r['cos2_mean_top']:.3f} ({time.time() - t:.0f} s)", flush=True)
    print(f"done: {len(done)} pairs -> {OUT.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
