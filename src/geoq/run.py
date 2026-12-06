"""Runner della griglia: per ogni (dataset, modello) e per ogni metodo misura qualità, memoria, tempi,
pipeline a due stadi e, per i metodi che lo consentono, la recall prevista dalla legge rumore/margine.

Uscite (riprendibili: le configurazioni già fatte vengono saltate):
  cache/exact/<dataset>/<modello>.npz          top-k esatto in float32 (id e score)
  results/geometry/<dataset>__<modello>.json   statistiche della geometria
  results/runs/<dataset>/<modello>/<run_id>.json  metriche aggregate
  results/runs/<dataset>/<modello>/<run_id>.npz   metriche per query (per bootstrap e analisi)

Esempio:
  python -m geoq.run --datasets scifact --models all-minilm-l6-v2 --grid quick
"""
from __future__ import annotations

import argparse
import gc
import json
import time
import traceback
import zlib

import numpy as np

from . import config, embed, geometry, metrics, predictor
from . import lock as glock
from . import data as gdata
from .quantizers import make
from .search import exact_topk


def _exact(dataset, model, Q, X, k, self_idx):
    p = config.CACHE / "exact" / dataset / f"{model}.npz"
    if p.exists():
        z = np.load(p)
        if z["ids"].shape[1] >= k:
            return z["ids"][:, :k], z["scores"][:, :k]
    t = time.time()
    ids, sc = exact_topk(Q, X, k, self_idx)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, ids=ids, scores=sc, seconds=time.time() - t)
    return ids, sc


def _summ(x: np.ndarray) -> dict:
    lo, hi = metrics.bootstrap_ci(x)
    return {"mean": float(x.mean()), "ci_lo": lo, "ci_hi": hi}


def run_pair(dataset: str, model: str, specs: list[dict], st: dict, force: bool = False) -> None:
    ds = gdata.load(dataset)
    X, Q = embed.load_embeddings(dataset, model)
    n, d = X.shape
    self_idx = ds.self_idx if (ds.self_idx >= 0).any() else None
    k_max = min(int(st["k_max"]), n - 1)
    ks = [k for k in st["rescore_ks"] if k <= k_max]
    gains = ds.gains
    gt_ids, gt_sc = _exact(dataset, model, Q, X, k_max, self_idx)
    gt10 = gt_ids[:, :10]
    out = config.RESULTS / "runs" / dataset / model
    out.mkdir(parents=True, exist_ok=True)
    print(f"\n=== {dataset} × {model}: n={n:,} d={d} query={len(Q)}", flush=True)

    # protocol v1: the lock digest if every locked file is the frozen one, "dirty:<digest>" otherwise, None before
    stamp = {"lock_sha256": glock.stamp()}
    gpath = config.RESULTS / "geometry" / f"{dataset}__{model}.json"
    if not gpath.exists() or force:
        gpath.parent.mkdir(parents=True, exist_ok=True)
        geo = geometry.geometry(X, Q, gt_sc, seed=st.get("seed", 0))
        json.dump({"dataset": dataset, "model": model, **geo, **stamp}, open(gpath, "w"), indent=1)

    base = {"dataset": dataset, "model": model, "n": n, "d": d, "n_queries": len(Q), **stamp}
    fpath = out / "float32.json"
    if not fpath.exists() or force:
        nd = metrics.ndcg(gt10, gains)
        json.dump({**base, "run_id": "float32", "method": "float32", "bits": 32, "bytes_per_vec": 4 * d,
                   "recall@10": 1.0, "ndcg@10": _summ(nd)}, open(fpath, "w"), indent=1)
        np.savez_compressed(out / "float32.npz", ndcg10=nd)
    nd_float = metrics.ndcg(gt10, gains)

    mu = X.mean(0).astype(np.float32)
    rng = np.random.default_rng(st.get("seed", 0))
    cal_q = rng.choice(len(Q), min(len(Q), int(st.get("predict_queries", 200))), replace=False)

    for spec in specs:
        rid = config.run_id(spec)
        if (out / f"{rid}.json").exists() and not force:
            continue
        try:
            t0 = time.time()
            timings, info, cal = {}, {}, None
            q0 = make(spec, d, st.get("seed", 0))
            if q0.needs_queries:
                # cross-fitting a 2 fold: i parametri di una metà delle query servono l'altra metà.
                # I fold dipendono solo da seed e run_id, non da cosa è stato eseguito prima (protocollo v1).
                folds = np.random.default_rng([st.get("seed", 0), zlib.crc32(rid.encode())]).permutation(len(Q)) % 2
                ids = np.empty((len(Q), k_max), np.int64)
                for f in (0, 1):
                    qf = make(spec, d, st.get("seed", 0))
                    t = time.time(); qf.fit(X, Q[folds != f]); timings[f"fit_s_f{f}"] = time.time() - t
                    t = time.time(); qf.add(X); timings[f"add_s_f{f}"] = time.time() - t
                    m = folds == f
                    t = time.time()
                    ids[m] = qf.search(Q[m], k_max, None if self_idx is None else self_idx[m])[0]
                    timings[f"search_s_f{f}"] = time.time() - t
                    if f == 0 and st.get("predict"):
                        sel = np.intersect1d(cal_q, np.nonzero(m)[0])
                        cal = predictor.calibrate(qf, Q[sel], X, mu, gt_ids[sel], seed=st.get("seed", 0))
                    quant = qf
                    del qf
                    gc.collect()
            else:
                quant = q0
                t = time.time(); quant.fit(X); timings["fit_s"] = time.time() - t
                t = time.time(); quant.add(X); timings["add_s"] = time.time() - t
                t = time.time(); ids, _ = quant.search(Q, k_max, self_idx); timings["search_s"] = time.time() - t
                if st.get("predict"):
                    cal = predictor.calibrate(quant, Q[cal_q], X, mu, gt_ids[cal_q], seed=st.get("seed", 0))
            info = quant.info()
            row = {**base, "run_id": rid, **spec, "bytes_per_vec": float(quant.bytes_per_vec),
                   "global_bytes": int(quant.global_bytes), "rotation_based": bool(quant.rotation_based),
                   "info": info, "timings": timings}
            r10 = metrics.recall_vs_exact(ids[:, :10], gt10, 10)
            r100 = metrics.recall_vs_exact(ids[:, :100], gt_ids[:, :100], 100) if k_max >= 100 else None
            nd = metrics.ndcg(ids[:, :10], gains)
            ts = metrics.two_stage(Q, X, ids, gt10, gains, ks)
            row.update({"recall@10": _summ(r10), "recall@100": None if r100 is None else _summ(r100),
                        "ndcg@10": _summ(nd), "ndcg@10_float": float(nd_float.mean()),
                        "delta_ndcg@10": _summ(nd - nd_float),
                        "two_stage": {str(k): {"recall@10": float(v["recall"].mean()), "ndcg@10": float(v["ndcg"].mean())}
                                      for k, v in ts.items()}})
            per_q = {"recall10": r10, "ndcg10": nd, **{f"rescored_recall10_k{k}": v["recall"] for k, v in ts.items()}}
            if cal is not None:
                sim = predictor.simulate(Q, X, mu, cal["kappa_top"], gt_ids, ks=tuple(ks), self_idx=self_idx,
                                         draws=int(st.get("predict_draws", 4)), seed=st.get("seed", 0))
                row["predictor"] = {**cal, "recall@10_pred": float(sim["recall@10"].mean()),
                                    "per_query_pearson": float(np.corrcoef(sim["recall@10"], r10)[0, 1])
                                    if r10.std() > 0 and sim["recall@10"].std() > 0 else None,
                                    "two_stage_pred": {str(k): float(sim[f"rescored_recall@10_k{k}"].mean()) for k in ks}}
                per_q["recall10_pred"] = sim["recall@10"]
            row["total_s"] = time.time() - t0
            json.dump(row, open(out / f"{rid}.json", "w"), indent=1, default=float)
            np.savez_compressed(out / f"{rid}.npz", **per_q)
            pred = row.get("predictor", {}).get("recall@10_pred")
            print(f"  {rid:42s} {row['bytes_per_vec']:8.1f} B  recall@10 {r10.mean():.3f}"
                  f"{'' if pred is None else f' (prev. {pred:.3f})'}  nDCG@10 {nd.mean():.3f}  {row['total_s']:.0f}s",
                  flush=True)
            del quant, q0
            gc.collect()
        except Exception:  # noqa: BLE001 — un metodo che fallisce non ferma la griglia
            err = traceback.format_exc()
            print(f"  {rid}: ERRORE\n{err}", flush=True)
            (out / f"{rid}.error.txt").write_text(err)


def main():
    ap = argparse.ArgumentParser(description="Esegue la griglia di quantizzazione")
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--grid", default="methods", help="'methods' (completa) o 'quick'")
    ap.add_argument("--only", nargs="*", default=None, help="limita ai metodi indicati (es. turboquant klt)")
    ap.add_argument("--skip", nargs="*", default=None, help="esclude i metodi indicati (es. opq)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    st, specs = config.grid(a.grid)
    if a.only:
        specs = [s for s in specs if s["method"] in a.only]
    if a.skip:
        specs = [s for s in specs if s["method"] not in a.skip]
    for d in a.datasets:
        for m in a.models:
            run_pair(d, m, specs, st, force=a.force)


if __name__ == "__main__":
    main()
