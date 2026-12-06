"""Pilota 2 — allocazione dei bit sulle direzioni principali, pesata dalla distribuzione delle query.

Errore sullo score per un quantizzatore nella base PCA (y = Uᵀ(x - μ), coordinate quantizzate
indipendentemente con b_j bit):
    E_q[(qᵀ U (ŷ - y))²] ≈ Σ_j w_j · λ_j · g(b_j),   w_j = E_q[(u_jᵀ q)²]
dove g(b) è la distorsione di Lloyd-Max per una gaussiana a varianza unitaria.
Allocazione greedy (ottima per g convessa) con budget totale b·d bit:
  KLT-MSE : w_j = 1                        (transform coding classico, solo documenti)
  KLT-DOC : w_j = λ_j + (u_jᵀ μ)²          (secondo momento dei documenti come proxy delle query)
  KLT-QW  : w_j stimato su query disgiunte  (cross-fitting a 2 fold, nessuna fuga di informazione)
Confronto con TurboQuant-mse centrato (stessi bit) e RaBitQ/PQ dal benchmark del Lab 2.
"""
import heapq
import json
import time

import numpy as np
import pandas as pd

from common import (LAB, MODELS, OUT, TurboQuant, exact_top, load, load_qrels,
                    ndcg10_per_query, overlap10)

G = np.array([1.0, 0.3634, 0.1175, 0.03454, 0.009497, 0.002499, 0.000642, 0.0001627, 0.00004105])
BITS = (1, 2, 4)


def allocate(score, total_bits, bmax=8):
    """score_j = w_j·λ_j ; massimizza la riduzione di Σ score_j·g(b_j)."""
    b = np.zeros(len(score), np.int64)
    h = [(-(s * (G[0] - G[1])), j) for j, s in enumerate(score)]
    heapq.heapify(h)
    for _ in range(total_bits):
        gain, j = heapq.heappop(h)
        b[j] += 1
        if b[j] < bmax:
            heapq.heappush(h, (-(score[j] * (G[b[j]] - G[b[j] + 1])), j))
    return b


def lloyd_1d(v, k, iters=30):
    c = np.quantile(v, (np.arange(k) + 0.5) / k)
    for _ in range(iters):
        t = (c[:-1] + c[1:]) / 2
        cell = np.searchsorted(t, v)
        num = np.bincount(cell, weights=v, minlength=k)
        den = np.bincount(cell, minlength=k)
        c = np.where(den > 0, num / np.maximum(den, 1), c)
        c = np.sort(c)
    return c


def quantize(Y, bits, sample_idx):
    Yh = np.zeros_like(Y)
    for j in np.nonzero(bits)[0]:
        c = lloyd_1d(Y[sample_idx, j], 2 ** int(bits[j]))
        t = (c[:-1] + c[1:]) / 2
        Yh[:, j] = c[np.searchsorted(t, Y[:, j])]
    return Yh


def search(Qp, Yh, k=10, chunk=100):
    return exact_top(Qp, Yh, k, chunk)


def main():
    gains, ideal = load_qrels()
    rows = []
    for model in MODELS:
        t0 = time.time()
        X, Q = load(model)
        n, d = X.shape
        gt = exact_top(Q, X, 10)
        nd_float = ndcg10_per_query(gt, gains, ideal).mean()
        rng = np.random.default_rng(0)
        mu = X.mean(0)
        xs = X[rng.choice(n, 50_000, replace=False)] - mu
        lam, U = np.linalg.eigh(xs.T @ xs / len(xs))
        lam, U = lam[::-1].clip(1e-12), U[:, ::-1].copy()
        Y = (X - mu) @ U
        del xs
        Qp = Q @ U
        sample_idx = rng.choice(n, 20_000, replace=False)
        folds = rng.permutation(len(Q)) % 2

        def evaluate(name, b, top):
            r10 = overlap10(top, gt)
            nd = ndcg10_per_query(top, gains, ideal)
            row = {"model": model, "method": name, "bits": b, "recall@10": float(r10.mean()),
                   "ndcg@10": float(nd.mean()), "ndcg@10_float": float(nd_float)}
            rows.append(row)
            print(row, f"{time.time() - t0:.0f}s", flush=True)

        for b in BITS:
            B = b * d
            # KLT-MSE e KLT-DOC: un'unica codifica per tutte le query
            for name, w in [("KLT-MSE", np.ones(d)), ("KLT-DOC", lam + (U.T @ mu) ** 2)]:
                bits = allocate(w * lam, B)
                Yh = quantize(Y, bits, sample_idx)
                evaluate(name, b, search(Qp, Yh))
            # KLT-QW: pesi stimati sull'altro fold di query
            top = np.empty((len(Q), 10), np.int64)
            for f in (0, 1):
                w = (Qp[folds != f] ** 2).mean(0)
                bits = allocate(w * lam, B)
                Yh = quantize(Y, bits, sample_idx)
                idx = np.nonzero(folds == f)[0]
                top[idx] = search(Qp[idx], Yh)
            evaluate("KLT-QW", b, top)
            del Yh
            # TurboQuant-mse centrato, stessa pipeline di valutazione
            tq = TurboQuant(d, b, "mse", seed=0)
            enc = tq.encode(X - mu)
            top, _ = tq.search(Q, enc, 10)
            evaluate("TurboQuant-mse-centered", b, top)
        del X, Y
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "p2_query_weighted_klt.csv", index=False)
    # riferimento: RaBitQ / PQ dal benchmark del Lab 2 (stessi dati, stessa recall@10 vs float32)
    ref = []
    for model in MODELS:
        b = pd.read_csv(LAB / f"results/bench_{model}.csv")
        b = b[b.method.str.contains("RaBitQ|PQ|SQ4")][["method", "bits", "bytes_per_vec", "recall@10", "ndcg@10"]]
        b.insert(0, "model", model)
        ref.append(b)
    pd.concat(ref).to_csv(OUT / "p2_reference_faiss.csv", index=False)
    print(df.pivot_table(index=["model", "method"], columns="bits", values="recall@10").round(3).to_string())


if __name__ == "__main__":
    main()
