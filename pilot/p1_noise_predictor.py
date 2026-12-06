"""Pilota 1 — la perdita da quantizzazione è prevedibile dalla geometria, senza quantizzare.

Modello di rumore per un quantizzatore a rotazione casuale (TurboQuant-mse, b bit):
    ŝ(q,x)/α ≈ s(q,x) + n_x · ||q|| · sqrt(D_b / ((1 - D_b) d)) · ξ,    ξ ~ N(0,1)
con n_x = norma del vettore effettivamente quantizzato (||x|| oppure ||x - μ|| se centrato),
D_b = distorsione MSE di Lloyd-Max sul vettore unitario, α = 1 - D_b (shrinkage, uguale per tutti).

Il modello di embedding entra solo tramite gli score esatti s(q,x) e le norme n_x;
il quantizzatore entra solo tramite lo scalare D_b.
Confronto recall@10 misurata (quantizzazione vera) vs predetta (rumore simulato), anche per query.
"""
import json
import time

import numpy as np

from common import (MODELS, OUT, TurboQuant, codebook_distortion, exact_top, load,
                    lloyd_max_codebook, overlap10)

BITS = (1, 2, 4)
DRAWS = 4


def geometry(X, Q, n_sample=50_000, seed=0):
    rng = np.random.default_rng(seed)
    mu = X.mean(0)
    xs = X[rng.choice(len(X), n_sample, replace=False)] - mu
    lam = np.linalg.eigvalsh(xs.T @ xs / len(xs))[::-1].clip(1e-12)
    p = lam / lam.sum()
    U = np.linalg.eigh(xs.T @ xs / len(xs))[1][:, ::-1]
    qe = ((Q @ U) ** 2).mean(0)                      # energia delle query per direzione principale
    k10 = max(1, len(lam) // 10)
    std = X.std(0)
    xc = X[:20000] - mu
    kurt = ((xc - xc.mean(0)) ** 4).mean(0) / xc.var(0) ** 2
    return {
        "d": int(X.shape[1]),
        "mean_norm": float(np.linalg.norm(mu)),
        "centered_energy": float(lam.sum()),                       # = E||x-μ||² (≈ 1 - ||μ||² se ||x||=1)
        "participation_ratio": float(lam.sum() ** 2 / (lam ** 2).sum()),
        "effective_rank": float(np.exp(-(p * np.log(p)).sum())),
        "coding_gain_db": float(10 * np.log10(lam.mean() / np.exp(np.log(lam).mean()))),
        "doc_energy_top10pct_pcs": float(p[:k10].sum()),
        "query_energy_top10pct_pcs": float(qe[:k10].sum() / qe.sum()),
        "query_mean_norm": float(np.linalg.norm(Q.mean(0))),
        "cos_query_mean_doc_mean": float(Q.mean(0) @ mu / np.linalg.norm(Q.mean(0)) / np.linalg.norm(mu)),
        "max_over_median_coord_std": float(std.max() / np.median(std)),
        "max_coord_kurtosis": float(kurt.max()),
    }


def predicted(Q, Xin, nx, D, gt, draws=DRAWS, chunk=100, seed=0):
    rng = np.random.default_rng(seed)
    d = Xin.shape[1]
    sig = np.sqrt(D / ((1 - D) * d))
    rec = np.zeros(len(Q))
    nb = np.zeros(len(Q))   # vicini "contesi": item entro ±σ dallo score del 10°
    for s in range(0, len(Q), chunk):
        q = Q[s:s + chunk]
        S = q @ Xin.T
        scale = sig * np.linalg.norm(q, axis=1)[:, None] * nx[None, :]
        s10 = np.sort(np.partition(-S, 9, axis=1)[:, :10], axis=1)[:, -1] * -1
        nb[s:s + chunk] = (np.abs(S - s10[:, None]) < scale).sum(1)
        for _ in range(draws):
            Sn = S + scale * rng.standard_normal(S.shape, dtype=np.float32)
            top = np.argpartition(-Sn, 9, axis=1)[:, :10]
            rec[s:s + chunk] += overlap10(top, gt[s:s + chunk])
    return rec / draws, nb


def main():
    res = {}
    for model in MODELS:
        X, Q = load(model)
        n, d = X.shape
        t0 = time.time()
        geo = geometry(X, Q)
        print(model, json.dumps(geo, indent=None), flush=True)
        gt = exact_top(Q, X, 10)
        mu = X.mean(0)
        rows = []
        for centered in (False, True):
            Xin = X - mu if centered else X
            nx = np.linalg.norm(Xin, axis=1).astype(np.float32)
            for b in BITS:
                D = codebook_distortion(lloyd_max_codebook(b, d)[0], d)
                tq = TurboQuant(d, b, "mse", seed=0)
                enc = tq.encode(Xin)
                top, _ = tq.search(Q, enc, 10)
                meas = overlap10(top, gt)
                pred, nb = predicted(Q, Xin, nx, D, gt)
                r = {"centered": centered, "bits": b, "D_b": D,
                     "recall_measured": float(meas.mean()), "recall_predicted": float(pred.mean()),
                     "per_query_pearson": float(np.corrcoef(meas, pred)[0, 1]),
                     "per_query_mae": float(np.abs(meas - pred).mean()),
                     "median_contested_neighbors": float(np.median(nb))}
                rows.append(r)
                print(model, r, f"{time.time() - t0:.0f}s", flush=True)
        res[model] = {"geometry": geo, "rows": rows}
        del X, Q
    json.dump(res, open(OUT / "p1_noise_predictor.json", "w"), indent=1)


if __name__ == "__main__":
    main()
