"""Statistiche della geometria di un embedding (solo vettori: nessuna etichetta, nessun indice).

- modo comune: ‖μ‖ e energia centrata E‖x-μ‖²
- spettro della covarianza centrata: participation ratio, rango effettivo, guadagno di codifica
- bit risparmiabili da un quantizzatore nella base PCA rispetto a uno a rotazione casuale:
    alta risoluzione: 10·log10(G)/6,02 · reverse water-filling (gaussiano) per bitrate finito
- asimmetria query/documenti e "rogue dimensions" (curtosi, dispersione delle deviazioni standard)
- margini: gap tra 10° e 11° score esatto, normalizzato dal rumore unitario ‖q‖·rms(‖x-μ‖)/√d
"""
from __future__ import annotations

import numpy as np

RATES = (0.5, 1, 2, 4)


def spectrum(X: np.ndarray, sample: int = 100_000, seed: int = 0):
    rng = np.random.default_rng(seed)
    mu = X.mean(0)
    xs = X[rng.choice(len(X), min(len(X), sample), replace=False)] - mu
    lam, U = np.linalg.eigh((xs.T @ xs / len(xs)).astype(np.float64))
    return mu, lam[::-1].clip(1e-12), U[:, ::-1]


def rwf_distortion(v: np.ndarray, total_bits: float) -> float:
    """Distorsione minima (gaussiana) con reverse water-filling: Σ min(θ, v_j), con Σ ½log2(v_j/θ)+ = R."""
    lo, hi = np.log(v.min()) - 50, np.log(v.max())
    for _ in range(200):
        th = np.exp((lo + hi) / 2)
        r = 0.5 * np.log2(np.maximum(v / th, 1.0)).sum()
        lo, hi = (lo, np.log(th)) if r < total_bits else (np.log(th), hi)
    th = np.exp((lo + hi) / 2)
    return float(np.minimum(th, v).sum())


def rwf_bits_saved(lam: np.ndarray, w: np.ndarray, b: float) -> float:
    """Bit/dim risparmiati dalla base PCA (reverse water-filling) rispetto alla rotazione casuale,
    con errore pesato da w (w=1: MSE; w=2° momento delle query: errore sugli score)."""
    d = len(lam)
    d_obl = w.sum() * lam.mean() * 2 ** (-2 * b)          # errore isotropo dopo rotazione casuale
    d_klt = rwf_distortion(w * lam, b * d)
    return float(0.5 * np.log2(d_obl / d_klt))


def geometry(X: np.ndarray, Q: np.ndarray, exact_scores: np.ndarray | None = None, seed: int = 0) -> dict:
    n, d = X.shape
    mu, lam, U = spectrum(X, seed=seed)
    p = lam / lam.sum()
    gm = lambda v: float(np.exp(np.log(v).mean()))  # noqa: E731
    wq = ((Q @ U) ** 2).mean(0)
    wd = lam + (U.T @ mu) ** 2
    G = {"mse": lam.mean() / gm(lam),
         "doc": wd.mean() * lam.mean() / gm(wd * lam),
         "query": wq.mean() * lam.mean() / gm(wq * lam)}
    k10 = max(1, d // 10)
    rng = np.random.default_rng(seed)
    xc = X[rng.choice(n, min(n, 20_000), replace=False)] - mu
    var = xc.var(0)
    kurt = ((xc - xc.mean(0)) ** 4).mean(0) / np.maximum(var, 1e-20) ** 2
    nx = np.linalg.norm(X - mu, axis=1) if n <= 600_000 else np.linalg.norm(xc, axis=1)
    out = {
        "n": int(n), "d": int(d),
        "mean_norm": float(np.linalg.norm(mu)),
        "centered_energy": float(lam.sum()),
        "centered_norm_mean": float(nx.mean()),
        "centered_norm_cv": float(nx.std() / nx.mean()),
        "participation_ratio": float(lam.sum() ** 2 / (lam**2).sum()),
        "effective_rank": float(np.exp(-(p * np.log(p)).sum())),
        "doc_energy_top10pct_pcs": float(p[:k10].sum()),
        "query_energy_top10pct_pcs": float(wq[:k10].sum() / wq.sum()),
        "query_mean_norm": float(np.linalg.norm(Q.mean(0))),
        "cos_query_mean_doc_mean": float(Q.mean(0) @ mu / (np.linalg.norm(Q.mean(0)) * np.linalg.norm(mu) + 1e-12)),
        "max_over_median_coord_std": float(np.sqrt(var.max() / np.median(var))),
        "max_coord_kurtosis": float(kurt.max()),
    }
    for k, v in G.items():
        out[f"coding_gain_db_{k}"] = float(10 * np.log10(v))
        out[f"bits_saved_highrate_{k}"] = float(10 * np.log10(v) / 6.02)
    for name, w in (("mse", np.ones(d)), ("doc", wd), ("query", wq)):
        for b in RATES:
            out[f"bits_saved_rwf_{name}_b{b:g}"] = rwf_bits_saved(lam, w, b)
    if exact_scores is not None and exact_scores.shape[1] > 10:
        unit = np.linalg.norm(Q, axis=1) * np.sqrt((nx**2).mean()) / np.sqrt(d)
        z = (exact_scores[:, 9] - exact_scores[:, 10]) / unit
        out["margin_z_gap10_median"] = float(np.median(z))
        out["margin_z_gap10_mean_log"] = float(np.mean(np.log(np.maximum(z, 1e-6))))
        # documenti entro ±σ dal 10° score per il rumore di TurboQuant a 1/2/4 bit (κ teorico)
        for b, kappa in ((1, 0.5698), (2, 0.1328), (4, 0.00956)):
            band = np.sqrt(kappa) * unit
            cnt = (np.abs(exact_scores - exact_scores[:, 9:10]) < band[:, None]).sum(1)
            out[f"contested_tq{b}_median"] = float(np.median(cnt))
    return out
