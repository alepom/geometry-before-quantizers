"""Legge rumore/margine (contributo C1).

Modello: per ogni coppia (q, x)
    ŝ(q,x) = α·s(q,x) + β_q + ε,     ε ~ N(0, α²·κ·‖q‖²·n_x²/d),   n_x = ‖x - μ‖
β_q è costante per query (modo comune, offset): non cambia il ranking.
Il metodo entra solo con (α, κ); il modello entra con gli score esatti e le norme centrate.

calibrate()  stima α e κ di un quantizzatore da coppie campionate (top esatti + documenti casuali)
simulate()   recall@10 e recall con rescoring prevista, aggiungendo rumore agli score esatti
"""
from __future__ import annotations

import numpy as np

from .metrics import recall_vs_exact


def calibrate(quant, Q: np.ndarray, X: np.ndarray, mu: np.ndarray, gt_ids: np.ndarray,
              n_top: int = 200, n_random: int = 200, seed: int = 0) -> dict | None:
    rng = np.random.default_rng(seed)
    d = X.shape[1]
    ids = np.concatenate([gt_ids[:, :n_top], rng.integers(0, len(X), (len(Q), n_random))], axis=1)
    est = quant.score_subset(Q, ids)
    if est is None:
        return None
    exact = np.einsum("qd,qkd->qk", Q, X[ids])
    nx = np.linalg.norm(X[ids] - mu, axis=2)
    unit2 = (np.linalg.norm(Q, axis=1)[:, None] * nx) ** 2 / d
    ec = est - est.mean(1, keepdims=True)
    sc = exact - exact.mean(1, keepdims=True)
    alpha = float((ec * sc).sum() / (sc * sc).sum())
    r = ec - alpha * sc
    z = r**2 / (alpha**2 * unit2)
    top, rnd = z[:, :n_top], z[:, n_top:]
    return {"alpha": alpha, "kappa": float(z.mean()), "kappa_top": float(top.mean()), "kappa_random": float(rnd.mean()),
            "r2": float(1 - (r**2).sum() / (ec**2).sum())}


def simulate(Q: np.ndarray, X: np.ndarray, mu: np.ndarray, kappa: float, gt: np.ndarray, ks=(10, 100, 1000),
             self_idx: np.ndarray | None = None, draws: int = 4, chunk: int = 64, seed: int = 0) -> dict:
    """Recall@10 senza rescoring e recall@10 dopo rescoring dei primi k candidati, previste (per query)."""
    rng = np.random.default_rng(seed)
    d = X.shape[1]
    Xc = X - mu
    nx = np.linalg.norm(Xc, axis=1).astype(np.float32)
    kmax = max(ks)
    rec = np.zeros(len(Q))
    rec_k = {k: np.zeros(len(Q)) for k in ks}
    for s in range(0, len(Q), chunk):
        q = Q[s:s + chunk]
        S = q @ Xc.T
        if self_idx is not None:
            r = np.nonzero(self_idx[s:s + chunk] >= 0)[0]
            S[r, self_idx[s:s + chunk][r]] = -np.inf
        scale = (np.sqrt(kappa / d) * np.linalg.norm(q, axis=1))[:, None] * nx[None, :]
        g = gt[s:s + chunk, :10]
        for _ in range(draws):
            Sn = S + scale * rng.standard_normal(S.shape, dtype=np.float32)
            top = np.argpartition(-Sn, kmax - 1, axis=1)[:, :kmax]
            top = np.take_along_axis(top, np.argsort(-np.take_along_axis(Sn, top, 1), axis=1), 1)
            rec[s:s + chunk] += recall_vs_exact(top[:, :10], g)
            for k in ks:
                rec_k[k][s:s + chunk] += np.array([len(set(t[:k].tolist()) & set(gg.tolist())) / 10 for t, gg in zip(top, g)])
    return {"recall@10": rec / draws, **{f"rescored_recall@10_k{k}": v / draws for k, v in rec_k.items()}}
