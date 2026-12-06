"""Metriche per query: recall rispetto al float32, nDCG con i giudizi, pipeline a due stadi."""
from __future__ import annotations

import numpy as np


def recall_vs_exact(top: np.ndarray, gt: np.ndarray, k: int = 10) -> np.ndarray:
    """|top_k ∩ gt_k| / k per query (gt = top-k esatto in float32)."""
    return np.array([len(set(a[:k].tolist()) & set(b[:k].tolist())) / k for a, b in zip(top, gt)])


def ndcg(top: np.ndarray, gains: list[dict[int, float]], k: int = 10) -> np.ndarray:
    """nDCG@k con guadagno lineare; l'ideale usa tutti i giudizi della query."""
    disc = 1 / np.log2(np.arange(2, k + 2))
    out = np.zeros(len(top))
    for i, row in enumerate(top):
        g = gains[i]
        dcg = sum(g.get(int(p), 0.0) * disc[j] for j, p in enumerate(row[:k]))
        ideal_g = sorted((v for v in g.values() if v > 0), reverse=True)[:k]
        idcg = float(np.sum(np.array(ideal_g) * disc[: len(ideal_g)]))
        out[i] = dcg / idcg if idcg > 0 else 0.0
    return out


def rescore(Q: np.ndarray, X: np.ndarray, cand: np.ndarray, q_chunk: int = 64) -> np.ndarray:
    """Score esatti in float32 dei candidati (nq, K)."""
    out = np.empty(cand.shape, np.float32)
    for s in range(0, len(Q), q_chunk):
        c = cand[s:s + q_chunk]
        out[s:s + q_chunk] = np.einsum("qd,qkd->qk", Q[s:s + q_chunk], X[c])
    return out


def two_stage(Q, X, cand, gt, gains, ks, k_final: int = 10) -> dict:
    """Prende i primi k candidati del quantizzatore, li riordina in float32 e misura recall/nDCG@10."""
    exact = rescore(Q, X, cand)
    res = {}
    for k in ks:
        k = min(k, cand.shape[1])
        order = np.argsort(-exact[:, :k], axis=1, kind="stable")[:, :k_final]
        top = np.take_along_axis(cand[:, :k], order, axis=1)
        res[k] = {"recall": recall_vs_exact(top, gt, k_final), "ndcg": ndcg(top, gains, k_final)}
    return res


def bootstrap_ci(x: np.ndarray, n: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(np.quantile(m, alpha / 2)), float(np.quantile(m, 1 - alpha / 2))
