"""Ricerca esatta e top-k a blocchi (memoria O(query × blocco))."""
from __future__ import annotations

from typing import Callable

import numpy as np


def merge_topk(best_i, best_s, sc, offset, k):
    """Unisce il top-k corrente con un blocco di score (colonne offset..offset+m)."""
    kk = min(k, sc.shape[1])
    top = np.argpartition(-sc, kth=kk - 1, axis=1)[:, :kk]
    cand_i = np.concatenate([best_i, top + offset], axis=1)
    cand_s = np.concatenate([best_s, np.take_along_axis(sc, top, axis=1)], axis=1)
    order = np.argsort(-cand_s, axis=1, kind="stable")[:, :k]
    return np.take_along_axis(cand_i, order, axis=1), np.take_along_axis(cand_s, order, axis=1)


def _mask_self(sc, self_idx, offset):
    if self_idx is None:
        return sc
    m = (self_idx >= offset) & (self_idx < offset + sc.shape[1])
    if m.any():
        r = np.nonzero(m)[0]
        sc[r, self_idx[r] - offset] = -np.inf
    return sc


def chunked_topk(nq: int, n: int, k: int, score_fn: Callable[[int, int], np.ndarray],
                 chunk: int = 50_000, self_idx: np.ndarray | None = None):
    """score_fn(s, e) -> score (nq, e-s) per i documenti [s, e). Restituisce (ids, scores) ordinati."""
    bi = np.empty((nq, 0), np.int64)
    bs = np.empty((nq, 0), np.float32)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        sc = _mask_self(np.asarray(score_fn(s, e), np.float32), self_idx, s)
        bi, bs = merge_topk(bi, bs, sc, s, k)
    return bi, bs


def exact_topk(Q: np.ndarray, X: np.ndarray, k: int, self_idx: np.ndarray | None = None, chunk: int = 50_000):
    return chunked_topk(len(Q), len(X), k, lambda s, e: Q @ X[s:e].T, chunk, self_idx)


def drop_self(ids: np.ndarray, scores: np.ndarray, self_idx: np.ndarray | None, k: int):
    """Per i metodi con ricerca propria (FAISS): toglie il documento-query e tiene i primi k."""
    if self_idx is None or (self_idx < 0).all():
        return ids[:, :k], scores[:, :k]
    oi, os_ = np.empty((len(ids), k), ids.dtype), np.empty((len(ids), k), scores.dtype)
    for r in range(len(ids)):
        keep = ids[r] != self_idx[r]
        oi[r], os_[r] = ids[r][keep][:k], scores[r][keep][:k]
    return oi, os_
