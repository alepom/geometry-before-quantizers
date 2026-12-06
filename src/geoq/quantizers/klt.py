"""Quantizzatore nella base PCA con allocazione dei bit (transform coding; cfr. Brandt 2010, OPQ 2013).

y = Uᵀ(x - μ); ogni coordinata j riceve b_j bit (anche 0) e un codebook di Lloyd-Max 1-D addestrato sui dati.
Errore sullo score:  E_q[(qᵀU(ŷ - y))²] ≈ Σ_j w_j · λ_j · g(b_j),  g = distorsione di Lloyd-Max gaussiana.
Allocazione greedy (ottima per g convessa) con budget totale round(bits·d) bit, quindi anche frazionario.
  weighting = mse   : w_j = 1                    (classico, solo documenti)
              doc   : w_j = λ_j + (u_jᵀμ)²        (2° momento dei documenti come proxy delle query)
              query : w_j = E[(u_jᵀq)²]           (richiede query di fit: cross-fitting nel runner)
"""
from __future__ import annotations

import heapq
import math

import numpy as np

from .base import Quantizer

# distorsione di Lloyd-Max per una gaussiana a varianza unitaria, b = 0..8
G = np.array([1.0, 0.3634, 0.1175, 0.03454, 0.009497, 0.002499, 0.000642, 0.0001627, 0.00004105])
BMAX = 8


def allocate(score: np.ndarray, total_bits: int, bmax: int = BMAX) -> np.ndarray:
    """Massimizza la riduzione di Σ score_j · g(b_j) con Σ b_j = total_bits."""
    b = np.zeros(len(score), np.int64)
    h = [(-(float(s) * (G[0] - G[1])), j) for j, s in enumerate(score)]
    heapq.heapify(h)
    for _ in range(int(total_bits)):
        if not h:
            break
        _, j = heapq.heappop(h)
        b[j] += 1
        if b[j] < bmax:
            heapq.heappush(h, (-(float(score[j]) * (G[b[j]] - G[b[j] + 1])), j))
    return b


def lloyd_1d(v: np.ndarray, k: int, iters: int = 30) -> np.ndarray:
    c = np.quantile(v, (np.arange(k) + 0.5) / k)
    for _ in range(iters):
        t = (c[:-1] + c[1:]) / 2
        cell = np.searchsorted(t, v)
        num = np.bincount(cell, weights=v, minlength=k)
        den = np.bincount(cell, minlength=k)
        c = np.sort(np.where(den > 0, num / np.maximum(den, 1), c))
    return c


class KLT(Quantizer):
    name = "klt"

    def __init__(self, d, bits, seed=0, weighting="doc", pca_sample=100_000, cb_sample=20_000):
        super().__init__(d, float(bits), seed)
        assert weighting in ("mse", "doc", "query")
        self.weighting = weighting
        self.needs_queries = weighting == "query"
        self.pca_sample, self.cb_sample = pca_sample, cb_sample

    def fit(self, X, Q_fit=None):
        rng = np.random.default_rng(self.seed)
        n = len(X)
        self.mu = X.mean(0).astype(np.float32)
        xs = X[rng.choice(n, min(n, self.pca_sample), replace=False)] - self.mu
        lam, U = np.linalg.eigh((xs.T @ xs / len(xs)).astype(np.float64))
        lam, U = lam[::-1].clip(1e-12), U[:, ::-1]
        if self.weighting == "mse":
            w = np.ones(self.d)
        elif self.weighting == "doc":
            w = lam + (U.T @ self.mu) ** 2
        else:
            if Q_fit is None:
                raise ValueError("KLT con weighting='query' richiede Q_fit")
            w = ((Q_fit @ U) ** 2).mean(0)
        b = allocate(w * lam, round(self.bits * self.d))
        self.active = np.nonzero(b)[0]
        self.b_active = b[self.active]
        self.U = U[:, self.active].astype(np.float32)
        self.lam = lam
        ys = xs[: self.cb_sample] @ self.U
        kmax = 2 ** int(self.b_active.max()) if len(self.active) else 1
        self.C = np.zeros((len(self.active), kmax), np.float32)
        self.T = []
        for j, bj in enumerate(self.b_active):
            c = lloyd_1d(ys[:, j].astype(np.float64), 2 ** int(bj))
            self.C[j, : len(c)] = c
            self.T.append((c[:-1] + c[1:]) / 2)
        return self

    def add(self, X, batch=65_536):
        codes = []
        for s in range(0, len(X), batch):
            y = (X[s:s + batch] - self.mu) @ self.U
            c = np.empty(y.shape, np.uint8)
            for j, t in enumerate(self.T):
                c[:, j] = np.searchsorted(t, y[:, j])
            codes.append(c)
        self.codes = np.concatenate(codes) if codes else np.zeros((0, 0), np.uint8)
        self.n = len(X)
        return self

    def _prep_query(self, Q):
        return Q @ self.U

    def _decode(self, rows):
        return self.C[np.arange(len(self.active))[None, :], self.codes[rows]]

    def _offset(self, Q):
        return (Q @ self.mu).astype(np.float32)

    @property
    def bytes_per_vec(self):
        return math.ceil(int(self.b_active.sum()) / 8)

    @property
    def global_bytes(self):
        return self.U.nbytes + self.C.nbytes + self.mu.nbytes

    def info(self):
        return {"active_dims": int(len(self.active)), "max_bits": int(self.b_active.max()) if len(self.active) else 0,
                "bit_histogram": np.bincount(self.b_active, minlength=BMAX + 1).tolist()}
