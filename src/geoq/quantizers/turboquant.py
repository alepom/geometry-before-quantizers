"""TurboQuant-mse (Zandieh et al., arXiv 2504.19874, Algoritmo 1), con centratura opzionale.

Rotazione casuale (Haar) + quantizzatore scalare di Lloyd-Max sulla distribuzione di una coordinata
di un vettore uniforme sulla sfera. La norma è salvata a parte (float32) e riapplicata allo score.
Variante "centered": si quantizza x - μ (μ = media del corpus); <q, μ> è costante per query.
Derivato dall'implementazione verificata del Lab 2 (search-tech-2026/labs/02-turboquant).
Per velocità i codici restano in memoria non impacchettati; i byte sono contati impacchettati.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.special import gammaln

from .base import Quantizer


def coordinate_pdf(x: np.ndarray, d: int) -> np.ndarray:
    logc = gammaln(d / 2) - 0.5 * math.log(math.pi) - gammaln((d - 1) / 2)
    return np.exp(logc + (d - 3) / 2 * np.log1p(-x**2))


def lloyd_max_codebook(bits: int, d: int, iters: int = 500, grid: int = 200_001):
    k = 2**bits
    lim = min(1.0 - 1e-9, 8.0 / math.sqrt(d))
    x = np.linspace(-lim, lim, grid)
    w = coordinate_pdf(x, d)
    w /= w.sum()
    cdf = np.cumsum(w)
    c = np.interp((np.arange(k) + 0.5) / k, cdf, x)
    for _ in range(iters):
        t = (c[:-1] + c[1:]) / 2
        cell = np.searchsorted(t, x)
        num = np.bincount(cell, weights=w * x, minlength=k)
        den = np.bincount(cell, weights=w, minlength=k)
        c_new = num / np.maximum(den, 1e-300)
        if np.max(np.abs(c_new - c)) < 1e-12:
            c = c_new
            break
        c = c_new
    return c, (c[:-1] + c[1:]) / 2


def codebook_distortion(c: np.ndarray, d: int, grid: int = 200_001) -> float:
    """D_b = d · E[(y - Q(y))²] per un vettore unitario (0,363 / 0,117 / 0,0345 / 0,0095 per b = 1..4)."""
    lim = min(1.0 - 1e-9, 8.0 / math.sqrt(d))
    x = np.linspace(-lim, lim, grid)
    w = coordinate_pdf(x, d)
    w /= w.sum()
    t = (c[:-1] + c[1:]) / 2
    return float(d * np.sum(w * (x - c[np.searchsorted(t, x)]) ** 2))


def haar_rotation(d: int, rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.standard_normal((d, d)))
    return (q * np.sign(np.diag(r))).astype(np.float32)


class TurboQuantMSE(Quantizer):
    name = "turboquant"
    rotation_based = True

    def __init__(self, d, bits, seed=0, centered=False):
        super().__init__(d, int(bits), seed)
        self.centered = centered
        self.Pi = haar_rotation(d, np.random.default_rng(seed))
        c, t = lloyd_max_codebook(self.bits, d)
        self.centroids, self.thresholds = c.astype(np.float32), t
        self.D_b = codebook_distortion(c, d)

    def fit(self, X, Q_fit=None):
        self.mu = X.mean(0).astype(np.float32) if self.centered else np.zeros(self.d, np.float32)
        return self

    def add(self, X, batch=65_536):
        idx, norms = [], []
        for s in range(0, len(X), batch):
            x = X[s:s + batch] - self.mu
            n = np.linalg.norm(x, axis=1)
            y = (x / np.maximum(n, 1e-12)[:, None]) @ self.Pi.T
            idx.append(np.searchsorted(self.thresholds, y).astype(np.uint8))
            norms.append(n.astype(np.float32))
        self.idx, self.norms = np.concatenate(idx), np.concatenate(norms)
        self.n = len(self.idx)
        return self

    def _prep_query(self, Q):
        return Q @ self.Pi.T

    def _decode(self, rows):
        return self.centroids[self.idx[rows]] * self.norms[rows, None]

    def _offset(self, Q):
        return (Q @ self.mu).astype(np.float32)

    @property
    def bytes_per_vec(self):
        return math.ceil(self.d * self.bits / 8) + 4

    @property
    def global_bytes(self):
        return self.Pi.nbytes + self.mu.nbytes + self.centroids.nbytes

    def info(self):
        return {"D_b": self.D_b, "kappa_theory": self.D_b / (1 - self.D_b)}
