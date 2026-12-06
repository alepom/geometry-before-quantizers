"""Baseline semplici: binario (simmetrico e asimmetrico) e scalare per dimensione."""
from __future__ import annotations

import math

import numpy as np

from .base import Quantizer


class BinarySym(Quantizer):
    """Segno di (x - μ) e della query (prassi comune: Hamming). Score = <sgn(q-μ), sgn(x-μ)> = d - 2·Hamming."""
    name = "binary_sym"

    def __init__(self, d, bits=1, seed=0, centered=False):
        super().__init__(d, 1, seed)
        self.centered = centered

    def fit(self, X, Q_fit=None):
        self.mu = X.mean(0).astype(np.float32) if self.centered else np.zeros(self.d, np.float32)
        return self

    def add(self, X):
        self.packed = np.packbits((X - self.mu) > 0, axis=1)
        self.n = len(X)
        return self

    def _prep_query(self, Q):
        return np.where((Q - self.mu) > 0, 1.0, -1.0).astype(np.float32)

    def _decode(self, rows):
        bits = np.unpackbits(self.packed[rows], axis=1)[:, : self.d]
        return bits.astype(np.float32) * 2 - 1

    @property
    def bytes_per_vec(self):
        return math.ceil(self.d / 8)

    @property
    def global_bytes(self):
        return self.mu.nbytes


class BinaryAsym(BinarySym):
    """Query in float32; documento = a ⊙ sgn(x - μ) con a_j = E|x_j - μ_j| (scala globale per dimensione)."""
    name = "binary_asym"
    rotation_based = False

    def fit(self, X, Q_fit=None):
        super().fit(X)
        self.a = np.abs(X - self.mu).mean(0).astype(np.float32)
        return self

    def _prep_query(self, Q):
        return (Q * self.a).astype(np.float32)

    def _offset(self, Q):
        return (Q @ self.mu).astype(np.float32)

    @property
    def global_bytes(self):
        return self.mu.nbytes + self.a.nbytes


class ScalarQuant(Quantizer):
    """Quantizzazione uniforme per dimensione tra min e max del corpus (come FAISS QT_4bit/QT_8bit)."""
    name = "sq"

    def __init__(self, d, bits, seed=0):
        super().__init__(d, int(bits), seed)

    def fit(self, X, Q_fit=None):
        self.lo, hi = X.min(0).astype(np.float32), X.max(0).astype(np.float32)
        self.step = np.maximum(hi - self.lo, 1e-12) / (2**self.bits)
        return self

    def add(self, X, batch=65_536):
        L = 2**self.bits - 1
        self.codes = np.concatenate([np.clip(np.floor((X[s:s + batch] - self.lo) / self.step), 0, L).astype(np.uint8)
                                     for s in range(0, len(X), batch)])
        self.n = len(X)
        return self

    def _prep_query(self, Q):
        return Q

    def _decode(self, rows):
        return self.lo + (self.codes[rows].astype(np.float32) + 0.5) * self.step

    @property
    def bytes_per_vec(self):
        return math.ceil(self.d * self.bits / 8)

    @property
    def global_bytes(self):
        return self.lo.nbytes + self.step.nbytes
