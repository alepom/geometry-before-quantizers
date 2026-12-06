"""Metodi FAISS: PQ, OPQ+PQ e RaBitQ (prodotto scalare, query in float32).

PQ/OPQ: M = d·bits/8 sotto-quantizzatori da 8 bit (2^8 centroidi), quindi bits·d/8 byte per vettore.
RaBitQ: faiss.IndexRaBitQ con nb_bits = bits; il training calcola il centroide (centratura implicita).
  ATTENZIONE: di default FAISS quantizza anche la query (qb=4). Qui qb=0 (query in float32) per
  coerenza con gli altri metodi; il Lab 2 di search-tech-2026 usava il default qb=4.
OPQ: molto lento in FAISS (ogni iterazione riaddestra il PQ): niter e campione di training ridotti.
score_subset usa il DistanceComputer di FAISS (score stimati per id arbitrari).
"""
from __future__ import annotations

import faiss
import numpy as np

from ..search import drop_self
from .base import Quantizer


class FaissQuantizer(Quantizer):
    def __init__(self, d, bits, seed=0, kind="pq", train_size=None, qb=0, opq_niter=10):
        super().__init__(d, int(bits), seed)
        self.kind, self.qb = kind, qb
        self.train_size = train_size or (50_000 if kind == "opq" else 100_000)
        self.name = kind
        self.rotation_based = kind == "rabitq"
        ip = faiss.METRIC_INNER_PRODUCT
        if kind in ("pq", "opq"):
            M = d * self.bits // 8
            if M < 1 or d % M:
                raise ValueError(f"{kind}: d={d} non divisibile in M={M} sotto-spazi")
            pq = faiss.IndexPQ(d, M, 8, ip)
            pq.pq.cp.seed = seed
            if kind == "opq":
                opq = faiss.OPQMatrix(d, M)
                opq.niter = opq_niter
                self.index = faiss.IndexPreTransform(opq, pq)
            else:
                self.index = pq
            self.M = M
        elif kind == "rabitq":
            self.index = faiss.IndexRaBitQ(d, ip) if self.bits == 1 else faiss.IndexRaBitQ(d, ip, self.bits)
            self.index.qb = int(qb)
        else:
            raise ValueError(kind)

    def _codes_index(self):
        return faiss.downcast_index(self.index.index) if isinstance(self.index, faiss.IndexPreTransform) else self.index

    def fit(self, X, Q_fit=None):
        rng = np.random.default_rng(self.seed)
        xt = X[rng.choice(len(X), min(len(X), self.train_size), replace=False)]
        self.index.train(np.ascontiguousarray(xt, dtype=np.float32))
        return self

    def add(self, X):
        self.index.add(np.ascontiguousarray(X, dtype=np.float32))
        self.n = self.index.ntotal
        return self

    def search(self, Q, k, self_idx=None, chunk=None):
        extra = 0 if self_idx is None or (self_idx < 0).all() else 1
        sc, ids = self.index.search(np.ascontiguousarray(Q, dtype=np.float32), k + extra)
        return drop_self(ids, sc, self_idx, k)

    def score_subset(self, Q, ids):
        try:
            inner = self._codes_index()
            Qt = np.ascontiguousarray(Q, dtype=np.float32)
            if isinstance(self.index, faiss.IndexPreTransform):
                Qt = self.index.chain.at(0).apply(Qt)
            dc = inner.get_distance_computer()
            out = np.empty(ids.shape, np.float32)
            for i in range(len(Qt)):
                q = np.ascontiguousarray(Qt[i], dtype=np.float32)
                dc.set_query(faiss.swig_ptr(q))
                out[i] = [dc(int(j)) for j in ids[i]]
            return out
        except Exception:  # noqa: BLE001 — metodo senza DistanceComputer: niente calibrazione
            return None

    @property
    def bytes_per_vec(self):
        return float(self._codes_index().code_size)

    @property
    def global_bytes(self):
        return int(faiss.serialize_index(self.index).nbytes - self.n * self._codes_index().code_size)

    def info(self):
        out = {"code_size": int(self._codes_index().code_size)}
        if self.kind == "rabitq":
            out["qb"] = int(getattr(self.index, "qb", -1))
        return out
