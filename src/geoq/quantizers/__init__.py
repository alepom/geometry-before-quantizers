"""Quantizzatori con interfaccia comune.

    q = make(spec, d, seed)          # spec: {"method": ..., "bits": ..., altri parametri}
    q.fit(X, Q_fit=None)              # parametri (rotazione, PCA, codebook, training PQ…)
    q.add(X)                          # codifica il corpus
    ids, scores = q.search(Q, k, self_idx)
    s = q.score_subset(Q, ids)        # score stimati per id dati (calibrazione di κ); None se non disponibile
    q.bytes_per_vec, q.global_bytes   # memoria per vettore (codici + metadati) e parametri condivisi
"""
from __future__ import annotations

from .base import Quantizer  # noqa: F401
from .faiss_q import FaissQuantizer
from .klt import KLT
from .simple import BinaryAsym, BinarySym, ScalarQuant
from .turboquant import TurboQuantMSE

REGISTRY = {
    "turboquant": TurboQuantMSE,
    "klt": KLT,
    "binary_sym": BinarySym,
    "binary_asym": BinaryAsym,
    "sq": ScalarQuant,
    "pq": FaissQuantizer,
    "opq": FaissQuantizer,
    "rabitq": FaissQuantizer,
}


def make(spec: dict, d: int, seed: int = 0) -> Quantizer:
    spec = dict(spec)
    method = spec.pop("method")
    bits = spec.pop("bits")
    cls = REGISTRY[method]
    if cls is FaissQuantizer:
        return FaissQuantizer(d, bits, kind=method, seed=seed, **spec)
    return cls(d, bits, seed=seed, **spec)
