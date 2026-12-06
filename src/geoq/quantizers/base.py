"""Classe base: i quantizzatori "a ricostruzione" implementano solo _prep_query e _decode."""
from __future__ import annotations

import numpy as np

from ..search import chunked_topk


class Quantizer:
    name = "base"
    needs_queries = False          # True se fit() usa una distribuzione di query (cross-fitting nel runner)
    rotation_based = False         # rientra nella legge rumore/margine con rotazione casuale

    def __init__(self, d: int, bits: float, seed: int = 0):
        self.d, self.bits, self.seed = d, bits, seed
        self.n = 0

    # -- da implementare -------------------------------------------------------
    def fit(self, X: np.ndarray, Q_fit: np.ndarray | None = None):
        return self

    def add(self, X: np.ndarray):
        raise NotImplementedError

    def _prep_query(self, Q: np.ndarray):
        """Trasforma le query una volta sola; restituisce un oggetto passato a _scores."""
        raise NotImplementedError

    def _decode(self, rows: np.ndarray) -> np.ndarray:
        """Ricostruzione (nello spazio in cui _prep_query proietta le query) delle righe richieste."""
        raise NotImplementedError

    def _offset(self, Q: np.ndarray) -> np.ndarray:
        """Termine costante per query (es. <q, μ>): non cambia il ranking, serve per score calibrati."""
        return np.zeros(len(Q), np.float32)

    @property
    def bytes_per_vec(self) -> float:
        raise NotImplementedError

    @property
    def global_bytes(self) -> int:
        return 0

    def info(self) -> dict:
        return {}

    # -- generico ----------------------------------------------------------------
    def _scores(self, Qp, s: int, e: int) -> np.ndarray:
        return Qp @ self._decode(np.arange(s, e)).T

    def search(self, Q: np.ndarray, k: int, self_idx: np.ndarray | None = None, chunk: int = 20_000):
        Qp = self._prep_query(Q)
        off = self._offset(Q)
        ids, sc = chunked_topk(len(Q), self.n, k, lambda s, e: self._scores(Qp, s, e), chunk, self_idx)
        return ids, sc + off[:, None]

    def score_subset(self, Q: np.ndarray, ids: np.ndarray) -> np.ndarray | None:
        Qp = self._prep_query(Q)
        out = np.empty(ids.shape, np.float32)
        for i in range(len(Q)):
            out[i] = self._decode(ids[i]) @ (Qp[i] if isinstance(Qp, np.ndarray) else Qp[i])
        return out + self._offset(Q)[:, None]
