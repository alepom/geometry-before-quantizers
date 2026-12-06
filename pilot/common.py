"""Percorsi e utility condivise per i pilota (dati e codice del Lab 2 di search-tech-2026, sola lettura)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ST = Path("/home/alepom/progetti/search-tech-2026")
DATA = ST / "data/esci/prepared/us"
LAB = ST / "labs/02-turboquant"
sys.path.insert(0, str(LAB))

from turboquant import TurboQuant, codebook_distortion, lloyd_max_codebook  # noqa: E402,F401

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
MODELS = ["multilingual-e5-base", "text-embedding-3-large-1536"]
GAIN = {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}
DISC = 1 / np.log2(np.arange(2, 12))


def load(model):
    X = np.load(DATA / f"emb_x_{model}.npy", mmap_mode=None).astype(np.float32, copy=False)
    Q = np.load(DATA / f"emb_q_{model}.npy").astype(np.float32, copy=False)
    return X, Q


def load_qrels():
    corpus = pd.read_parquet(DATA / "corpus.parquet", columns=["product_id"])
    queries = pd.read_parquet(DATA / "queries.parquet")
    qrels = pd.read_parquet(DATA / "qrels.parquet")
    pid2row = {p: i for i, p in enumerate(corpus.product_id)}
    gains, ideal = [], []
    by_q = {qid: g for qid, g in qrels.groupby("query_id")}
    for qid in queries.query_id:
        sub = by_q.get(qid)
        gmap = {} if sub is None else {pid2row[p]: GAIN[l] for p, l in zip(sub.product_id, sub.esci_label) if p in pid2row}
        gains.append(gmap)
        gs = sorted(gmap.values(), reverse=True)[:10]
        ideal.append(float(np.sum(np.array(gs) * DISC[: len(gs)])))
    return gains, np.array(ideal)


def ndcg10_per_query(top, gains, ideal):
    g = np.array([[gains[i].get(int(p), 0.0) for p in row[:10]] for i, row in enumerate(top)])
    dcg = (g * DISC).sum(1)
    return np.where(ideal > 0, dcg / np.maximum(ideal, 1e-12), 0.0)


def exact_top(Q, X, k=10, chunk=100):
    out = np.empty((len(Q), k), np.int64)
    for s in range(0, len(Q), chunk):
        S = Q[s:s + chunk] @ X.T
        p = np.argpartition(-S, k - 1, axis=1)[:, :k]
        o = np.argsort(-np.take_along_axis(S, p, 1), axis=1)
        out[s:s + chunk] = np.take_along_axis(p, o, 1)
    return out


def overlap10(a, b):
    return np.array([len(set(x[:10]) & set(y[:10])) / 10 for x, y in zip(a, b)])
