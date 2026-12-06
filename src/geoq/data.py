"""Preparazione e caricamento dei dataset nel formato unificato.

data/<dataset>/corpus.parquet   doc_id (str), text (str)
data/<dataset>/queries.parquet  query_id (str), text (str)
data/<dataset>/qrels.parquet    query_id (str), doc_id (str), gain (float)
data/<dataset>/meta.json

I file scaricati (BEIR) finiscono in data/_downloads/<nome>/, separati dal codice, e vengono
solo letti come dati (JSONL/TSV).
"""
from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from . import config

BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"


def ids_sha1(ids) -> str:
    """Impronta dell'ordine degli id: lega ogni matrice di embedding all'ordine delle righe del dataset."""
    import hashlib
    return hashlib.sha1("\n".join(map(str, ids)).encode()).hexdigest()


# --------------------------------------------------------------------------- preparazione
def prepare(name: str, force: bool = False) -> Path:
    cfg = config.dataset_cfg(name)
    out = config.DATA / name
    if (out / "meta.json").exists() and not force:
        print(f"[data] {name}: già pronto in {out}")
        return out
    out.mkdir(parents=True, exist_ok=True)
    if cfg["source"] == "beir":
        corpus, queries, qrels, extra = _load_beir(name)
    elif cfg["source"] == "search-tech-2026":
        corpus, queries, qrels, extra = _load_esci(cfg)
    else:
        raise ValueError(f"sorgente sconosciuta: {cfg['source']}")

    if cfg.get("max_chars"):
        corpus["text"] = corpus["text"].str.slice(0, int(cfg["max_chars"]))
    # solo query con almeno un giudizio positivo, poi campione riproducibile
    pos = qrels[qrels.gain > 0]
    queries = queries[queries.query_id.isin(set(pos.query_id))]
    mq = cfg.get("max_queries")
    if mq and len(queries) > mq:
        queries = queries.sample(n=mq, random_state=42)
    queries = queries.sort_index().reset_index(drop=True)   # ordine della sorgente, non riordinare
    docs = set(corpus.doc_id)
    qrels = qrels[qrels.query_id.isin(set(queries.query_id)) & qrels.doc_id.isin(docs)].reset_index(drop=True)

    corpus.to_parquet(out / "corpus.parquet", index=False)
    queries.to_parquet(out / "queries.parquet", index=False)
    qrels.to_parquet(out / "qrels.parquet", index=False)
    meta = {"name": name, **cfg, "n_docs": len(corpus), "n_queries": len(queries), "n_qrels": len(qrels),
            "n_qrels_positive": int((qrels.gain > 0).sum()),
            "corpus_ids_sha1": ids_sha1(corpus.doc_id), "queries_ids_sha1": ids_sha1(queries.query_id), **extra}
    json.dump(meta, open(out / "meta.json", "w"), indent=1, ensure_ascii=False)
    print(f"[data] {name}: {len(corpus):,} documenti, {len(queries):,} query, {len(qrels):,} giudizi")
    return out


def _download_beir(name: str) -> Path:
    dl = config.DATA / "_downloads" / name
    target = dl / name
    if (target / "corpus.jsonl").exists():
        return target
    dl.mkdir(parents=True, exist_ok=True)
    zpath = dl / f"{name}.zip"
    if not zpath.exists():
        url = BEIR_URL.format(name=name)
        print(f"[data] scarico {url}")
        with requests.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(zpath, "wb") as f:
                shutil.copyfileobj(r.raw, f)
    with zipfile.ZipFile(zpath) as z:
        for m in z.namelist():  # niente percorsi assoluti o risalite
            if m.startswith("/") or ".." in Path(m).parts:
                raise RuntimeError(f"percorso sospetto nello zip: {m}")
        z.extractall(dl)
    return target


def _load_beir(name: str):
    d = _download_beir(name)
    rows = []
    with open(d / "corpus.jsonl", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            title, text = (o.get("title") or "").strip(), (o.get("text") or "").strip()
            rows.append((str(o["_id"]), f"{title} {text}".strip() if title else text))
    corpus = pd.DataFrame(rows, columns=["doc_id", "text"])
    qs = []
    with open(d / "queries.jsonl", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            qs.append((str(o["_id"]), o["text"]))
    queries = pd.DataFrame(qs, columns=["query_id", "text"])
    qrels = pd.read_csv(d / "qrels" / "test.tsv", sep="\t", dtype={"query-id": str, "corpus-id": str})
    qrels = qrels.rename(columns={"query-id": "query_id", "corpus-id": "doc_id", "score": "gain"})
    qrels["gain"] = qrels["gain"].astype(float)
    return corpus, queries, qrels[["query_id", "doc_id", "gain"]], {"url": BEIR_URL.format(name=name)}


def _load_esci(cfg):
    src = config.SEARCH_TECH / "data/esci/prepared/us"
    c = pd.read_parquet(src / "corpus.parquet")
    q = pd.read_parquet(src / "queries.parquet")
    r = pd.read_parquet(src / "qrels.parquet")
    corpus = pd.DataFrame({"doc_id": c.product_id.astype(str), "text": c.text})
    queries = pd.DataFrame({"query_id": q.query_id.astype(str), "text": q["query"]})
    gains = cfg["gains"]
    qrels = pd.DataFrame({"query_id": r.query_id.astype(str), "doc_id": r.product_id.astype(str),
                          "gain": r.esci_label.map(gains).astype(float)})
    return corpus, queries, qrels, {"path": str(src), "note": "Amazon ESCI (Reddy et al. 2022), campione del Lab 2"}


# --------------------------------------------------------------------------- caricamento
@dataclass
class Dataset:
    name: str
    path: Path

    @cached_property
    def meta(self) -> dict:
        return json.load(open(self.path / "meta.json"))

    @cached_property
    def corpus(self) -> pd.DataFrame:
        return pd.read_parquet(self.path / "corpus.parquet")

    @cached_property
    def queries(self) -> pd.DataFrame:
        return pd.read_parquet(self.path / "queries.parquet")

    @cached_property
    def qrels(self) -> pd.DataFrame:
        return pd.read_parquet(self.path / "qrels.parquet")

    @property
    def n_docs(self) -> int:
        return self.meta["n_docs"]

    def ids_sha1(self, split: str) -> str:
        df = self.queries if split == "queries" else self.corpus
        return ids_sha1(df.query_id if split == "queries" else df.doc_id)

    @cached_property
    def doc_row(self) -> dict:
        return {d: i for i, d in enumerate(self.corpus.doc_id)}

    @cached_property
    def gains(self) -> list[dict[int, float]]:
        """Per ogni query (in ordine), mappa riga del corpus -> guadagno."""
        by_q = {qid: g for qid, g in self.qrels.groupby("query_id")}
        out = []
        for qid in self.queries.query_id:
            g = by_q.get(qid)
            out.append({} if g is None else {self.doc_row[d]: float(x) for d, x in zip(g.doc_id, g.gain)})
        return out

    @cached_property
    def self_idx(self) -> np.ndarray:
        """Riga del documento con lo stesso id della query (-1 se assente o se non va escluso)."""
        if not self.meta.get("exclude_self"):
            return np.full(len(self.queries), -1, np.int64)
        return np.array([self.doc_row.get(q, -1) for q in self.queries.query_id], np.int64)


def load(name: str) -> Dataset:
    p = config.DATA / name
    if not (p / "meta.json").exists():
        raise FileNotFoundError(f"dataset '{name}' non preparato: python -m geoq.data prepare {name}")
    return Dataset(name, p)


def main():
    ap = argparse.ArgumentParser(description="Prepara i dataset nel formato unificato")
    ap.add_argument("cmd", choices=["prepare", "list"])
    ap.add_argument("names", nargs="*")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.cmd == "list":
        for k, v in config.datasets().items():
            ready = (config.DATA / k / "meta.json").exists()
            print(f"{k:12s} {'pronto' if ready else '-':7s} {v.get('domain', '')}")
        return
    for n in a.names or list(config.datasets()):
        prepare(n, force=a.force)


if __name__ == "__main__":
    main()
