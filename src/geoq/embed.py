"""Calcolo e cache degli embedding, in locale (sentence-transformers su GPU) o via API.

cache/emb/<dataset>/<modello>/{queries,corpus}.npy   float32, L2-normalizzati
cache/emb/<dataset>/<modello>/meta.json              modello, revisione, prefissi, tempi, token
Il calcolo procede a blocchi salvati su disco (parts_*), quindi si riprende dopo un'interruzione.
I provider API sono a pagamento: senza --yes viene stampata solo la stima dei costi.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import requests

from . import config
from . import data as gdata

CHUNK = 20_000
SPLITS = ("queries", "corpus")
ROLE = {"queries": "query", "corpus": "doc"}


def emb_dir(dataset: str, model: str) -> Path:
    return config.CACHE / "emb" / dataset / model


def load_embeddings(dataset: str, model: str) -> tuple[np.ndarray, np.ndarray]:
    """(X corpus, Q query) in float32, con verifica che l'ordine delle righe sia quello del dataset."""
    d = emb_dir(dataset, model)
    if not (d / "corpus.npy").exists() or not (d / "queries.npy").exists():
        raise FileNotFoundError(f"embedding mancanti per {model} su {dataset}: python -m geoq.embed run "
                                f"--models {model} --datasets {dataset}")
    X = np.load(d / "corpus.npy").astype(np.float32, copy=False)
    Q = np.load(d / "queries.npy").astype(np.float32, copy=False)
    ds = gdata.load(dataset)
    meta = json.load(open(d / "meta.json")) if (d / "meta.json").exists() else {}
    for split, E, n in (("corpus", X, ds.n_docs), ("queries", Q, len(ds.queries))):
        if len(E) != n:
            raise ValueError(f"{model}/{dataset}/{split}: {len(E)} righe, il dataset ne ha {n}")
        sha = meta.get(split, {}).get("ids_sha1")
        if sha is None:
            print(f"[embed] attenzione: {model}/{dataset}/{split} senza impronta degli id (cache precedente)")
        elif sha != ds.ids_sha1(split):
            raise ValueError(f"{model}/{dataset}/{split}: ordine delle righe diverso dal dataset — ricalcola o reimporta")
    return X, Q


def _normalize(E: np.ndarray) -> np.ndarray:
    E = np.asarray(E, np.float32)
    return E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)


# --------------------------------------------------------------------------- encoder locali
class STEncoder:
    def __init__(self, cfg: dict):
        import torch
        from sentence_transformers import SentenceTransformer
        self.cfg = cfg
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        kw = {"config_kwargs": cfg["config_kwargs"]} if cfg.get("config_kwargs") else {}
        self.m = SentenceTransformer(cfg["name"], device=dev, trust_remote_code=cfg.get("trust_remote_code", False), **kw)
        _compat_patches(self.m)
        if dev == "cuda":
            dt = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[cfg.get("dtype", "fp16")]
            self.m.to(dt)
        self.m.max_seq_length = cfg.get("max_len", 512)
        self.tokens = 0
        self.info = {"device": dev, "dtype": cfg.get("dtype", "fp16") if dev == "cuda" else "fp32",
                     "revision": _hf_revision(cfg["name"])}

    def encode(self, texts: list[str], role: str) -> np.ndarray:
        prefix = self.cfg.get(f"{role}_prefix", "") or ""
        kw = {}
        if self.cfg.get(f"{role}_prompt_name"):
            kw["prompt_name"] = self.cfg[f"{role}_prompt_name"]
        E = self.m.encode([prefix + t for t in texts], batch_size=self.cfg.get("batch", 64),
                          normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=len(texts) > 2000, **kw)
        return _normalize(E)


def _get_extended_attention_mask(self, attention_mask, input_shape=None, device=None, dtype=None):
    """Versione encoder del metodo rimosso in transformers 5 (serve al codice remoto di nomic-bert)."""
    import torch
    dtype = dtype or next(self.parameters()).dtype
    ext = attention_mask[:, None, :, :] if attention_mask.dim() == 3 else attention_mask[:, None, None, :]
    ext = ext.to(dtype=dtype)
    return (1.0 - ext) * torch.finfo(dtype).min


def _compat_patches(model) -> None:
    """Compatibilità del codice remoto scritto per transformers 4.x.

    - nomic-bert: ripristina get_extended_attention_mask (rimosso in transformers 5);
    - GTE/arctic-v2: in transformers 5 i buffer non persistenti creati in __init__ restano non inizializzati
      (position_ids e cache RoPE contengono memoria casuale): vengono ricostruiti.
    """
    import torch
    from transformers import PreTrainedModel
    for mod in model.modules():
        if isinstance(mod, PreTrainedModel) and not hasattr(type(mod), "get_extended_attention_mask"):
            type(mod).get_extended_attention_mask = _get_extended_attention_mask
        pid = mod._buffers.get("position_ids") if hasattr(mod, "_buffers") else None
        if pid is not None and pid.dim() in (1, 2):
            ref = torch.arange(pid.shape[-1], device=pid.device).expand_as(pid).to(pid.dtype)
            if not torch.equal(pid, ref):
                mod.register_buffer("position_ids", ref.clone(), persistent=False)
        if all(hasattr(mod, a) for a in ("inv_freq", "_set_cos_sin_cache", "base", "dim", "max_position_embeddings")):
            dev = mod.inv_freq.device
            mod.register_buffer("inv_freq", 1.0 / (mod.base ** (torch.arange(0, mod.dim, 2, device=dev).float() / mod.dim)),
                                persistent=False)
            seq = mod.max_position_embeddings * getattr(mod, "scaling_factor", 1)
            mod._set_cos_sin_cache(seq, dev, torch.float32)


def _hf_revision(name: str):
    try:
        from huggingface_hub import HfApi
        return HfApi().model_info(name).sha
    except Exception:
        return None


# --------------------------------------------------------------------------- encoder API
class APIEncoder:
    """Base: batch per numero di testi e caratteri, thread paralleli, retry esponenziale."""
    max_items = 128
    max_chars = 150_000
    threads = 4

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.tokens = 0
        self.info = {"provider": cfg["provider"], "api_model": cfg["name"]}

    def _call(self, batch: list[str], role: str) -> tuple[list[list[float]], int]:
        raise NotImplementedError

    def _call_retry(self, batch, role):
        for attempt in range(7):
            try:
                vecs, tok = self._call(batch, role)
                self.tokens += tok
                return np.asarray(vecs, np.float32)
            except Exception as e:  # noqa: BLE001 — rete/limiti: si riprova
                wait = 2 ** attempt
                print(f"[embed] errore API ({str(e)[:120]}), riprovo tra {wait}s", flush=True)
                time.sleep(wait)
        raise RuntimeError("chiamata API fallita dopo 7 tentativi")

    def encode(self, texts: list[str], role: str) -> np.ndarray:
        mc = int(self.cfg.get("max_chars", 8000))
        texts = [(t or " ")[:mc] for t in texts]
        batches, cur, size = [], [], 0
        for t in texts:
            if cur and (len(cur) >= self.max_items or size + len(t) > self.max_chars):
                batches.append(cur); cur, size = [], 0
            cur.append(t); size += len(t)
        if cur:
            batches.append(cur)
        with ThreadPoolExecutor(self.threads) as ex:
            out = list(ex.map(lambda b: self._call_retry(b, role), batches))
        return _normalize(np.concatenate(out))


class OpenAIEncoder(APIEncoder):
    max_items = 256
    max_chars = 400_000

    def __init__(self, cfg):
        super().__init__(cfg)
        from openai import OpenAI
        self.cli = OpenAI()

    def _call(self, batch, role):
        kw = {"dimensions": self.cfg["dim"]} if self.cfg["name"].startswith("text-embedding-3") else {}
        r = self.cli.embeddings.create(model=self.cfg["name"], input=batch, **kw)
        return [d.embedding for d in r.data], r.usage.total_tokens


class GeminiEncoder(APIEncoder):
    max_items = 100

    def __init__(self, cfg):
        super().__init__(cfg)
        from google import genai
        self.genai = genai
        self.cli = genai.Client(api_key=os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))

    def _call(self, batch, role):
        t = self.genai.types
        r = self.cli.models.embed_content(
            model=self.cfg["name"], contents=batch,
            config=t.EmbedContentConfig(task_type="RETRIEVAL_QUERY" if role == "query" else "RETRIEVAL_DOCUMENT",
                                        output_dimensionality=self.cfg["dim"]))
        return [e.values for e in r.embeddings], sum(len(x) for x in batch) // 4  # token stimati


class VoyageEncoder(APIEncoder):
    max_items = 128

    def _call(self, batch, role):
        r = requests.post("https://api.voyageai.com/v1/embeddings", timeout=120,
                          headers={"Authorization": f"Bearer {os.environ['VOYAGE_API_KEY']}"},
                          json={"input": batch, "model": self.cfg["name"], "output_dtype": "float",
                                "input_type": "query" if role == "query" else "document",
                                "output_dimension": self.cfg["dim"]})
        r.raise_for_status()
        j = r.json()
        return [d["embedding"] for d in sorted(j["data"], key=lambda d: d["index"])], j["usage"]["total_tokens"]


class CohereEncoder(APIEncoder):
    max_items = 96

    def _call(self, batch, role):
        r = requests.post("https://api.cohere.com/v2/embed", timeout=120,
                          headers={"Authorization": f"Bearer {os.environ['CO_API_KEY']}"},
                          json={"model": self.cfg["name"], "texts": batch, "embedding_types": ["float"],
                                "input_type": "search_query" if role == "query" else "search_document",
                                "output_dimension": self.cfg["dim"]})
        r.raise_for_status()
        j = r.json()
        return j["embeddings"]["float"], j.get("meta", {}).get("billed_units", {}).get("input_tokens", 0)


ENCODERS = {"st": STEncoder, "openai": OpenAIEncoder, "gemini": GeminiEncoder,
            "voyage": VoyageEncoder, "cohere": CohereEncoder}


# --------------------------------------------------------------------------- orchestrazione
def estimate(model: str, dataset: str) -> dict:
    cfg = config.model_cfg(model)
    ds = gdata.load(dataset)
    mc = int(cfg.get("max_chars", 10**9))
    chars = sum(min(len(t), mc) for t in ds.corpus.text) + sum(min(len(t), mc) for t in ds.queries.text)
    tok = chars / 4
    price = 0.0 if cfg.get("derive_from") else cfg.get("price_per_mtok")
    return {"model": model, "dataset": dataset, "chars": chars, "tokens_est": int(tok),
            "usd_est": None if price is None else round(tok / 1e6 * price, 2)}


API_KEYS = {"openai": ("OPENAI_API_KEY",), "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
            "voyage": ("VOYAGE_API_KEY",), "cohere": ("CO_API_KEY",)}


class Unavailable(Exception):
    """Il modello non si può calcolare ora (chiave API assente, accesso non concesso, modello di
    partenza mancante): non è un guasto, si riprova a un rilancio successivo."""


def check_available(model: str, dataset: str) -> None:
    cfg = config.model_cfg(model)
    if cfg.get("derive_from"):
        if not (emb_dir(dataset, cfg["derive_from"]) / "corpus.npy").exists():
            raise Unavailable(f"manca {cfg['derive_from']} su {dataset}")
        return
    if cfg["provider"] in API_KEYS and not any(os.environ.get(k) for k in API_KEYS[cfg["provider"]]):
        raise Unavailable(f"chiave assente ({' o '.join(API_KEYS[cfg['provider']])})")
    if cfg.get("gated"):
        from huggingface_hub import auth_check
        try:
            auth_check(cfg["name"])
        except Exception as e:  # noqa: BLE001 — token assente o licenza non accettata
            raise Unavailable(f"accesso a {cfg['name']} non concesso ({type(e).__name__})") from e


def derive(model: str, dataset: str) -> Path:
    """Troncamento Matryoshka: i primi `dim` valori del modello di partenza, rinormalizzati."""
    cfg = config.model_cfg(model)
    src, out = emb_dir(dataset, cfg["derive_from"]), emb_dir(dataset, model)
    out.mkdir(parents=True, exist_ok=True)
    smeta = json.load(open(src / "meta.json"))
    meta = {"model": model, "config": cfg, "dataset": dataset, "derived_from": cfg["derive_from"],
            "truncate": int(cfg["dim"])}
    for split in SPLITS:
        E = _normalize(np.load(src / f"{split}.npy")[:, :cfg["dim"]])
        np.save(out / f"{split}.npy", E)
        meta[split] = {"n": int(len(E)), "dim": int(E.shape[1]), "ids_sha1": smeta[split]["ids_sha1"]}
    json.dump(meta, open(out / "meta.json", "w"), indent=1, ensure_ascii=False)
    print(f"[embed] {model} / {dataset}: derivato da {cfg['derive_from']}")
    return out


def run(model: str, dataset: str, yes: bool = False, splits=SPLITS) -> Path:
    cfg = config.model_cfg(model)
    out = emb_dir(dataset, model)
    todo = [s for s in splits if not (out / f"{s}.npy").exists()]
    if not todo:
        print(f"[embed] {model} / {dataset}: già in cache")
        return out
    check_available(model, dataset)
    if cfg.get("derive_from"):
        return derive(model, dataset)
    if cfg["provider"] != "st" and not yes:
        e = estimate(model, dataset)
        print(f"[embed] {model} / {dataset}: provider a pagamento, stima {e['tokens_est']:,} token "
              f"≈ {e['usd_est']} USD. Rilancia con --yes per procedere.")
        return out
    ds = gdata.load(dataset)
    out.mkdir(parents=True, exist_ok=True)
    enc = ENCODERS[cfg["provider"]](cfg)
    meta_path = out / "meta.json"
    meta = json.load(open(meta_path)) if meta_path.exists() else {}
    meta.update({"model": model, "config": cfg, "dataset": dataset, **enc.info})
    for split in todo:
        texts = (ds.queries if split == "queries" else ds.corpus).text.tolist()
        parts = out / f"parts_{split}"
        parts.mkdir(exist_ok=True)
        t0, tok0 = time.time(), enc.tokens
        for i, s in enumerate(range(0, len(texts), CHUNK)):
            p = parts / f"{i:05d}.npy"
            if p.exists():
                continue
            E = enc.encode(texts[s:s + CHUNK], ROLE[split])
            np.save(p, E.astype(np.float32))
            print(f"[embed] {model} / {dataset} / {split}: {min(s + CHUNK, len(texts)):,}/{len(texts):,}", flush=True)
        E = np.concatenate([np.load(p) for p in sorted(parts.glob("*.npy"))])
        assert len(E) == len(texts), (len(E), len(texts))
        np.save(out / f"{split}.npy", E)
        shutil.rmtree(parts)
        meta[split] = {"n": int(len(E)), "dim": int(E.shape[1]), "seconds": round(time.time() - t0, 1),
                       "tokens": int(enc.tokens - tok0), "ids_sha1": ds.ids_sha1(split),
                       "date": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        json.dump(meta, open(meta_path, "w"), indent=1, ensure_ascii=False)
    return out


def import_lab2() -> None:
    """Importa gli embedding OpenAI (3-large, 1536 dim) di ESCI già pagati nel Lab 2 di search-tech-2026."""
    import pandas as pd
    src = config.SEARCH_TECH / "data/esci/prepared/us"
    ds = gdata.load("esci-us")
    out = emb_dir("esci-us", "openai-3-large-1536")
    out.mkdir(parents=True, exist_ok=True)
    # le righe vengono riallineate per id all'ordine di data/esci-us, qualunque sia l'ordine della sorgente
    src_ids = {"corpus": pd.read_parquet(src / "corpus.parquet", columns=["product_id"]).product_id.astype(str),
               "queries": pd.read_parquet(src / "queries.parquet", columns=["query_id"]).query_id.astype(str)}
    dst_ids = {"corpus": ds.corpus.doc_id, "queries": ds.queries.query_id}
    meta = {"model": "openai-3-large-1536", "config": config.model_cfg("openai-3-large-1536"), "dataset": "esci-us",
            "source": str(src), "note": "importati dal Lab 2 (ottobre 2026); corpus troncato a 600 caratteri, "
            "come in data/esci-us"}
    for split, f in (("corpus", "emb_x_text-embedding-3-large-1536.npy"), ("queries", "emb_q_text-embedding-3-large-1536.npy")):
        pos = {k: i for i, k in enumerate(src_ids[split])}
        rows = np.array([pos[k] for k in dst_ids[split]])
        E = _normalize(np.load(src / f)[rows])
        np.save(out / f"{split}.npy", E)
        meta[split] = {"n": int(len(E)), "dim": int(E.shape[1]), "ids_sha1": ds.ids_sha1(split)}
    json.dump(meta, open(out / "meta.json", "w"), indent=1, ensure_ascii=False)
    print(f"[embed] importati e riallineati in {out}")


def main():
    ap = argparse.ArgumentParser(description="Embedding con cache")
    ap.add_argument("cmd", choices=["run", "estimate", "import-lab2", "status"])
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--datasets", nargs="*", default=[])
    ap.add_argument("--splits", nargs="*", default=list(SPLITS))
    ap.add_argument("--yes", action="store_true", help="autorizza le chiamate API a pagamento")
    a = ap.parse_args()
    if a.cmd == "import-lab2":
        return import_lab2()
    models = a.models or list(config.models())
    dsets = a.datasets or [d for d in config.datasets() if (config.DATA / d / "meta.json").exists()]
    if a.cmd == "status":
        for d in dsets:
            done = [m for m in models if (emb_dir(d, m) / "corpus.npy").exists()]
            print(f"{d:12s} {len(done):2d}/{len(models)}  {', '.join(done)}")
        return
    if a.cmd == "estimate":
        tot = 0.0
        for m in models:
            if config.model_cfg(m)["provider"] == "st":
                continue
            for d in dsets:
                e = estimate(m, d)
                tot += e["usd_est"] or 0
                print(e)
        print(f"totale stimato: {tot:.2f} USD")
        return
    skipped = False
    for d in dsets:
        for m in models:
            try:
                run(m, d, yes=a.yes, splits=a.splits)
            except Unavailable as e:
                print(f"[embed] {m} / {d}: saltato, {e}")
                skipped = True
    if skipped:
        raise SystemExit(3)  # la pipeline lo distingue da un guasto (nessun marker .failed)


if __name__ == "__main__":
    main()
