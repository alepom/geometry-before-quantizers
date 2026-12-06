"""Dati veri per la pagina divulgativa (explainer/index.html) → explainer/data.json.

  .venv/bin/python -I scripts/explainer_data.py

Usa: embedding OpenAI di ESCI (mappa, vettore, similarità), risultati della griglia (results/runs.parquet,
results/analysis/*.csv: lancia prima `python -m geoq.analysis`) e gli embedding dei modelli open su SciFact
(anisotropia). Rilanciabile quando arrivano nuovi risultati.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from geoq import analysis, config, embed  # noqa: E402
from geoq import data as gdata  # noqa: E402

OUT = ROOT / "explainer" / "data.json"
MAP_QUERIES = ["green and yellow kids headphones", "veniasa yoga mat", "iphone case 6s mario",
               "long distance running shoes women", "electric guitar without amp", "best vitamins for women 30"]
MAP_LABELS = ["cuffie per bambini", "tappetini yoga", "cover iPhone", "scarpe da corsa", "chitarre elettriche", "vitamine"]
PER_QUERY, BACKGROUND = 45, 160
r3 = lambda x: round(float(x), 3)  # noqa: E731


def title(t: str) -> str:
    t = t.split(". Brand:")[0].strip()
    return t if len(t) <= 78 else t[:75].rsplit(" ", 1)[0] + "…"


def esci_part(rng):
    ds = gdata.load("esci-us")
    X, Q = embed.load_embeddings("esci-us", "openai-3-large-1536")
    ex = np.load(config.CACHE / "exact" / "esci-us" / "openai-3-large-1536.npz")["ids"]
    qrow = {t: i for i, t in enumerate(ds.queries.text)}
    rows, cl = [], []
    for c, qt in enumerate(MAP_QUERIES):
        for j in ex[qrow[qt], :PER_QUERY]:
            if j not in rows:
                rows.append(int(j)); cl.append(c)
    bg = [int(j) for j in rng.choice(len(X), BACKGROUND * 2, replace=False) if j not in rows][:BACKGROUND]
    rows += bg; cl += [-1] * len(bg)
    qi = [qrow[t] for t in MAP_QUERIES]
    from sklearn.manifold import TSNE
    P = np.vstack([X[rows], Q[qi]])
    Y = TSNE(2, perplexity=30, init="pca", random_state=0, metric="cosine").fit_transform(P)
    Y = (Y - Y.min(0)) / (Y.max(0) - Y.min(0))
    texts = ds.corpus.text.values
    points = [{"x": r3(Y[k, 0]), "y": r3(Y[k, 1]), "c": cl[k], "t": title(texts[j])} for k, j in enumerate(rows)]
    queries = [{"x": r3(Y[len(rows) + c, 0]), "y": r3(Y[len(rows) + c, 1]), "q": qt, "label": MAP_LABELS[c]}
               for c, qt in enumerate(MAP_QUERIES)]

    # bussola delle similarità: per ogni query i primi 5 prodotti e 3 prodotti di altri gruppi
    compass = []
    for c, qt in enumerate(MAP_QUERIES):
        q = Q[qrow[qt]]
        top = [{"t": title(texts[j]), "s": r3(X[j] @ q), "near": True} for j in ex[qrow[qt], :5]]
        far = []
        for c2 in ((c + 1) % 6, (c + 3) % 6, (c + 5) % 6):
            j = int(ex[qrow[MAP_QUERIES[c2]], 0])
            far.append({"t": title(texts[j]), "s": r3(X[j] @ q), "near": False})
        compass.append({"q": qt, "label": MAP_LABELS[c], "items": top + far})

    vec = {"q": MAP_QUERIES[0], "dim": int(Q.shape[1]), "v": [round(float(x), 4) for x in Q[qrow[MAP_QUERIES[0]]]]}
    rand = rng.choice(len(X), (3000, 2))
    esci_rand_cos = float(np.mean(np.sum(X[rand[:, 0]] * X[rand[:, 1]], 1)))
    return {"map": {"points": points, "queries": queries, "labels": MAP_LABELS}, "compass": compass,
            "vector": vec, "esci_random_cos": r3(esci_rand_cos), "esci_n": int(len(X))}


def anisotropy(rng):
    out = []
    for p in sorted((config.CACHE / "emb" / "scifact").glob("*/corpus.npy")):
        m = p.parent.name
        X = np.load(p)
        mu = X.mean(0)
        i = rng.choice(len(X), (4000, 2))
        cos = np.sum(X[i[:, 0]] * X[i[:, 1]], 1)
        Xc = X - mu
        Xc /= np.linalg.norm(Xc, axis=1, keepdims=True)
        cosc = np.sum(Xc[i[:, 0]] * Xc[i[:, 1]], 1)
        out.append({"model": analysis.short(m), "mu": r3(np.linalg.norm(mu)), "cos": r3(cos.mean()),
                    "cos_centered": r3(cosc.mean())})
    return sorted(out, key=lambda r: -r["mu"])


def results_part():
    # protocol v1: until the confirmatory run, only the collections already seen (plus the ESCI pilot pair)
    df = analysis.load(datasets=analysis.EXPLORATORY_DATASETS, pairs=[("esci-us", "openai-3-large-1536")])
    A = config.RESULTS / "analysis"
    var = pd.read_csv(A / "t1_varianza.csv")
    dom = pd.read_csv(A / "t1_dominanza.csv")
    tax = pd.read_csv(A / "t3_tassa.csv")
    ks = pd.read_csv(A / "k_star.csv")

    # frontiera memoria/qualità su SciFact, un modello per linea
    sf = df[df.dataset == "scifact"]
    frontier = []
    for m, g in sf.groupby("model"):
        fr = analysis.pareto(g)
        fl = g[g.method == "float32"].iloc[0]
        frontier.append({"model": analysis.short(m), "d": int(fl.d), "float": [r3(fl.bytes_per_vec), r3(fl["ndcg@10"])],
                         "pts": [[r3(r.bytes_per_vec), r3(r["ndcg@10"]), r.run_id] for _, r in fr.iterrows()]})

    # bit per numero: OpenAI-3-large (1536) su ESCI
    e = df[(df.dataset == "esci-us") & (df.model == "openai-3-large-1536")].set_index("run_id")
    bits = []
    for b in (1, 2, 4):
        row = {"b": b}
        for key, rid in (("tq", f"turboquant_b{b}_centered"), ("klt", f"klt_b{b}_weighting-doc")):
            if rid in e.index:
                r = e.loc[rid]
                row[key] = {"recall": r3(r["recall@10"]), "ndcg": r3(r["ndcg@10"]), "bytes": r3(r.bytes_per_vec),
                            "ts": {str(k): r3(r[f"ts_recall@10_k{k}"]) for k in (10, 20, 50, 100, 200, 500, 1000)
                                   if f"ts_recall@10_k{k}" in r and pd.notna(r[f"ts_recall@10_k{k}"])}}
        bits.append(row)
    if "sq_b8" in e.index:
        r = e.loc["sq_b8"]
        bits.append({"b": 8, "sq": {"recall": r3(r["recall@10"]), "ndcg": r3(r["ndcg@10"]), "bytes": r3(r.bytes_per_vec)}})
    esci_float_ndcg = r3(e.loc["float32", "ndcg@10"]) if "float32" in e.index else None

    p = df.dropna(subset=["pred_recall@10_pred"])
    pred = [[r3(a), r3(b), analysis.GROUP.get(f, "altri")] for a, b, f in
            zip(p["pred_recall@10_pred"], p["recall@10"], p.family)]
    perr = (p["pred_recall@10_pred"] - p["recall@10"]).abs()
    nb = ~p.family.str.startswith("bin")

    v = var[var.metodi == "tutti"]
    t = tax.dropna(subset=["risparmio_osservato"])
    k = ks[ks.bits.isin([1, 2, 4])].groupby(["family", "bits"]).k_star.median().reset_index()
    top_dom = dom.sort_values("memoria_in_meno", ascending=False).head(6)
    return {
        "frontier": frontier, "bits": bits, "esci_float_ndcg": esci_float_ndcg, "predictor": pred,
        "pred_mae": r3(perr[nb].mean()), "pred_mae_bin": r3(perr[~nb].mean()),
        "variance": {"model": r3(v.quota_modello.median()), "method": r3(v.quota_metodo.median()),
                     "inter": r3(v.quota_interazione.median()), "range_models": r3(v.escursione_tra_modelli.median()),
                     "range_methods": r3(v.escursione_tra_metodi.median()), "n": int(len(v))},
        "dominance": {"cases": int(len(dom)), "of": int((df.method == "float32").sum()),
                      "median_x": r3(dom.memoria_in_meno.median()),
                      "examples": [{"ds": r.dataset, "win": analysis.short(r.battuto_da), "cfg": r.configurazione,
                                    "bytes": r3(r.byte), "ndcg": r3(r.ndcg), "lose": analysis.short(r.modello_float32),
                                    "lose_bytes": r3(r.byte_float32), "lose_ndcg": r3(r.ndcg_float32)}
                                   for _, r in top_dom.iterrows()]},
        "tax": {w: r3(t[t.pesi == w].risparmio_osservato.median()) for w in ("mse", "doc", "query")},
        "kstar": [{"f": r.family, "b": int(r.bits), "k": None if pd.isna(r.k_star) else int(r.k_star)} for _, r in k.iterrows()],
        "coverage": {d: int(g.model.nunique()) for d, g in df.groupby("dataset")},
    }


def main():
    rng = np.random.default_rng(0)
    out = {"generated": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"), **esci_part(rng),
           "anisotropy": anisotropy(rng), **results_part()}
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")))
    print(f"{OUT}: {OUT.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
