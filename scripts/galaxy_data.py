"""Data of "the galaxy of meanings", the opening 3D scene of the video → studio-embeddings-motion/video/src/data/galaxy.json.

Real ESCI products embedded by OpenAI text-embedding-3-large at 1,536 dimensions (the model of the explainer's map):
- a 3D layout (PCA to 50 dimensions, then t-SNE in 3D) of a random sample of the catalogue plus every product the
  chosen searches retrieve, with the searches themselves placed in the same layout;
- groups by k-means in the 50-dimensional space, with the most frequent title words of each (to name them by hand);
- for each search, its exact top 10 (float32) and the top 10 that a compressed index really returns at 8 bits (scalar)
  and 4, 2, 1 bits (KLT with document weights), the configurations of the explainer's "less ink" figure.

It reads the embeddings (external disk), the exact top-k cache and the dataset; it writes only the JSON of the video.
Descriptive material for the video, outside the protocol: no rule reads it.

  OMP_NUM_THREADS=4 nice .venv/bin/python -I scripts/galaxy_data.py
"""
from __future__ import annotations

import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from geoq import config, embed  # noqa: E402
from geoq import data as gdata  # noqa: E402
from geoq.quantizers import make  # noqa: E402

OUT = ROOT.parent / "studio-embeddings-motion" / "video" / "src" / "data" / "galaxy.json"
DATASET, MODEL = "esci-us", "openai-3-large-1536"
SEARCHES = ["green and yellow kids headphones", "veniasa yoga mat", "iphone case 6s mario",
            "long distance running shoes women", "electric guitar without amp", "best vitamins for women 30"]
LABELS_IT = ["cuffie per bambini", "tappetini yoga", "cover iPhone", "scarpe da corsa", "chitarre elettriche", "vitamine"]
LABELS_EN = ["kids headphones", "yoga mats", "iPhone cases", "running shoes", "electric guitars", "vitamins"]
WIDTHS = [(8, {"method": "sq", "bits": 8}, "scalar"), (4, {"method": "klt", "bits": 4, "weighting": "doc"}, "KLT"),
          (2, {"method": "klt", "bits": 2, "weighting": "doc"}, "KLT"), (1, {"method": "klt", "bits": 1, "weighting": "doc"}, "KLT")]
N_BACKGROUND, NEIGHBOURS_PER_SEARCH, K_GROUPS = 20_000, 60, 10
STOP = set("""a an and the of for with in on to by from at or is are be as it its this that set pack pcs piece pieces
inch inches oz lb lbs ml cm mm x new 1 2 3 4 5 6 8 10 12 compatible women men mens womens kids size black white""".split())


def words(title: str) -> list[str]:
    return [w for w in re.findall(r"[a-z]{3,}", title.lower()) if w not in STOP]


def main() -> None:
    t0 = time.time()
    ds = gdata.load(DATASET)
    X, Q = embed.load_embeddings(DATASET, MODEL)
    n, d = X.shape
    qrow = {t: i for i, t in enumerate(ds.queries.text)}
    qi = np.array([qrow[s] for s in SEARCHES])
    exact = np.load(config.CACHE / "exact" / DATASET / f"{MODEL}.npz")["ids"][qi]
    print(f"loaded {n:,} × {d} in {time.time() - t0:.0f} s", flush=True)

    # the top 10 a compressed index really returns, per width
    compressed = {}
    for b, spec, name in WIDTHS:
        t = time.time()
        quant = make(spec, d, 0)
        quant.fit(X)
        quant.add(X)
        ids, _ = quant.search(Q[qi], 10)
        compressed[b] = ids
        kept = [len(set(ids[j].tolist()) & set(exact[j, :10].tolist())) for j in range(len(qi))]
        print(f"{b} bits ({name}): kept {kept} of 10 ({time.time() - t:.0f} s)", flush=True)
        del quant

    # sample: random background plus every product the searches touch
    rng = np.random.default_rng(0)
    touched = set(exact[:, :NEIGHBOURS_PER_SEARCH].ravel().tolist())
    for ids in compressed.values():
        touched |= set(ids.ravel().tolist())
    rest = np.setdiff1d(np.arange(n), np.fromiter(touched, int))
    rows = np.concatenate([np.fromiter(sorted(touched), int), rng.choice(rest, N_BACKGROUND, replace=False)])
    pos = {int(r): k for k, r in enumerate(rows)}

    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    P = np.vstack([X[rows], Q[qi]]).astype(np.float32)
    Z = PCA(50, random_state=0).fit_transform(P)
    t = time.time()
    Y = TSNE(3, perplexity=40, init="pca", random_state=0, learning_rate="auto", max_iter=1000).fit_transform(Z)
    print(f"t-SNE 3D on {len(P):,} points in {time.time() - t:.0f} s", flush=True)
    Y -= Y.mean(0)
    Y /= np.abs(Y).max()
    groups = KMeans(K_GROUPS, n_init=4, random_state=0).fit_predict(Z[:len(rows)])

    titles = ds.corpus.text.values
    clusters = []
    for g in range(K_GROUPS):
        c = Counter(w for r in rows[groups == g] for w in words(titles[r].split(". Brand:")[0]))
        clusters.append({"id": g, "size": int((groups == g).sum()), "words": [w for w, _ in c.most_common(12)]})
        print(g, clusters[-1]["size"], clusters[-1]["words"][:8], flush=True)

    r3 = lambda v: round(float(v), 3)  # noqa: E731
    out = {
        "source": f"{DATASET} × {MODEL}", "model": "OpenAI text-embedding-3-large (1,536 numbers)",
        "catalogue": int(n), "dim": int(d), "shown": int(len(rows)),
        "points": [[r3(y[0]), r3(y[1]), r3(y[2]), int(g)] for y, g in zip(Y[:len(rows)], groups)],
        "clusters": clusters,
        "searches": [{"q": s, "labelIt": LABELS_IT[j], "labelEn": LABELS_EN[j],
                      "pos": [r3(v) for v in Y[len(rows) + j]],
                      "exact": [pos[int(r)] for r in exact[j, :10]],
                      "compressed": {str(b): [pos[int(r)] for r in compressed[b][j]] for b, _, _ in WIDTHS},
                      "kept": {str(b): len(set(compressed[b][j].tolist()) & set(exact[j, :10].tolist()))
                               for b, _, _ in WIDTHS}}
                     for j, s in enumerate(SEARCHES)],
        "widths": [{"bits": b, "method": name, "bytes": d * b // 8} for b, _, name in WIDTHS],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")))
    print(f"written {OUT} ({OUT.stat().st_size // 1024} KB) in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
