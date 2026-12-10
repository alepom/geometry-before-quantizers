#!/usr/bin/env python3
"""Dati del video motion: ~/progetti/studio-embeddings-motion/video/src/data/study.json.

Legge SOLO explainer/data.json (i dati della pagina interattiva "La mappa dei significati") e scrive il JSON che il
video Remotion importa. Nessun numero del video è scritto a mano nei componenti: vengono tutti da qui.

Finché la fonte è la pagina interattiva (dati esplorativi), il JSON ha "provisional": true e il video mostra
"bozza · dati esplorativi" sulle scene con numeri. Dopo l'analisi confermativa lo script andrà esteso per leggere
paper/generated/numbers.tex o i risultati confermativi (scene 6-9 del video); solo allora "provisional" diventerà
false.

Lo script non legge results/, cache/ o logs/ e non scrive nulla dentro questo repository.

Uso:
    .venv/bin/python -I scripts/video_data.py            # scrive nel progetto del video
    .venv/bin/python -I scripts/video_data.py --out X    # scrive altrove
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "explainer" / "data.json"
DEFAULT_OUT = ROOT.parent / "studio-embeddings-motion" / "video" / "src" / "data" / "study.json"

# Bit per numero mostrati nella scena "meno inchiostro" (32 = float32, il riferimento).
INK_LEVELS = (32, 8, 4, 2, 1)


def fail(msg: str) -> None:
    sys.exit(f"video_data: {msg}")


def map_block(d: dict) -> dict:
    m = d["map"]
    points = m["points"]
    labels = m["labels"]
    n_groups = len(labels)
    for p in points:
        if not (-1 <= p["c"] < n_groups):
            fail(f"punto con gruppo fuori intervallo: {p['c']}")
    # I cinque prodotti più vicini a ogni ricerca (dalla "bussola" della pagina), come indici nei punti della mappa.
    compass = {c["q"]: c for c in d["compass"]}
    queries = []
    for q in m["queries"]:
        near_idx: list[int] = []
        near_titles: list[str] = []
        c = compass.get(q["q"])
        if c:
            for it in c["items"]:
                if not it["near"]:
                    continue
                near_titles.append(it["t"])
                i = next((k for k, p in enumerate(points) if p["t"] == it["t"] and k not in near_idx), None)
                if i is not None:
                    near_idx.append(i)
        queries.append({"x": q["x"], "y": q["y"], "q": q["q"], "label": q["label"], "near": near_idx,
                        "nearTitles": near_titles})
    vq = d["vector"]["q"]
    focus = next((i for i, q in enumerate(queries) if q["q"] == vq), 0)
    return {
        "points": [[p["x"], p["y"], p["c"]] for p in points],
        "queries": queries,
        "labels": labels,
        "focus": focus,
    }


def ink_block(d: dict) -> list[dict]:
    dim = d["vector"]["dim"]
    n = d["esci_n"]
    by_b = {r["b"]: r for r in d["bits"]}
    rows = []
    for b in INK_LEVELS:
        if b == 32:
            # Riferimento: i numeri completi. La recall vale 1 per definizione (confronto con sé stessi).
            rows.append({"b": 32, "bytes": dim * 4, "catalogBytes": dim * 4 * n, "recall10": 1.0,
                         "method": "float32", "reference": True})
            continue
        r = by_b.get(b)
        if not r:
            continue
        key = "klt" if "klt" in r else ("sq" if "sq" in r else None)
        if key is None:
            continue
        rows.append({"b": b, "bytes": r[key]["bytes"], "catalogBytes": r[key]["bytes"] * n,
                     "recall10": r[key]["recall"], "method": key, "reference": False})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    d = json.loads(SOURCE.read_text(encoding="utf-8"))
    for k in ("generated", "map", "compass", "vector", "esci_n", "anisotropy", "bits"):
        if k not in d:
            fail(f"manca la chiave {k!r} in {SOURCE}")
    vec = d["vector"]
    if len(vec["v"]) != vec["dim"]:
        fail("la lunghezza del vettore non coincide con dim")

    out = {
        # le scene 6-9 leggono i risultati definitivi dal 10 dicembre 2026: niente più etichetta di bozza
        "provisional": not bool(d.get("final")),
        "provisionalNote": "Dati definitivi: analisi confermativa del paper (\"results\", \"paper\").",
        "source": "explainer/data.json",
        "sourceGenerated": d["generated"],
        # Scena 1: la mappa (430 prodotti reali proiettati in 2D, 6 gruppi + punti presi a caso, c = -1).
        "map": map_block(d),
        # Scena 2: il vettore di una ricerca.
        "vector": {"q": vec["q"], "dim": vec["dim"], "v": vec["v"]},
        "catalog": {"n": d["esci_n"], "numbers": d["esci_n"] * vec["dim"], "floatBytes": vec["dim"] * 4,
                    "floatCatalogBytes": vec["dim"] * 4 * d["esci_n"]},
        # Scena 3: memoria e risultati giusti su 10 al variare dei bit (catalogo ESCI, metodo KLT; 8 bit: scalare).
        "ink": ink_block(d),
        # Scena 4: similarità media tra due testi a caso, prima e dopo la centratura, per modello.
        "anisotropy": [{"model": a["model"], "mu": a["mu"], "cos": a["cos"], "cosCentered": a["cos_centered"]}
                       for a in sorted(d["anisotropy"], key=lambda a: -a["cos"])],
        # Scene 6-8: dopo l'analisi confermativa sono i risultati definitivi delle 80 coppie confermative
        # ("results"), con i numeri chiave del paper ("paper"). "exploratory" resta come alias finché le scene 6-9
        # non leggono "results" (passo B2 del piano); fino ad allora "provisional" resta true e il video mostra
        # l'etichetta di bozza.
        "final": bool(d.get("final")),
        "results": {k: d[k] for k in ("frontier", "frontier_dataset", "frontier_queries", "predictor", "pred_mae",
                                      "pred_mae_bin", "variance", "dominance", "kstar", "tax", "bits",
                                      "esci_float_ndcg", "esci_random_cos", "coverage") if k in d},
        "paper": d.get("paper"),
    }
    out["exploratory"] = out["results"]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"scritto {args.out} ({args.out.stat().st_size // 1024} KB, provisional={out['provisional']})")


if __name__ == "__main__":
    main()
