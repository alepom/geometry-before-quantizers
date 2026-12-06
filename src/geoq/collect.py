"""Unisce i risultati in results/runs.parquet (una riga per dataset × modello × metodo),
con le statistiche di geometria e gli attributi del modello come colonne."""
from __future__ import annotations

import json

import pandas as pd

from . import config


def flatten(row: dict) -> dict:
    out = {}
    for k, v in row.items():
        if isinstance(v, dict) and k in ("recall@10", "recall@100", "ndcg@10", "delta_ndcg@10"):
            out[k] = v["mean"]
            out[f"{k}_ci_lo"], out[f"{k}_ci_hi"] = v["ci_lo"], v["ci_hi"]
        elif k == "two_stage":
            for kk, m in v.items():
                out[f"ts_recall@10_k{kk}"] = m["recall@10"]
                out[f"ts_ndcg@10_k{kk}"] = m["ndcg@10"]
        elif k == "predictor":
            for kk, m in v.items():
                if isinstance(m, dict):
                    for k3, m3 in m.items():
                        out[f"pred_ts_recall@10_k{k3}"] = m3
                else:
                    out[f"pred_{kk}"] = m
        elif isinstance(v, dict):
            for kk, m in v.items():
                out[f"{k}.{kk}"] = json.dumps(m) if isinstance(m, (list, dict)) else m
        else:
            out[k] = v
    return out


def collect(datasets: list[str] | None = None, write: bool | None = None,
            pairs: list[tuple[str, str]] | None = None) -> pd.DataFrame:
    """Reads only the folders of `datasets` and of the (dataset, model) `pairs`; everything if both are None.
    runs.parquet/.csv are rewritten only for the full read, so a filtered read never opens or writes the results
    of other collections (protocol v1)."""
    full = datasets is None and pairs is None
    write = full if write is None else write
    runs = config.RESULTS / "runs"
    if full:
        files = sorted(runs.glob("*/*/*.json"))
    else:
        files = [p for d in datasets or [] for p in sorted((runs / d).glob("*/*.json"))]
        files += [p for d, m in pairs or [] for p in sorted((runs / d / m).glob("*.json"))]
    rows = [flatten(json.load(open(p))) for p in files]
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    gfiles = sorted((config.RESULTS / "geometry").glob("*.json"))
    if not full:
        keep_d, keep_p = set(datasets or []), {f"{d}__{m}.json" for d, m in pairs or []}
        gfiles = [p for p in gfiles if p.name.split("__")[0] in keep_d or p.name in keep_p]
    geo = [json.load(open(p)) for p in gfiles]
    if geo:
        g = pd.DataFrame(geo).drop(columns=["n", "d"], errors="ignore")
        g.columns = [c if c in ("dataset", "model") else f"geo.{c}" for c in g.columns]
        df = df.merge(g, on=["dataset", "model"], how="left")
    mcfg = config.models()
    df["provider"] = df.model.map(lambda m: mcfg.get(m, {}).get("provider"))
    df["compression_training"] = df.model.map(lambda m: mcfg.get(m, {}).get("compression_training"))
    if write:
        df.to_parquet(config.RESULTS / "runs.parquet", index=False)
        df.to_csv(config.RESULTS / "runs.csv", index=False)
    return df


EXPLORATORY = ["scifact", "nfcorpus", "arguana"]


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Unisce i risultati (protocollo v1: di default solo le collezioni "
                                             "esplorative, senza scrivere file)")
    ap.add_argument("--all", action="store_true",
                    help="legge tutte le collezioni e scrive results/runs.parquet e .csv: solo dopo l'analisi confermativa")
    ap.add_argument("--show", nargs="*", metavar="DATASET", help="stampa le righe dei dataset indicati")
    a = ap.parse_args()
    if a.show and not a.all and set(a.show) - set(EXPLORATORY):
        raise SystemExit("protocollo v1: prima dell'analisi confermativa si mostrano solo le collezioni esplorative")
    df = collect() if a.all else collect(EXPLORATORY)
    print(f"{len(df)} righe" + (f" → {config.RESULTS / 'runs.parquet'}" if a.all else " (collezioni esplorative)"))
    if a.show and not df.empty:
        cols = ["dataset", "model", "run_id", "bytes_per_vec", "recall@10", "ndcg@10"]
        cols += [c for c in ("pred_recall@10_pred",) if c in df]
        print(df[df.dataset.isin(a.show)][cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
