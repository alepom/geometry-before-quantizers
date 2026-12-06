"""Decision rules of protocol v1 (H1–H4), applied to the preregistered (collection, model) pairs.

  python -m geoq.confirm                      # confirmatory run: once, as protocol-v1.md says
  python -m geoq.confirm --exploratory        # the collections already seen, to test the code

Writes results/confirm/<set>.json and <set>.md. Only the folders of the selected pairs are read. The rules,
thresholds, populations and seeds are those of protocol-v1.md; changing any of them after the freeze is a deviation
and goes in DEVIATIONS.md.
"""
from __future__ import annotations

import argparse
import json
import re

import numpy as np
import pandas as pd
from scipy import stats

from . import analysis, config
from . import lock as glock

CONFIRMATORY = ["scidocs", "fiqa", "trec-covid", "quora", "esci-us"]
EXPLORATORY = ["scifact", "nfcorpus", "arguana"]
OPEN_MODELS = ["all-minilm-l6-v2", "all-mpnet-base-v2", "e5-base-v2", "multilingual-e5-base",
               "multilingual-e5-large-instruct", "bge-base-en-v1.5", "bge-m3", "gte-modernbert-base",
               "nomic-embed-text-v1.5", "mxbai-embed-large-v1", "snowflake-arctic-embed-m-v2.0", "embeddinggemma-300m",
               "qwen3-embedding-0.6b", "granite-embedding-278m-multilingual"]
API_MODELS = ["openai-3-small", "openai-3-large", "gemini-embedding-001"]   # not on trec-covid (cost)
# seen by the pilots: ESCI with multilingual-e5-base and openai-3-large-1536 (DEVIATIONS.md, D1: the frozen text said
# e5-base-v2); openai-3-large on ESCI holds the same first 1,536 values (Matryoshka), so it is excluded too.
# openai-3-large-1536 is derived, hence never confirmatory.
EXCLUDED_PAIRS = {("esci-us", "multilingual-e5-base"), ("esci-us", "openai-3-large"),
                  ("esci-us", "openai-3-large-1536")}
PASSES = ("quick", "full", "opq")
SEED, DRAWS = 0, 10_000
# H4 covers every method with float32 queries; only the symmetric binary quantizes the query too
FLOAT_QUERY = ["tq", "tq-c", "klt-mse", "klt-doc", "klt-query", "rabitq", "pq", "opq", "sq", "bin-asym", "bin-asym-c"]
TQ_WIDTHS = 6  # centered TurboQuant at 1..6 bits, for H3
RULES = {
    "H1": "model share >= 0.50 in >= 80% of (collection, b) cells, and median model share >= 0.70",
    "H2": "Spearman rho(|mu|, centering gain of TurboQuant at b=2) >= 0.5, 95% bootstrap interval over models excludes 0",
    "H3": "KLT-query, b in {1,2}: not decided if > 25% of cases above the measured range; not supported if > 10% below "
          "it; otherwise Pearson r(observed, predicted saving) >= 0.6 and MAE <= 0.35 nominal bit/dim over in-range cases",
    "H4": "all 11 families with float32 queries present; each: MAE(predicted, measured recall@10) <= 0.02 and "
          "max |error| <= 0.08",
}


def preregistered_pairs() -> list[tuple[str, str]]:
    pairs = [(d, m) for d in CONFIRMATORY for m in OPEN_MODELS]
    pairs += [(d, m) for d in CONFIRMATORY if d != "trec-covid" for m in API_MODELS]
    return [p for p in pairs if p not in EXCLUDED_PAIRS]


def exploratory_pairs() -> list[tuple[str, str]]:
    """Every model run on the exploratory collections, except the derived one (as in the confirmatory set), plus the
    ESCI pilot pair run in the harness (the multilingual-e5-base pilot ran outside it; DEVIATIONS.md, D1)."""
    runs = config.RESULTS / "runs"
    pairs = [(d, p.name) for d in EXPLORATORY for p in sorted((runs / d).glob("*"))
             if p.is_dir() and p.name != "openai-3-large-1536"]
    return pairs + [("esci-us", "openai-3-large-1536")]


def accepted_digests() -> set[str]:
    """The digest of the lock in force, plus any digest a deviation records in DEVIATIONS.md as
    'accepted lock sha256: <64 hex>' (results stamped before a declared re-freeze)."""
    out = {glock.lock_sha256()} - {None}
    dev = config.ROOT / "DEVIATIONS.md"
    if dev.exists():
        out |= set(re.findall(r"accepted lock sha256:\s*([0-9a-f]{64})", dev.read_text()))
    return out


def expected_run_ids(grid: str) -> set[str]:
    return {config.run_id(s) for s in config.grid(grid)[1]} | {"float32"}


def completeness(pairs, passes, grid: str = "methods") -> tuple[list, dict, dict, dict]:
    """Pairs whose folder has every required pass marker and no failed one; the others with the reason; per pair,
    the configurations that raised an error and never succeeded, and those of the grid with no result."""
    runs, ok, missing, errors, absent = config.RESULTS / "runs", [], {}, {}, {}
    expected = expected_run_ids(grid)
    for d, m in pairs:
        f = runs / d / m
        done = {p.stem for p in f.glob("*.json")} if f.exists() else set()
        errs = sorted(r for r in (p.name.removesuffix(".error.txt") for p in f.glob("*.error.txt")) if r not in done) \
            if f.exists() else []
        if errs:
            errors[f"{d}/{m}"] = errs
        if not f.exists():
            missing[f"{d}/{m}"] = "no results"
            continue
        failed = [p for p in passes if (f / f".pass_{p}.failed").exists()]
        undone = [p for p in passes if not (f / f".pass_{p}").exists()]
        if failed:
            missing[f"{d}/{m}"] = f"pass failed: {', '.join(failed)}"
        elif undone:
            missing[f"{d}/{m}"] = f"pass not finished: {', '.join(undone)}"
        else:
            ok.append((d, m))
            if expected - done:
                absent[f"{d}/{m}"] = sorted(expected - done)
    return ok, missing, errors, absent


def h1(df):
    v = analysis.variance(df)
    if v.empty or "metodi" not in v:
        return {"verdict": "no data"}
    v = v[v.metodi == "tutti"]
    if v.empty:
        return {"verdict": "no data"}
    share = float((v.quota_modello >= 0.5).mean())
    med = float(v.quota_modello.median())
    dom = analysis.dominance(df)
    n_float = int((df.method == "float32").sum())
    matched8 = int((dom.memoria_in_meno >= 8).sum()) if not dom.empty else 0
    return {"cells": len(v), "share_cells_model_share_ge_0.5": share, "median_model_share": med,
            "median_method_share": float(v.quota_metodo.median()),
            "descriptive_share_cells_model_gt_method": float((v.quota_modello > v.quota_metodo).mean()),
            "descriptive_float_models_matched_with_8x_less_memory": f"{matched8}/{n_float}",
            "verdict": "supported" if share >= 0.8 and med >= 0.70 else "not supported"}


def h2(df):
    c = analysis.centering(df)
    c = c[c.bits == 2]
    if len(c) < 5:
        return {"verdict": "no data"}
    rho = float(stats.spearmanr(c.norma_media_mu, c.guadagno_centratura)[0])
    # bootstrap over models: each draw takes models with replacement, each with all its pairs
    groups = [(g.norma_media_mu.to_numpy(), g.guadagno_centratura.to_numpy()) for _, g in c.groupby("model")]
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(DRAWS):
        pick = rng.choice(len(groups), len(groups), replace=True)
        x = np.concatenate([groups[i][0] for i in pick])
        y = np.concatenate([groups[i][1] for i in pick])
        if len(np.unique(x)) > 2:
            boot.append(stats.spearmanr(x, y)[0])
    lo, hi = (float(x) for x in np.nanpercentile(boot, [2.5, 97.5]))
    return {"n_pairs": len(c), "n_models": len(groups), "rho": rho, "ci95": [lo, hi],
            "verdict": "supported" if rho >= 0.5 and lo > 0 else "not supported"}


def dispersion_descriptive(df):
    """Range among geometry-aware methods over range among all families. Descriptive only: a subset's range can
    never exceed the full set's, so the ratio is below 1 by construction (pre-freeze review, finding B1)."""
    d = analysis.dispersion(df)
    if d.empty or "bits" not in d:
        return {}
    return {int(b): float(s.escursione_geometria.median() / s.escursione_tutti.median())
            for b, s in d[d.bits.isin([1, 2])].groupby("bits")}


def h3(df, require_widths: int | None = TQ_WIDTHS):
    t = analysis.tax(df)
    if t.empty:
        return {"verdict": "no data"}
    t = t[(t.pesi == "query") & t.bits.isin([1, 2])]
    res = {}
    if require_widths:
        short = t[t.tq_bits_misurati < require_widths]
        res["excluded_incomplete_tq_curve"] = int(len(short))
        t = t[t.tq_bits_misurati >= require_widths]
    if t.empty:
        return {**res, "verdict": "no data"}
    above, below = float((t.fuori_intervallo == "sopra").mean()), float((t.fuori_intervallo == "sotto").mean())
    s = t.dropna(subset=["risparmio_osservato", "risparmio_previsto"])
    res.update({"cases": len(t), "share_above_range": above, "share_below_range": below, "in_range": len(s)})
    if len(s) >= 5:
        r = float(s.risparmio_osservato.corr(s.risparmio_previsto))
        mae = float((s.risparmio_osservato - s.risparmio_previsto).abs().mean())
        res.update({"pearson_r": r, "mae_bits": mae, "median_observed": float(s.risparmio_osservato.median()),
                    "median_predicted": float(s.risparmio_previsto.median())})
    if above > 0.25:
        res["verdict"] = "not decided"
    elif below > 0.10:
        res["verdict"] = "not supported"
    elif len(s) < 5:
        res["verdict"] = "no data"
    else:
        res["verdict"] = "supported" if res["pearson_r"] >= 0.6 and res["mae_bits"] <= 0.35 else "not supported"
    return res


def h4(df, require_all: bool = True):
    rows = df[df.family.isin(FLOAT_QUERY)]
    p = rows.dropna(subset=["pred_recall@10_pred"]).copy()
    p["err"] = p["pred_recall@10_pred"] - p["recall@10"]
    fam = {}
    for f, g in p.groupby("family"):
        fam[f] = {"n": len(g), "mae": float(g.err.abs().mean()), "max_abs": float(g.err.abs().max()),
                  "bias": float(g.err.mean()), "pass": bool(g.err.abs().mean() <= 0.02 and g.err.abs().max() <= 0.08)}
    no_pred = rows[rows["pred_recall@10_pred"].isna()].groupby("family").size().to_dict() if len(rows) else {}
    s = df[~df.family.isin(FLOAT_QUERY) & df.method.str.startswith("binary")].dropna(subset=["pred_recall@10_pred"])
    symmetric = {f: {"n": len(g), "mae": float((g["pred_recall@10_pred"] - g["recall@10"]).abs().mean()),
                     "bias": float((g["pred_recall@10_pred"] - g["recall@10"]).mean())} for f, g in s.groupby("family")}
    absent = [f for f in FLOAT_QUERY if f not in fam]
    failing = [f for f, v in fam.items() if not v["pass"]]
    if not fam:
        verdict = "no data"
    elif require_all and absent:
        verdict = "not decided"
    else:
        verdict = "supported" if not failing else "not supported"
    return {"families": fam, "absent_families": absent, "rows_without_prediction": {k: int(v) for k, v in no_pred.items()},
            "symmetric_binary_descriptive": symmetric, "failing": failing, "verdict": verdict}


def stale_pairs(df: pd.DataFrame, accepted: set[str]) -> list[str]:
    """Pairs with any result or geometry row not stamped with an accepted digest (missing, None, dirty, other)."""
    if df.empty:
        return []
    col = lambda c: df[c] if c in df else pd.Series(None, index=df.index, dtype=object)  # noqa: E731
    bad = df[~col("lock_sha256").isin(accepted) | ~col("geo.lock_sha256").isin(accepted)]
    return sorted({f"{d}/{m}" for d, m in zip(bad.dataset, bad.model)})


def evaluate(name: str, pairs, passes, require_stamp: bool, strict: bool, grid: str = "methods") -> dict:
    if require_stamp:
        st = glock.stamp()
        if st is None or st.startswith("dirty:"):
            raise SystemExit(f"the code is not the frozen one ({st}): python scripts/freeze.py protocol-v1 --check")
    ok, missing, errors, absent = completeness(pairs, passes, grid)
    df = analysis.load(pairs=ok) if ok else pd.DataFrame()
    stale = stale_pairs(df, accepted_digests()) if require_stamp else []
    if stale:
        df = df[~(df.dataset + "/" + df.model).isin(stale)]
    res = {"set": name, "lock_sha256": glock.lock_sha256(), "pairs_expected": len(pairs),
           "pairs_used": len(ok) - len(stale), "missing": missing, "stale_not_from_frozen_code": stale,
           "config_errors": errors, "configs_without_result": absent,
           "coverage": {d: int(g.model.nunique()) for d, g in df.groupby("dataset")} if len(df) else {},
           "rules": RULES}
    if len(df):
        res.update({"H1": h1(df), "H2": h2(df), "H3": h3(df, TQ_WIDTHS if strict else None),
                    "H4": h4(df, require_all=strict), "descriptive_dispersion_ratio": dispersion_descriptive(df)})
    else:
        res.update({h: {"verdict": "no data"} for h in ("H1", "H2", "H3", "H4")})
    out = config.RESULTS / "confirm"
    out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / f"{name}.json", "w"), indent=1, default=float)
    lines = [f"# Protocol v1 — {name}", "",
             f"Pairs used: {res['pairs_used']} of {res['pairs_expected']} expected; coverage {res['coverage']}.",
             f"Missing: {len(missing)}; not from the frozen code: {len(stale)}; pairs with configuration errors: "
             f"{len(errors)}; pairs with configurations of the grid without a result: {len(absent)} "
             f"(details in {name}.json).", "",
             "| hypothesis | rule | verdict |", "|---|---|---|"]
    lines += [f"| {h} | {RULES[h]} | **{res[h]['verdict']}** |" for h in ("H1", "H2", "H3", "H4")]
    lines += ["", "```json", json.dumps({h: res[h] for h in ("H1", "H2", "H3", "H4")}, indent=1, default=float), "```"]
    (out / f"{name}.md").write_text("\n".join(lines) + "\n")
    return res


def main():
    ap = argparse.ArgumentParser(description="Protocol v1 decision rules")
    ap.add_argument("--exploratory", action="store_true",
                    help="collections already seen: quick pass only, no lock stamp required (code test)")
    a = ap.parse_args()
    if a.exploratory:
        res = evaluate("exploratory", exploratory_pairs(), ("quick",), require_stamp=False, strict=False, grid="quick")
    else:
        res = evaluate("confirmatory", preregistered_pairs(), PASSES, require_stamp=True, strict=True)
    print(f"pairs used {res['pairs_used']}/{res['pairs_expected']}")
    for h in ("H1", "H2", "H3", "H4"):
        print(f"{h:3s} {res[h]['verdict']}")


if __name__ == "__main__":
    main()
