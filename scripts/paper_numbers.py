#!/usr/bin/env python3
"""Every number and table of the paper, generated. The manuscript never types a number.

  .venv/bin/python -I scripts/paper_numbers.py      # writes paper/generated/{meta,numbers}.tex and table_*.tex

Sources, and what they may be:
- the configurations, the dataset metadata and the protocol lock (design numbers);
- the exploratory evidence as frozen with the protocol: results/confirm/exploratory.json read from the git tag
  `protocol-v1`, not from the working tree (the working copy changes as the rest of the exploratory grid runs);
- the confirmatory decision, from results/confirm/confirmatory.json only, once `geoq.confirm` has written it.
  Until then every confirmatory macro prints a visible "pending" mark.

Protocol v1: this script never reads results/runs or results/geometry of the confirmatory collections, and never
logs/run.log. It lives outside the locked patterns (src/geoq, configs, scripts/pipeline.sh, scripts/freeze.py), so
it does not change the stamp of new results. The charts come from scripts/paper_figures.py.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from geoq import config, confirm  # noqa: E402
from geoq.analysis import FAMILIES, SHORT  # noqa: E402
from geoq.quantizers.klt import G as GAUSS_LM  # noqa: E402
from geoq.quantizers.turboquant import codebook_distortion, lloyd_max_codebook  # noqa: E402

GEN = ROOT / "paper" / "generated"
TAG = "protocol-v1"
CONF_JSON = ROOT / "results" / "confirm" / "confirmatory.json"
DEADLINE = "31 January 2027"
PENDING = r"\pending{}"

# ------------------------------------------------------------------ paper metadata (edit here, never in the .tex)
PAPER_VERSION = 2        # 1: internal draft of 9 December 2026, never deposited; 2: revised
VERSION_DATE = "10 December 2026"   # date of this version (deposit on Zenodo), in the version history
AUTHORS = r"Alessio Pomaro\\\small Independent Researcher, ORCID 0009-0008-6975-996X"
REPORT_DOI = "10.5281/zenodo.25042239"     # Zenodo DOI of the paper (reserved 10 December 2026)
SOFTWARE_DOI = "10.5281/zenodo.25042253"   # Zenodo DOI of software and results (reserved 10 December 2026)
# decided by the author on 9 December 2026, as for tracetrim
REPOSITORY = "https://github.com/alepom/geometry-before-quantizers"
CODE_LICENCE = r"the MIT license for the code and CC~BY~4.0 for the paper, the protocol, the documentation and the results"
RELEASED = True          # repository public and archive deposited on 10 December 2026: the text says "are released"
# decided 10 December 2026: on request, so that publication does not wait for a restricted record (it can be added
# later without changing this sentence)
API_EMBEDDINGS = ("available from the author on request, for verification, and not released publicly: they derive from"
                  " texts whose licenses differ by collection, some of them non-commercial")

# decision thresholds of protocol v1, as coded in src/geoq/confirm.py (checked against confirm.RULES below)
THRESH = {"HOneShare": "0.50", "HOneCells": "80\\%", "HOneMedian": "0.70", "HTwoRho": "0.5", "HThreeAbove": "25\\%",
          "HThreeBelow": "10\\%", "HThreeR": "0.6", "HThreeMAE": "0.35", "HFourMAE": "0.02", "HFourMax": "0.08"}

FAMILY_NAME = {
    "tq": "TurboQuant", "tq-c": "centered TurboQuant", "klt-mse": "KLT (MSE)", "klt-doc": "KLT (doc)",
    "klt-query": "KLT (query)", "rabitq": "RaBitQ", "pq": "PQ", "opq": "OPQ", "sq": "scalar",
    "bin-asym": "asymmetric binary", "bin-asym-c": "centered asymmetric binary",
    "bin-sym-c": "centered symmetric binary", "bin-sym": "symmetric binary",
}
COLLECTION_NAME = {"scifact": "SciFact", "nfcorpus": "NFCorpus", "arguana": "ArguAna", "scidocs": "SciDocs",
                   "fiqa": "FiQA", "trec-covid": "TREC-COVID", "quora": "Quora", "esci-us": "ESCI (US)"}
DOMAIN_EN = {"scifact": "scientific claims", "nfcorpus": "medical", "arguana": "counter-arguments",
             "scidocs": "citation prediction", "fiqa": "financial QA", "trec-covid": "biomedical (dense judgements)",
             "quora": "duplicate questions", "esci-us": "product search"}
COLLECTION_CITE = {"scifact": "wadden2020scifact", "nfcorpus": "boteva2016nfcorpus",
                   "arguana": "wachsmuth2018arguana", "scidocs": "cohan2020specter", "fiqa": "maia2018fiqa",
                   "trec-covid": "voorhees2020treccovid", "quora": "thakur2021beir", "esci-us": "reddy2022esci"}
MODEL_CITE = {
    "all-minilm-l6-v2": "reimers2019sbert,wang2020minilm", "all-mpnet-base-v2": "reimers2019sbert,song2020mpnet",
    "e5-base-v2": "wang2022e5", "multilingual-e5-base": "wang2024me5", "multilingual-e5-large-instruct": "wang2024me5",
    "bge-base-en-v1.5": "xiao2024cpack", "bge-m3": "chen2024bgem3", "gte-modernbert-base": "li2023gte,warner2024modernbert",
    "nomic-embed-text-v1.5": "nussbaum2024nomic", "mxbai-embed-large-v1": "mxbai2024",
    "snowflake-arctic-embed-m-v2.0": "yu2024arctic2", "embeddinggemma-300m": "vera2025embeddinggemma",
    "qwen3-embedding-0.6b": "zhang2025qwen3emb", "granite-embedding-278m-multilingual": "awasthy2025granite",
    "openai-3-small": "openai2024emb3", "openai-3-large": "openai2024emb3", "openai-3-large-1536": "openai2024emb3",
    "gemini-embedding-001": "lee2025gemini",
}
TRAINING = {"none": "--", "mrl": "MRL", "mrl+binary": "MRL, binary", "mrl+int": "MRL, int", "qat-native": "native"}
WORDS = "zero one two three four five six seven eight nine ten eleven twelve".split()


# ------------------------------------------------------------------ formatting
def word(n: int) -> str:
    return WORDS[n] if 0 <= n < len(WORDS) else f"{n:,}".replace(",", "{,}")


def num(n: int) -> str:
    return f"{n:,}".replace(",", "{,}")


def dec(x: float, d: int = 2) -> str:
    s = f"{round(x, d) + 0.0:.{d}f}"          # + 0.0: no "-0.000" for values that round to zero
    if s.lstrip("-").strip("0.") == "":
        s = s.lstrip("-")
    return s.replace("-", "$-$", 1) if s.startswith("-") else s


def noise_along_document(b: int, d: int = 768, n: int = 100_000, batch: int = 10_000, seed: int = 0) -> float:
    """rho_b = d Var(y^T w) / E||w||^2 for TurboQuant-mse, by simulation (Appendix A).

    For a Haar rotation the rotated unit vector z is uniform on the sphere and y^T y_hat = z^T Q(z), so the
    fluctuation of the noise along the document needs no rotation matrix. rho_b = 1 would mean isotropic noise.
    """
    import numpy as np
    c, th = lloyd_max_codebook(b, d)
    rng = np.random.default_rng(seed)
    yq, err2, q2 = [], [], []
    for _ in range(n // batch):
        g = rng.standard_normal((batch, d))
        z = g / np.linalg.norm(g, axis=1, keepdims=True)
        qz = c[np.searchsorted(th, z)]
        yq.append((z * qz).sum(1))
        err2.append(((qz - z) ** 2).sum(1))
        q2.append((qz**2).sum(1))
    yq = np.concatenate(yq)
    a = 1 - np.concatenate(err2).mean()                              # shrinkage 1 - D_b
    ew2 = (np.concatenate(q2) - 2 * a * yq + a * a).mean()            # E||w||^2 = D_b (1 - D_b)
    return float(d * yq.var() / ew2)


def sig3(x: float) -> str:
    """Three significant figures, never in exponent form."""
    from math import floor, log10
    return f"{x:.{max(0, 2 - floor(log10(abs(x))))}f}"


def pct(x: float) -> str:
    return f"{round(100 * x)}\\%"


def esc(s: str) -> str:
    return s.replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def lock_digest_at(tag: str) -> str:
    """SHA256 of protocol-v1.lock as committed at a tag (the same digest the stamps carry)."""
    blob = subprocess.run(["git", "show", f"{tag}:{TAG}.lock"], cwd=ROOT, check=True, capture_output=True).stdout
    return hashlib.sha256(blob).hexdigest()


def deviations() -> tuple[list[str], list[str]]:
    """Declared deviations (the '## D<n>' entries of DEVIATIONS.md) and the re-freeze tags protocol-v1-dev<n>."""
    text = (ROOT / "DEVIATIONS.md").read_text()
    entries = re.findall(r"^## (D\d+)\b", text, flags=re.M)
    tags = sorted(git("tag", "--list", f"{TAG}-dev*").split(), key=lambda s: int(s.rsplit("dev", 1)[1]))
    return entries, tags


# ------------------------------------------------------------------ sources
def frozen_exploratory() -> dict:
    """The exploratory evidence as committed with the freeze (the thresholds were set on it)."""
    return json.loads(git("show", f"{TAG}:results/confirm/exploratory.json"))


def confirmatory() -> dict | None:
    """The confirmatory decision, only if geoq.confirm has written it. Nothing else of those collections is read."""
    if not CONF_JSON.exists():
        return None
    d = json.loads(CONF_JSON.read_text())
    if d.get("set") != "confirmatory":
        raise SystemExit(f"{CONF_JSON} does not hold the confirmatory run")
    return d


def frozen_geometry() -> dict[tuple[str, str], dict]:
    """Geometry of the exploratory pairs as committed with the freeze (no labels in these files)."""
    out = {}
    for f in git("ls-tree", "-r", "--name-only", TAG, "results/geometry").splitlines():
        ds, model = Path(f).stem.split("__")
        if ds in confirm.EXPLORATORY:
            out[(ds, model)] = json.loads(git("show", f"{TAG}:{f}"))
    return out


def check_thresholds() -> None:
    """The thresholds printed in the paper are those of the code that decides."""
    r = confirm.RULES
    must = {"H1": ["0.50", "80%", "0.70"], "H2": ["0.5", "95%"], "H3": ["25%", "10%", "0.6", "0.35"],
            "H4": ["0.02", "0.08", "11 families"]}
    for h, toks in must.items():
        for t in toks:
            assert t in r[h], f"threshold {t} of {h} not found in confirm.RULES: the paper would misstate the rule"
    src = (ROOT / "src" / "geoq" / "confirm.py").read_text()
    for lit in ("quota_modello >= 0.5", "share >= 0.8 and med >= 0.70", "rho >= 0.5 and lo > 0", "above > 0.25",
                "below > 0.10", 'res["pearson_r"] >= 0.6 and res["mae_bits"] <= 0.35',
                "g.err.abs().mean() <= 0.02 and g.err.abs().max() <= 0.08", "SEED, DRAWS = 0, 10_000"):
        assert lit in src, f"confirm.py no longer contains {lit!r}: update THRESH and the text"


# ------------------------------------------------------------------ macros
def design_macros() -> dict[str, str]:
    from geoq import lock as glock
    changed = glock.changed()
    if changed:
        raise SystemExit(f"the locked files differ from protocol-v1.lock ({changed[:3]}...): the design numbers "
                         "would not describe the frozen protocol")
    m: dict[str, str] = {}
    pairs = confirm.preregistered_pairs()
    models = config.models()
    metas = {d: json.loads((ROOT / "data" / d / "meta.json").read_text()) for d in COLLECTION_NAME}
    m["NOpenModels"] = word(len(confirm.OPEN_MODELS))
    m["NApiModels"] = word(len(confirm.API_MODELS))
    m["NModels"] = word(len(confirm.OPEN_MODELS) + len(confirm.API_MODELS))
    m["NOpenModelsNum"] = num(len(confirm.OPEN_MODELS))
    m["NApiModelsNum"] = num(len(confirm.API_MODELS))
    m["NConfPairs"] = num(len(pairs))
    m["NConfCollections"] = word(len(confirm.CONFIRMATORY))
    m["NExplCollections"] = word(len(confirm.EXPLORATORY))
    m["NCollections"] = word(len(COLLECTION_NAME))
    m["NFloatFamilies"] = num(len(confirm.FLOAT_QUERY))
    m["NTQWidths"] = word(confirm.TQ_WIDTHS)
    m["NDocsTotal"] = num(sum(v["n_docs"] for v in metas.values()))
    m["NDocsMax"] = num(max(v["n_docs"] for v in metas.values()))
    m["NQueriesMax"] = num(max(int(v.get("max_queries", 0)) for v in config.datasets().values()))
    m["NQueriesTrecCovid"] = word(metas["trec-covid"]["n_queries"]) if metas["trec-covid"]["n_queries"] < 13 \
        else num(metas["trec-covid"]["n_queries"])
    dims = sorted({v["dim"] for k, v in models.items() if k in confirm.OPEN_MODELS + confirm.API_MODELS})
    m["DimMin"], m["DimMax"] = num(dims[0]), num(dims[-1])
    st, specs = config.grid("methods")
    m["RescoreKs"] = ", ".join(num(k) for k in st["rescore_ks"])
    m["KMax"] = num(st["k_max"])
    m["PredictQueries"] = num(st["predict_queries"])
    m["PredictDraws"] = word(st["predict_draws"])
    m["NGridConfigs"] = num(len(config.expand(specs)))
    # protocol
    lock = json.loads((ROOT / f"{TAG}.lock").read_text())
    m["LockDigest"] = glock.lock_sha256()
    m["LockDigestShort"] = m["LockDigest"][:12]
    m["LockFiles"] = num(len(lock["files"]))
    m["FreezeCommit"] = git("rev-list", "-n", "1", "--abbrev-commit", TAG)
    m["FreezeDate"] = git("log", "-1", "--format=%cd", "--date=format:%-d %B %Y", TAG)
    m["FreezeLockDigestShort"] = lock_digest_at(TAG)[:12]
    # deviations: each declared in DEVIATIONS.md, the last re-freeze tagged, every earlier lock still accepted
    entries, tags = deviations()
    if len(entries) != len(tags):
        raise SystemExit(f"DEVIATIONS.md declares {entries} but the re-freeze tags are {tags}")
    last = tags[-1] if tags else TAG
    if lock_digest_at(last) != m["LockDigest"]:
        raise SystemExit(f"protocol-v1.lock is not the one committed at {last}: re-frozen without a declared deviation")
    missing = {lock_digest_at(t) for t in [TAG, *tags]} - confirm.accepted_digests()
    if missing:
        raise SystemExit(f"locks of earlier freezes not accepted in DEVIATIONS.md: {sorted(missing)}")
    n_dev = len(entries)
    m["DeviationsText"] = f"{word(n_dev) if n_dev else 'no'} declared deviation{'' if n_dev == 1 else 's'}"
    m["DevTag"] = last
    m["DevCommit"] = git("rev-list", "-n", "1", "--abbrev-commit", last)
    m["DevDate"] = git("log", "-1", "--format=%cd", "--date=format:%-d %B %Y", last)
    m["AnalysisDeadline"] = DEADLINE
    m["BootDraws"] = num(confirm.DRAWS)
    for k, v in THRESH.items():
        m["Thr" + k] = v
    for bits, name in ((1, "One"), (2, "Two"), (4, "Four")):
        fams = [FAMILY_NAME[f] for f in FAMILIES[bits]]
        m[f"HOneFamilies{name}"] = ", ".join(fams[:-1]) + " and " + fams[-1]
    # anisotropy on the exploratory collections, at the freeze
    import math
    geo = frozen_geometry()
    unused = set(frozen_exploratory().get("missing", {}))           # pairs outside the exploratory rule run
    mus = {k: v["mean_norm"] for k, v in geo.items()
           if k[1] != "openai-3-large-1536" and f"{k[0]}/{k[1]}" not in unused}
    lo, hi = min(mus, key=mus.get), max(mus, key=mus.get)
    m["ExplMuMin"], m["ExplMuMax"] = dec(mus[lo], 3), dec(mus[hi], 3)
    m["ExplMuMinModel"] = f"{SHORT[lo[1]]} on {COLLECTION_NAME[lo[0]]}"
    m["ExplMuMaxModel"] = f"{SHORT[hi[1]]} on {COLLECTION_NAME[hi[0]]}"
    m["ExplCommonShareMax"] = pct(mus[hi] ** 2)
    cm = lambda mu: 0.5 * math.log2(1 / (1 - mu**2))  # noqa: E731  (Equation commonmode)
    m["ExplCmBitsMax"], m["ExplCmBitsMin"] = dec(cm(mus[hi])), dec(cm(mus[lo]))
    # TurboQuant's codebook: D_b and kappa_b = D_b / (1 - D_b), at d = 768 (they depend little on d)
    tqd = {}
    for b in range(1, 7):
        c, _ = lloyd_max_codebook(b, 768)
        D = codebook_distortion(c, 768)
        tqd[b] = D
        m[f"TQD{word(b).capitalize()}"] = sig3(D)
        m[f"TQKappa{word(b).capitalize()}"] = sig3(D / (1 - D))
        # noise along the document relative to isotropic noise (post hoc, added in version 2: Appendix A)
        m[f"TQRho{word(b).capitalize()}"] = f"{noise_along_document(b):.2f}"
    for b in range(1, 5):
        m[f"GaussLM{word(b).capitalize()}"] = sig3(GAUSS_LM[b])
        # gap of the fixed-rate scalar quantizer over the Gaussian rate-distortion bound, g(b) / 2^(-2b)
        m[f"Gap{word(b).capitalize()}"] = f"{GAUSS_LM[b] * 4 ** b:.2f}"
    ratios = [tqd[b] / tqd[b + 1] for b in range(1, 4)]
    m["TQRatioMin"], m["TQRatioMax"] = f"{min(ratios):.1f}", f"{max(ratios):.1f}"
    return m


RULE_KEYS = ["PairsUsed", "PairsExpected", "PairsMissing", "PairsStale", "ConfigErrors", "ConfigsAbsent",
             "VerdictHOne", "VerdictHTwo", "VerdictHThree", "VerdictHFour",
             "HOneCells", "HOneShareCells", "HOneMedianModel", "HOneMedianMethod", "HOneMatched",
             "HTwoPairs", "HTwoModels", "HTwoRho", "HTwoLow", "HTwoHigh",
             "HThreeCases", "HThreeInRange", "HThreeAbove", "HThreeBelow", "HThreeR", "HThreeMAE", "HThreeObs",
             "HThreePred", "HThreeExcluded",
             "HFourWorstMAE", "HFourWorstMAEFamily", "HFourWorstMax", "HFourWorstMaxFamily", "HFourSymMAE",
             "HFourFailing", "HFourAbsent", "HFourRowsNoPred", "HFourFailClause", "DispersionRatio", "DispersionRatioOne",
             "DispersionRatioTwo", "HOneModelGtMethod", "MissingList"]
NA = "--"


def _pairs_text(keys) -> str:
    out = []
    for k in keys:
        ds, model = k.split("/")
        out.append(f"{SHORT.get(model, model)} on {COLLECTION_NAME.get(ds, ds)}")
    return "; ".join(out) if out else "none"


def rule_macros(prefix: str, d: dict | None) -> dict[str, str]:
    """Macros of one run of the rules (Expl = frozen exploratory evidence, Conf = confirmatory).

    Every key is always defined: "pending" before the analysis, "--" for a quantity a rule could not compute (a rule
    that returned "no data", a family without rows), so the manuscript compiles whatever the outcome."""
    if d is None:
        return {prefix + k: PENDING for k in RULE_KEYS}
    m = {k: NA for k in RULE_KEYS}
    m["PairsUsed"] = num(d["pairs_used"])
    m["PairsExpected"] = num(d["pairs_expected"])
    m["PairsMissing"] = num(len(d.get("missing", [])))
    m["PairsStale"] = num(len(d.get("stale_not_from_frozen_code", [])))
    m["ConfigErrors"] = num(sum(len(v) for v in d.get("config_errors", {}).values()))
    m["ConfigsAbsent"] = num(sum(len(v) for v in d.get("configs_without_result", {}).values()))
    m["MissingList"] = _pairs_text(d.get("missing", {}))
    for h, w in (("H1", "One"), ("H2", "Two"), ("H3", "Three"), ("H4", "Four")):
        m[f"VerdictH{w}"] = esc(str(d.get(h, {}).get("verdict", "no data")))
    h1, h2, h3, h4 = (d.get(h, {}) for h in ("H1", "H2", "H3", "H4"))
    if "cells" in h1:
        m["HOneCells"] = num(h1["cells"])
        m["HOneShareCells"] = pct(h1["share_cells_model_share_ge_0.5"])
        if h1.get("descriptive_share_cells_model_gt_method") is not None:   # prespecified descriptive output
            m["HOneModelGtMethod"] = pct(h1["descriptive_share_cells_model_gt_method"])
        m["HOneMedianModel"] = dec(h1["median_model_share"])
        m["HOneMedianMethod"] = dec(h1["median_method_share"])
        a, b = str(h1.get("descriptive_float_models_matched_with_8x_less_memory", "0/0")).split("/")
        m["HOneMatched"] = f"{num(int(a))} of {num(int(b))}"
    if "rho" in h2:
        m["HTwoPairs"], m["HTwoModels"] = num(h2["n_pairs"]), num(h2["n_models"])
        m["HTwoRho"] = dec(h2["rho"])
        m["HTwoLow"], m["HTwoHigh"] = dec(h2["ci95"][0]), dec(h2["ci95"][1])
    m["HThreeExcluded"] = num(h3.get("excluded_incomplete_tq_curve", 0))
    if "cases" in h3:
        m["HThreeCases"] = num(h3["cases"])
        m["HThreeInRange"] = num(h3.get("in_range", 0))
        m["HThreeAbove"] = pct(h3["share_above_range"])
        m["HThreeBelow"] = pct(h3["share_below_range"])
        for k, src in (("HThreeR", "pearson_r"), ("HThreeMAE", "mae_bits"), ("HThreeObs", "median_observed"),
                       ("HThreePred", "median_predicted")):
            if h3.get(src) is not None:
                m[k] = dec(h3[src])
    fam = h4.get("families") or {}
    if fam:
        wm = max(fam, key=lambda f: fam[f]["mae"])
        wx = max(fam, key=lambda f: fam[f]["max_abs"])
        m["HFourWorstMAE"], m["HFourWorstMAEFamily"] = dec(fam[wm]["mae"], 3), FAMILY_NAME.get(wm, wm)
        m["HFourWorstMax"], m["HFourWorstMaxFamily"] = dec(fam[wx]["max_abs"], 3), FAMILY_NAME.get(wx, wx)
    sym = h4.get("symmetric_binary_descriptive") or {}
    if sym:
        m["HFourSymMAE"] = "; ".join(f"{dec(v['mae'], 2)} ({FAMILY_NAME.get(f, f)})" for f, v in sorted(sym.items()))
    if "verdict" in h4 and h4["verdict"] != "no data":
        m["HFourFailing"] = ", ".join(FAMILY_NAME.get(f, f) for f in h4.get("failing", [])) or "none"
        m["HFourAbsent"] = ", ".join(FAMILY_NAME.get(f, f) for f in h4.get("absent_families", [])) or "none"
        m["HFourRowsNoPred"] = num(sum(int(v) for v in (h4.get("rows_without_prediction") or {}).values()))
        # which threshold each failing family broke (version 2): the clause is built here so that it follows
        # the data; a family failing only the mean would need different wording, so stop if one appears
        failing = h4.get("failing", [])
        on_max = [f for f in failing if fam[f]["max_abs"] > 0.08]
        on_mae = [f for f in failing if fam[f]["mae"] > 0.02]
        if failing:
            if any(f not in on_max for f in on_mae):
                raise SystemExit("H4: a family failed only the mean absolute error; rewrite the clause HFourFailClause")
            clause = (f"{word(len(failing)).capitalize()} of the {word(len(fam))} families failed at least one "
                      f"threshold: " + (f"all {word(len(failing))}" if len(on_max) == len(failing)
                                        else word(len(on_max))) + " failed the bound on the largest error")
            if on_mae:
                clause += (", and " + " and ".join(f"the {FAMILY_NAME.get(f, f)} code" for f in on_mae)
                           + " also failed the bound on the mean absolute error ("
                           + ", ".join(dec(fam[f]["mae"], 3) for f in on_mae) + ")")
            m["HFourFailClause"] = clause
        else:
            m["HFourFailClause"] = "no family failed a threshold"
    dr = d.get("descriptive_dispersion_ratio")
    if isinstance(dr, dict) and dr:
        m["DispersionRatio"] = "; ".join(f"{k} bit: {dec(v, 2)}" for k, v in dr.items() if isinstance(v, (int, float)))
        for k, w in (("1", "One"), ("2", "Two")):
            if isinstance(dr.get(k), (int, float)):
                m[f"DispersionRatio{w}"] = dec(dr[k], 2)
    return {prefix + k: v for k, v in m.items()}


# ------------------------------------------------------------------ tables
def table_models() -> str:
    models = config.models()
    rows = []
    for k in confirm.OPEN_MODELS + confirm.API_MODELS + ["openai-3-large-1536"]:
        v = models[k]
        role = "open" if v["provider"] == "st" else ("derived" if v.get("derive_from") else "API")
        ml = num(v["max_len"]) if v.get("max_len") else "--"
        rows.append(f"{SHORT[k]}~\\citep{{{MODEL_CITE[k]}}} & \\texttt{{{esc(v['name'])}}} & {num(v['dim'])} & {ml} & "
                    f"{TRAINING[v.get('compression_training', 'none')]} & {role} \\\\")
    return "\n".join([
        r"\begin{tabular}{llrrll}", r"\toprule",
        r"Model & Checkpoint or API name & $d$ & Max tokens & Trained for compression & Kind \\", r"\midrule",
        *rows, r"\bottomrule", r"\end{tabular}"])


def table_collections() -> str:
    rows = []
    for d in confirm.EXPLORATORY + confirm.CONFIRMATORY:
        mt = json.loads((ROOT / "data" / d / "meta.json").read_text())
        role = "exploratory" if d in confirm.EXPLORATORY else "confirmatory"
        if d == "esci-us":
            role = "confirmatory$^{a}$"
        rows.append(f"{COLLECTION_NAME[d]}~\\citep{{{COLLECTION_CITE[d]}}} & {DOMAIN_EN[d]} & {num(mt['n_docs'])} & "
                    f"{num(mt['n_queries'])} & {role} \\\\")
    return "\n".join([r"\begin{tabular}{llrrl}", r"\toprule",
                      r"Collection & Domain & Documents & Queries & Role \\", r"\midrule",
                      *rows, r"\bottomrule", r"\end{tabular}"])


GRID_ROWS = [
    # (grid method, centered?, family label, data-aware?, query, stored side information)
    ("binary_sym", "Binary, symmetric", r"$\pm$", "no", r"binarized ($q-\mu$ if centered)", "--"),
    ("binary_asym", "Binary, asymmetric", r"$\pm$", "scale only", "float32", "--"),
    ("turboquant", "TurboQuant-mse~\\citep{zandieh2025turboquant}", r"$\pm$ (1--4); centered (5, 6)", "no",
     "float32", "norm (4 B)"),
    ("rabitq", "RaBitQ (FAISS)~\\citep{gao2024rabitq,douze2024faiss}", "built in", "no", r"float32 (\texttt{qb=0})",
     "per-vector factors"),
    ("sq", "Scalar (min/max per dimension)", "--", "yes", "float32", "--"),
    ("klt", "KLT: PCA + bit allocation (MSE, doc, query)", "always", "yes", "float32", "--"),
    ("pq", "PQ~\\citep{jegou2011pq}", "--", "yes", "float32", "--"),
    ("opq", "OPQ~\\citep{ge2013opq}", "--", "yes", "float32", "--"),
]


def table_grid() -> str:
    _, specs = config.grid("methods")
    bits: dict[str, set] = {}
    for e in config.expand(specs):
        bits.setdefault(e["method"], set()).add(float(e["bits"]))
    rows = []
    for meth, label, cen, aware, q, side in GRID_ROWS:
        b = ", ".join(f"{x:g}" for x in sorted(bits[meth]))
        rows.append(f"{label} & {b} & {cen} & {aware} & {q} & {side} \\\\")
    return "\n".join([r"\begin{tabular}{p{0.33\textwidth}lp{0.13\textwidth}lll}", r"\toprule",
                      r"Method & Bits per dimension & Centering & Data-aware & Query & Side information \\",
                      r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"])


def table_verdicts(expl: dict, conf: dict | None) -> str:
    short = {"H1": r"Model share of the variance of nDCG@10 $\geq \ThrHOneShare$ in $\geq \ThrHOneCells$ of cells, "
                   r"median $\geq \ThrHOneMedian$",
             "H2": r"Spearman $\rho(\lVert\mu\rVert$, centering gain of TurboQuant at 2 bits$) \geq \ThrHTwoRho$, "
                   r"95\% interval excludes 0",
             "H3": r"Bits saved by KLT predicted by reverse water-filling: $r \geq \ThrHThreeR$, "
                   r"MAE $\leq \ThrHThreeMAE$ bit/dim",
             "H4": r"Noise/margin law: MAE $\leq \ThrHFourMAE$ and max error $\leq \ThrHFourMax$ of recall@10, "
                   r"every family"}
    rows = []
    for h in ("H1", "H2", "H3", "H4"):
        c = PENDING if conf is None else esc(str(conf.get(h, {}).get("verdict", "no data")))
        rows.append(f"{h} & {short[h]} & {expl[h]['verdict']} & {c} \\\\")
    return "\n".join([r"\begin{tabular}{lp{0.52\textwidth}ll}", r"\toprule",
                      r" & Supported if (abridged; full rules in Table~\ref{tab:rules}) & Exploratory & Confirmatory \\",
                      r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"])


def table_h4(d: dict, absent_label: str = "no prediction") -> str:
    fam = d.get("H4", {}).get("families") or {}
    order = [f for f in confirm.FLOAT_QUERY if f in fam]
    cap = lambda f: FAMILY_NAME[f][0].upper() + FAMILY_NAME[f][1:]  # noqa: E731
    rows = [f"{cap(f)} & {num(fam[f]['n'])} & {dec(fam[f]['bias'], 3)} & {dec(fam[f]['mae'], 3)} & "
            f"{dec(fam[f]['max_abs'], 3)} \\\\" for f in order]
    for f in d.get("H4", {}).get("absent_families", []):
        rows.append(f"{cap(f)} & 0 & \\multicolumn{{3}}{{c}}{{{absent_label}}} \\\\")
    for f, v in (d.get("H4", {}).get("symmetric_binary_descriptive") or {}).items():
        rows.append(f"\\textit{{{cap(f)}}}$^{{b}}$ & {num(v['n'])} & {dec(v['bias'], 3)} & {dec(v['mae'], 3)} "
                    f"& -- \\\\")
    return "\n".join([r"\begin{tabular}{lrrrr}", r"\toprule",
                      r"Family & Configurations & Bias & MAE & Max $|$error$|$ \\", r"\midrule", *rows,
                      r"\bottomrule", r"\end{tabular}"])


# ------------------------------------------------------------------ main
def write(name: str, body: str) -> None:
    (GEN / name).write_text(f"% Generated by scripts/paper_numbers.py. Do not edit.\n{body}\n", encoding="utf-8")
    print(f"  written: paper/generated/{name}")


def main() -> None:
    GEN.mkdir(parents=True, exist_ok=True)
    check_thresholds()
    expl = frozen_exploratory()
    conf = confirmatory()
    macros = {**design_macros(), **rule_macros("Expl", expl), **rule_macros("Conf", conf)}
    macros["ConfStatus"] = "pending" if conf is None else "done"
    # the decision file the paper reports, so that an archived copy can be checked against it
    macros["ConfJsonDigestShort"] = (hashlib.sha256(CONF_JSON.read_bytes()).hexdigest()[:12]
                                     if CONF_JSON.exists() else r"\pending{}")
    write("numbers.tex", "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(macros.items())))
    doi = (rf"DOI \href{{https://doi.org/{REPORT_DOI}}}{{{REPORT_DOI}}}." if REPORT_DOI
           else r"DOI to be assigned on deposit.")
    status = (r"Preprint, not peer reviewed. " + doi + (
        r" \textbf{Draft: the confirmatory analysis has not run yet; its numbers print as \pending{}.}"
        if conf is None else ""))
    meta = {
        "PaperAuthors": AUTHORS,
        "PaperVersionLine": f"Preprint, version {PAPER_VERSION}. Protocol v1 frozen on {macros['FreezeDate']} "
                            f"(commit \\texttt{{{macros['FreezeCommit']}}}, tag \\texttt{{{TAG}}})",
        "PaperStatus": status,
        "PaperVersionDate": VERSION_DATE,
        "SoftwareDOI": rf"\href{{https://doi.org/{SOFTWARE_DOI}}}{{{SOFTWARE_DOI}}}" if SOFTWARE_DOI
        else "to be assigned on deposit",
        "RepositoryURL": rf"\url{{{REPOSITORY}}}" if REPOSITORY else r"\decide{public repository}",
        "CodeLicence": CODE_LICENCE or r"\decide{licence}",
        "APIEmbeddingsRelease": API_EMBEDDINGS or r"\decide{whether the API models' embeddings are released}",
        # the paper says "released" only once the repository is public and the archive deposited
        "ReleaseVerb": "are released" if (RELEASED and REPOSITORY and CODE_LICENCE)
        else "will be released with the archived version",
    }
    write("meta.tex", "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in meta.items()))
    write("table_models.tex", table_models())
    write("table_collections.tex", table_collections())
    write("table_grid.tex", table_grid())
    write("table_verdicts.tex", table_verdicts(expl, conf))
    write("table_expl_h4.tex", table_h4(expl, "not in the quick grid"))
    if conf is not None:
        write("table_conf_h4.tex", table_h4(conf))
    print(f"confirmatory: {'present' if conf else 'pending (results/confirm/confirmatory.json not written yet)'}")


if __name__ == "__main__":
    main()
