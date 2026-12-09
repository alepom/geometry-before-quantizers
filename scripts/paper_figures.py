#!/usr/bin/env python3
"""The paper's data figures, as pgfplots code. Like paper_numbers.py, nothing is typed by hand.

  .venv/bin/python -I scripts/paper_figures.py                 # exploratory figures (frozen copy at the tag)
  .venv/bin/python -I scripts/paper_figures.py --confirmatory  # only after geoq.confirm has written its result

Exploratory figures read the results committed with the freeze (git tag `protocol-v1`), extracted to a temporary
folder, with the same pair selection as `geoq.confirm --exploratory`; a consistency check against the frozen
exploratory.json stops the script if the two disagree. Confirmatory figures read the preregistered pairs, and only
once results/confirm/confirmatory.json exists (protocol v1: no confirmatory result is read before the analysis).
"""
from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
GEN = ROOT / "paper" / "generated"
TAG = "protocol-v1"
CONF_JSON = ROOT / "results" / "confirm" / "confirmatory.json"
NAMES = {"scifact": "SciFact", "nfcorpus": "NFCorpus", "arguana": "ArguAna", "scidocs": "SciDocs", "fiqa": "FiQA",
         "trec-covid": "TREC-COVID", "quora": "Quora", "esci-us": "ESCI"}
SLOTS = ["A", "B", "C", "D", "E"]
FLOAT_QUERY_FAMILIES = ["tq", "tq-c", "klt-mse", "klt-doc", "klt-query", "rabitq", "pq", "opq", "sq", "bin-asym",
                        "bin-asym-c"]   # confirm.FLOAT_QUERY
FAMILY_TEXT = {"tq": "TurboQuant", "tq-c": "centered TurboQuant", "klt-mse": "KLT (MSE)", "klt-doc": "KLT (doc)",
               "klt-query": "KLT (query)", "rabitq": "RaBitQ", "pq": "PQ", "opq": "OPQ", "sq": "scalar",
               "bin-asym": "asymmetric binary", "bin-asym-c": "centered asymmetric binary"}   # categorical colours cA..cE of main.tex, in fixed order


def frame(confirmatory: bool):
    """Rows of the pairs a rule run would use, and the matching geoq modules."""
    if not confirmatory:
        tmp = tempfile.mkdtemp(prefix="geoq-protocol-v1-")
        tar = subprocess.run(["git", "archive", TAG, "results"], cwd=ROOT, check=True, capture_output=True).stdout
        with tarfile.open(fileobj=io.BytesIO(tar)) as t:
            t.extractall(tmp, filter="data")
        os.environ["GEOQ_RESULTS"] = str(Path(tmp) / "results")
    from geoq import analysis, confirm  # imported here: config reads GEOQ_RESULTS at import
    if confirmatory:
        if not CONF_JSON.exists():
            raise SystemExit("the confirmatory analysis has not run: no confirmatory figure before it (protocol v1)")
        res = json.loads(CONF_JSON.read_text())
        ok, *_ = confirm.completeness(confirm.preregistered_pairs(), confirm.PASSES, "methods")
        stale = set(res.get("stale_not_from_frozen_code", []))
        ok = [p for p in ok if f"{p[0]}/{p[1]}" not in stale]
    else:
        res = json.loads(subprocess.run(["git", "show", f"{TAG}:results/confirm/exploratory.json"], cwd=ROOT,
                                        check=True, capture_output=True, text=True).stdout)
        ok, *_ = confirm.completeness(confirm.exploratory_pairs(), ("quick",), "quick")
    df = analysis.load(pairs=ok)
    if len(ok) != res["pairs_used"]:
        raise SystemExit(f"{len(ok)} pairs here, {res['pairs_used']} in the rule run: the figures would not match")
    return df, analysis, confirm, res


def coords(xs, ys) -> str:
    return " ".join(f"({x:.4f},{y:.4f})" for x, y in zip(xs, ys))


def evidence_data(df, analysis, confirm, res, confirmatory: bool):
    """The rows behind panels (a)-(c), selected exactly as the rules select them, checked against the rule run."""
    from scipy import stats
    c = analysis.centering(df)
    c = c[c.bits == 2]
    if len(c) >= 5 and "rho" in res.get("H2", {}):
        rho = stats.spearmanr(c.norma_media_mu, c.guadagno_centratura)[0]
        if abs(rho - res["H2"]["rho"]) > 1e-9:
            raise SystemExit(f"H2: rho {rho} here, {res['H2']['rho']} in the rule run")
    t = analysis.tax(df)
    if len(t):
        t = t[(t.pesi == "query") & t.bits.isin([1, 2])]
        if confirmatory:                               # H3 counts only pairs with every TurboQuant width (strict)
            t = t[t.tq_bits_misurati >= confirm.TQ_WIDTHS]
        t = t.dropna(subset=["risparmio_osservato", "risparmio_previsto"])
        if "in_range" in res.get("H3", {}) and len(t) != res["H3"]["in_range"]:
            raise SystemExit(f"H3: {len(t)} cases in range here, {res['H3']['in_range']} in the rule run")
    p = df[df.family.isin(confirm.FLOAT_QUERY)].dropna(subset=["pred_recall@10_pred"])
    return c, t, p


def fig_evidence(df, analysis, confirm, res, confirmatory: bool = False) -> str:
    c, t, p = evidence_data(df, analysis, confirm, res, confirmatory)
    order = [d for d in NAMES if d in set(df.dataset)]
    slot = {d: SLOTS[i] for i, d in enumerate(order)}
    if len(t):
        lo3 = float(min(t.risparmio_previsto.min(), t.risparmio_osservato.min()))
        hi3 = float(max(t.risparmio_previsto.max(), t.risparmio_osservato.max()))
        lo3, hi3 = np.floor(lo3 * 2) / 2, np.ceil(hi3 * 2) / 2
    else:
        lo3, hi3 = 0.0, 3.0
    lo4 = float(np.floor(min(p["pred_recall@10_pred"].min(), p["recall@10"].min()) * 10) / 10) if len(p) else 0.0
    empty = r"\node[font=\scriptsize, text=ink2] at (rel axis cs:0.5,0.5) {no data};"
    L = [r"\begin{tikzpicture}",
         r"\begin{groupplot}[group style={group size=3 by 1, horizontal sep=1.25cm}, geoq,"
         r" width=0.355\textwidth, height=0.33\textwidth]"]
    # (a) H2
    L.append(r"\nextgroupplot[xlabel={$\lVert\mu\rVert$}, ylabel={Centering gain, recall@10},"
             r" title={\small (a) H2: common mode}, title style={text=ink},"
             r" legend style={at={(0.03,0.97)}, anchor=north west}]")
    for d in order:
        g = c[c.dataset == d]
        if len(g):
            L.append(f"\\addplot[dot{slot[d]}] coordinates {{{coords(g.norma_media_mu, g.guadagno_centratura)}}};")
            L.append(f"\\addlegendentry{{{NAMES[d]}}}")
    if "rho" in res.get("H2", {}):
        L.append(f"\\node[anchor=south east, font=\\scriptsize, text=ink2] at (rel axis cs:0.97,0.03)"
                 f" {{$\\rho = {res['H2']['rho']:.2f}$}};")
    elif not len(c):
        L.append(empty)
    # (b) H3
    L.append(f"\\nextgroupplot[xlabel={{Predicted saving (bit/dim)}}, ylabel={{Observed saving (bit/dim)}},"
             f" title={{\\small (b) H3: spectrum}}, title style={{text=ink}},"
             f" xmin={lo3}, xmax={hi3}, ymin={lo3}, ymax={hi3}]")
    L.append(f"\\addplot[diag] coordinates {{({lo3},{lo3}) ({hi3},{hi3})}};")
    for d in order:
        for b, mk in ((1, "*"), (2, "square*")):
            g = t[(t.dataset == d) & (t.bits == b)] if len(t) else t
            if len(g):
                L.append(f"\\addplot[dot{slot[d]}, mark={mk}] coordinates "
                         f"{{{coords(g.risparmio_previsto, g.risparmio_osservato)}}};")
    if res.get("H3", {}).get("pearson_r") is not None:
        L.append(f"\\node[anchor=south east, font=\\scriptsize, text=ink2] at (rel axis cs:0.97,0.03)"
                 f" {{$r = {res['H3']['pearson_r']:.2f}$}};")
    elif not len(t):
        L.append(empty)
    # (c) H4
    L.append(f"\\nextgroupplot[xlabel={{Predicted recall@10}}, ylabel={{Measured recall@10}},"
             f" title={{\\small (c) H4: noise/margin law}}, title style={{text=ink}},"
             f" xmin={lo4}, xmax=1, ymin={lo4}, ymax=1]")
    L.append(f"\\addplot[diag] coordinates {{({lo4},{lo4}) (1,1)}};")
    for d in order:
        g = p[p.dataset == d]
        if len(g):
            L.append(f"\\addplot[dot{slot[d]}, mark size=1.2pt] coordinates "
                     f"{{{coords(g['pred_recall@10_pred'], g['recall@10'])}}};")
    if not len(p):
        L.append(empty)
    L += [r"\end{groupplot}", r"\end{tikzpicture}"]
    return "\n".join(L)


def descriptive_macros(df, analysis, prefix: str) -> str:
    """Descriptive numbers outside the rules (protocol v1, 'Not confirmatory'), from the same rows as the figure:
    the model share at each width (H1 pools them), and how far the calibrated constant of centered TurboQuant is
    from the closed form kappa_b = D_b / (1 - D_b)."""
    m = {}
    v = analysis.variance(df)
    v = v[v.metodi == "tutti"] if len(v) else v
    for b, w in ((1, "One"), (2, "Two"), (4, "Four")):
        g = v[v.bits == b] if len(v) else v
        m[f"{prefix}ShareWidth{w}"] = f"{g.quota_modello.median():.2f}" if len(g) else "--"
    k = df[(df.family == "tq-c")].dropna(subset=["pred_kappa_top", "info.kappa_theory"]) \
        if "info.kappa_theory" in df else df.iloc[:0]
    for b, w in ((1, "One"), (2, "Two"), (4, "Four")):
        g = k[k.bits == b]
        r = (g["pred_kappa_top"] / g["info.kappa_theory"]) if len(g) else None
        m[f"{prefix}KappaRatio{w}"] = f"{r.median():.2f}" if r is not None else "--"
        m[f"{prefix}KappaRatioLow{w}"] = f"{r.quantile(0.1):.2f}" if r is not None else "--"
        m[f"{prefix}KappaRatioHigh{w}"] = f"{r.quantile(0.9):.2f}" if r is not None else "--"
    # H4 on the queries not used to calibrate kappa (same seed and draw as src/geoq/run.py)
    from geoq import config
    errs, pairs_err = {}, []
    for (ds, model), g in df[df.family.isin(FLOAT_QUERY_FAMILIES)].dropna(subset=["pred_recall@10_pred"]) \
            .groupby(["dataset", "model"]):
        nq = int(g.n_queries.iloc[0])
        st, _ = config.grid("methods")
        cal = np.random.default_rng(st.get("seed", 0)).choice(nq, min(nq, int(st["predict_queries"])), replace=False)
        keep = np.setdiff1d(np.arange(nq), cal)
        if len(keep) == 0:
            continue
        for _, r in g.iterrows():
            f = config.RESULTS / "runs" / ds / model / f"{r.run_id}.npz"
            if not f.exists():
                continue
            z = np.load(f)
            if "recall10_pred" not in z:
                continue
            e_out = float(z["recall10_pred"][keep].mean() - z["recall10"][keep].mean())
            e_in = float(z["recall10_pred"][cal].mean() - z["recall10"][cal].mean())
            errs.setdefault(r.family, []).append(e_out)
            pairs_err.append((e_in, e_out))
    if errs:
        mae = {f: float(np.mean(np.abs(v))) for f, v in errs.items()}
        worst = max(mae, key=mae.get)
        m[f"{prefix}HoldoutWorstMAE"] = f"{mae[worst]:.3f}"
        m[f"{prefix}HoldoutWorstFamily"] = FAMILY_TEXT.get(worst, worst)
        m[f"{prefix}HoldoutConfigs"] = f"{sum(len(v) for v in errs.values()):,}".replace(",", "{,}")
        # post hoc, added in version 2: configuration by configuration, calibration queries against the others
        e = np.array(pairs_err)
        diff = np.abs(e[:, 1] - e[:, 0])
        m[f"{prefix}HoldoutCorr"] = f"{np.corrcoef(e[:, 0], e[:, 1])[0, 1]:.2f}"
        m[f"{prefix}HoldoutDiffMedian"] = f"{np.median(diff):.3f}"
        m[f"{prefix}HoldoutDiffTwo"] = f"{100 * np.mean(diff > 0.02):.0f}\\%"
        m[f"{prefix}HoldoutDiffMax"] = f"{diff.max():.3f}"
        m[f"{prefix}HoldoutMaxIn"] = f"{np.abs(e[:, 0]).max():.3f}"
        m[f"{prefix}HoldoutMaxOut"] = f"{np.abs(e[:, 1]).max():.3f}"
        m[f"{prefix}HoldoutOverIn"] = str(int((np.abs(e[:, 0]) > 0.08).sum()))
        m[f"{prefix}HoldoutOverOut"] = str(int((np.abs(e[:, 1]) > 0.08).sum()))
    c = analysis.centering(df)
    c = c[c.bits == 2]
    if len(c):
        hi, lo = c.loc[c.guadagno_centratura.idxmax()], c.loc[c.guadagno_centratura.idxmin()]
        for tag, r in (("Max", hi), ("Min", lo)):
            m[f"{prefix}CenterGain{tag}"] = f"{round(r.guadagno_centratura, 2) + 0.0:.2f}".replace("-", "$-$")
            m[f"{prefix}CenterGain{tag}Model"] = f"{analysis.short(r.model)} on {NAMES[r.dataset]}"
            m[f"{prefix}CenterGain{tag}Mu"] = f"{r.norma_media_mu:.2f}"
    return "\n".join(f"\\newcommand{{\\{a}}}{{{b}}}" for a, b in sorted(m.items()))


# ------------------------------------------------------------------ after the confirmatory run: explanatory figures
# Everything below reads the confirmatory pairs (or, for the exploratory collections, the passes run after the
# freeze) and is descriptive or post hoc: the text labels it so. Colours follow the entity: a highlighted model keeps
# its colour in every figure.
HIGHLIGHT = [("gemini-embedding-001", "cA"), ("openai-3-large", "cB"), ("all-minilm-l6-v2", "cC")]
WIDTHS_H4 = [0.5, 1, 2, 3, 4, 5, 6, 8]
BYTE_TICKS = [(32, "32\\,B"), (128, "128\\,B"), (512, "512\\,B"), (2048, "2\\,KB"), (8192, "8\\,KB")]


def num(x: float, d: int = 2) -> str:
    return f"{x:.{d}f}".replace("-", "$-$")


def frontier(g) -> list[tuple[float, float]]:
    """A model's own memory/quality envelope: the best nDCG@10 it reaches at each size or less."""
    g = g.sort_values(["bytes_per_vec", "ndcg@10"], ascending=[True, False])
    pts, best = [], -1.0
    for b, v in zip(g.bytes_per_vec, g["ndcg@10"]):
        if v > best:
            best = v
            pts.append((float(b), float(v)))
    top = float(g.bytes_per_vec.max())
    if pts[-1][0] < top:                       # the line runs on to the largest code, at the best value so far
        pts.append((top, best))
    return pts


def memory_axis(df, d: str, analysis, opts: str, annotate: bool) -> list[str]:
    g = df[df.dataset == d]
    lo = float(np.floor(g["ndcg@10"].min() * 20) / 20)
    hi = float(np.ceil(g["ndcg@10"].max() * 20) / 20)
    ticks = ",".join(str(t) for t, _ in BYTE_TICKS)
    labels = ",".join(lab for _, lab in BYTE_TICKS)
    L = [f"\\nextgroupplot[xmode=log, log basis x=2, xmin=16, xmax=16384, ymin={lo}, ymax={hi},"
         f" xtick={{{ticks}}}, xticklabels={{{labels}}}, title={{\\small {NAMES[d]}}}, title style={{text=ink}}{opts}]"]
    hl = dict(HIGHLIGHT)
    for m, h in g.groupby("model"):
        if m in hl:
            continue
        L.append(f"\\addplot[dotc, line width=0.5pt, const plot, forget plot] coordinates {{{coords(*zip(*frontier(h)))}}};")
    for m, colour in HIGHLIGHT:
        h = g[g.model == m]
        if h.empty:
            continue
        L.append(f"\\addplot[{colour}, line width=1.2pt, const plot] coordinates {{{coords(*zip(*frontier(h)))}}};")
        f = h[h.method == "float32"]
        if len(f):
            L.append(f"\\addplot[only marks, mark=*, mark size=2.1pt, mark options={{fill=white, draw={colour},"
                     f" line width=0.9pt}}, forget plot] coordinates {{({float(f.bytes_per_vec.iloc[0])},"
                     f"{float(f['ndcg@10'].iloc[0])})}};")
    if annotate:
        dom = analysis.dominance(g)
        dom = dom[dom.modello_float32.isin(hl)]
        if len(dom):
            r = dom.sort_values(["memoria_in_meno", "byte_float32"], ascending=False).iloc[0]
            y = float(r.ndcg_float32)
            L.append(f"\\draw[ink, line width=0.6pt, dashed, {{Stealth[length=5pt]}}-] (axis cs:{r.byte},{y}) --"
                     f" (axis cs:{r.byte_float32},{y});")
            L.append(f"\\node[anchor=north, font=\\scriptsize, text=ink, align=center, fill=white, fill opacity=0.85,"
                     f" text opacity=1, inner sep=1.5pt] at (axis cs:{np.sqrt(r.byte * r.byte_float32)},{y - 0.006})"
                     f" {{at least as good,\\\\ \\textbf{{{r.memoria_in_meno:.0f}$\\times$ fewer bytes}}\\\\ per document vector}};")
    return L


def fig_teaser(df, analysis) -> str:
    """Figure 1: memory against quality on FiQA, every model's envelope, with one float32 model matched by another
    model's compressed code (the comparison of H1's descriptive count)."""
    L = [r"\begin{tikzpicture}",
         r"\begin{groupplot}[group style={group size=1 by 1}, geoq, width=0.62\textwidth, height=0.40\textwidth,"
         r" xlabel={Memory per vector (bytes, log scale)}, ylabel={nDCG@10}, legend pos=south east]"]
    L += memory_axis(df, "fiqa", analysis, "", annotate=True)
    for m, _ in HIGHLIGHT:
        L.append(f"\\addlegendentry{{{analysis.short(m)}}}")
    L.append(r"\addlegendimage{dotc, line width=0.5pt}\addlegendentry{other models}")
    L += [r"\end{groupplot}", r"\end{tikzpicture}"]
    return "\n".join(L)


def fig_memory(df, analysis) -> str:
    """Memory against quality on every confirmatory collection (descriptive analysis 1)."""
    order = [d for d in NAMES if d in set(df.dataset)]
    L = [r"\begin{tikzpicture}",
         r"\begin{groupplot}[group style={group size=3 by 2, horizontal sep=1.1cm, vertical sep=1.5cm}, geoq,"
         r" width=0.355\textwidth, height=0.30\textwidth, tick label style={font=\tiny, text=ink2}]"]
    for i, d in enumerate(order):
        opts = ", ylabel={nDCG@10}" if i % 3 == 0 else ""
        opts += ", xlabel={bytes per vector}" if i >= 2 else ""
        L += memory_axis(df, d, analysis, opts, annotate=False)
    L.append(r"\nextgroupplot[hide axis, xmin=0, xmax=1, ymin=0, ymax=1, legend style={at={(0.05,0.5)},"
             r" anchor=west, font=\small}]")
    L.append(r"\addplot[draw=none, forget plot] coordinates {(0,0)};")
    for m, colour in HIGHLIGHT:
        L.append(f"\\addlegendimage{{{colour}, line width=1.2pt}}\\addlegendentry{{{analysis.short(m)}}}")
    L.append(r"\addlegendimage{dotc, line width=0.5pt}\addlegendentry{other models}")
    L.append(r"\addlegendimage{only marks, mark=*, mark size=2.1pt, mark options={fill=white, draw=ink3,"
             r" line width=0.9pt}}\addlegendentry{float32}")
    L += [r"\end{groupplot}", r"\end{tikzpicture}"]
    return "\n".join(L)


def fig_h1(df, analysis, res) -> str:
    """H1 as a picture: for each collection and width, how the variance of nDCG@10 splits into model, method and
    interaction (the rule's own decomposition)."""
    v = analysis.variance(df)
    v = v[v.metodi == "tutti"]
    if abs(float(v.quota_modello.median()) - res["H1"]["median_model_share"]) > 1e-9:
        raise SystemExit("H1: the decomposition here does not match the rule run")
    order = [d for d in NAMES if d in set(v.dataset)]
    ylabels = ",".join(NAMES[d] for d in order)
    L = [r"\begin{tikzpicture}",
         r"\begin{groupplot}[group style={group size=3 by 1, horizontal sep=0.3cm, yticklabels at=edge left}, geoq,"
         r" width=0.37\textwidth, height=0.30\textwidth, xbar stacked, /pgf/bar width=8pt, xmin=0, xmax=1,"
         r" xtick={0,0.5,1}, xticklabels={0,0.5,1}, y dir=reverse, ytick={0,...," + str(len(order) - 1) + "},"
         r" yticklabels={" + ylabels + r"}, enlarge y limits=0.14, ymajorgrids=false,"
         r" every axis plot/.append style={draw=white, line width=0.5pt}]"]
    for b in (1, 2, 4):
        g = v[v.bits == b].set_index("dataset")
        L.append(f"\\nextgroupplot[title={{\\small {b} bit{'s' if b > 1 else ''} per dimension}},"
                 f" title style={{text=ink}}, xlabel={{share of variance}}]")
        for col, colour in (("quota_modello", "cA"), ("quota_metodo", "cB"), ("quota_interazione", "dotc")):
            pts = " ".join(f"({float(g.loc[d, col]) if d in g.index else 0:.4f},{i})" for i, d in enumerate(order))
            label = (", nodes near coords, point meta=x, nodes near coords align={anchor=east},"
                     " every node near coord/.append style={text=white, font=\\tiny\\bfseries,"
                     " /pgf/number format/fixed, /pgf/number format/precision=2, /pgf/number format/fixed zerofill}"
                     if col == "quota_modello" else "")
            L.append(f"\\addplot[fill={colour}{label}] coordinates {{{pts}}};")
    L.append(r"\end{groupplot}")
    L.append(r"\node[anchor=north, font=\scriptsize, text=ink2] at ($(group c2r1.south)+(0,-0.95cm)$)"
             r" {\textcolor{cA}{\rule{7pt}{7pt}}\ which model \qquad \textcolor{cB}{\rule{7pt}{7pt}}\ which method"
             r" \qquad \textcolor{dotc}{\rule{7pt}{7pt}}\ interaction};")
    L.append(r"\end{tikzpicture}")
    return "\n".join(L)


def h1_loss_table(df, analysis) -> pd.DataFrame:
    """Post hoc, added in version 2: the same cells and families as H1, with each model's nDCG@10
    replaced by its loss against the model's own float32. Subtracting a constant per row changes only the row term
    of the decomposition, so the method and interaction sums of squares are those of H1; the shares change because
    the differences in float32 quality between models leave the total."""
    rows = []
    for (ds, b), g in df[df.bits.isin([1, 2, 4])].groupby(["dataset", "bits"]):
        tab = analysis._balanced(g, analysis.FAMILIES[int(b)], "ndcg@10")
        if tab.shape[0] < 3 or tab.shape[1] < 2:
            continue
        f32 = df[(df.dataset == ds) & (df.method == "float32")].set_index("model")["ndcg@10"]
        loss = tab.rsub(f32.reindex(tab.index), axis=0)
        if loss.isna().any().any():
            raise SystemExit(f"H1 loss: a model of {ds} has no float32 row")
        m, k, i = analysis._anova2(loss)
        rows.append({"dataset": ds, "bits": int(b), "quota_modello": m, "quota_metodo": k, "quota_interazione": i,
                     "perdita_media": float(loss.values.mean())})
    return pd.DataFrame(rows)


def fig_h1_loss(lt: pd.DataFrame) -> str:
    """The twin of fig_h1: the same cells, the loss against each model's float32 instead of nDCG@10."""
    order = [d for d in NAMES if d in set(lt.dataset)]
    ylabels = ",".join(NAMES[d] for d in order)
    L = [r"\begin{tikzpicture}",
         r"\begin{groupplot}[group style={group size=3 by 1, horizontal sep=1.35cm, yticklabels at=edge left}, geoq,"
         r" width=0.33\textwidth, height=0.30\textwidth, xbar stacked, /pgf/bar width=8pt, xmin=0, xmax=1,"
         r" xtick={0,0.5,1}, xticklabels={0,0.5,1}, y dir=reverse, ytick={0,...," + str(len(order) - 1) + "},"
         r" yticklabels={" + ylabels + r"}, enlarge y limits=0.14, ymajorgrids=false, clip=false,"
         r" every axis plot/.append style={draw=white, line width=0.5pt}]"]
    for b in (1, 2, 4):
        g = lt[lt.bits == b].set_index("dataset")
        L.append(f"\\nextgroupplot[title={{\\small {b} bit{'s' if b > 1 else ''} per dimension}},"
                 f" title style={{text=ink}}, xlabel={{share of variance of the loss}}]")
        for col, colour in (("quota_modello", "cA"), ("quota_metodo", "cB"), ("quota_interazione", "dotc")):
            pts = " ".join(f"({float(g.loc[d, col]) if d in g.index else 0:.4f},{i})" for i, d in enumerate(order))
            L.append(f"\\addplot[fill={colour}] coordinates {{{pts}}};")
        for i, d in enumerate(order):
            if d in g.index:
                L.append(f"\\node[anchor=west, font=\\tiny, text=ink2] at (axis cs:1.02,{i})"
                         f" {{{float(g.loc[d, 'perdita_media']):.3f}}};")
        L.append(r"\node[anchor=south west, font=\tiny, text=ink3] at (axis cs:1.0,-0.75) {loss};")
    L.append(r"\end{groupplot}")
    L.append(r"\node[anchor=north, font=\scriptsize, text=ink2] at ($(group c2r1.south)+(0,-0.95cm)$)"
             r" {\textcolor{cA}{\rule{7pt}{7pt}}\ which model \qquad \textcolor{cB}{\rule{7pt}{7pt}}\ which method"
             r" \qquad \textcolor{dotc}{\rule{7pt}{7pt}}\ interaction};")
    L.append(r"\end{tikzpicture}")
    return "\n".join(L)


def h1_loss_macros(lt: pd.DataFrame) -> dict:
    # the text says that method and interaction together explain most of the loss, at the median and at 1 bit
    for g in (lt, lt[lt.bits == 1]):
        if not ((g.quota_metodo + g.quota_interazione).median() > 0.5):
            raise SystemExit("H1 loss: method and interaction no longer explain most of the loss; revise the text")
    m = {"ConfPHLossModel": num(float(lt.quota_modello.median()), 2),
         "ConfPHLossMethod": num(float(lt.quota_metodo.median()), 2),
         "ConfPHLossInter": num(float(lt.quota_interazione.median()), 2),
         "ConfPHLossMean": num(float(lt.perdita_media.median()), 3)}
    for b, w in ((1, "One"), (2, "Two"), (4, "Four")):
        g = lt[lt.bits == b]
        m[f"ConfPHLossMean{w}"] = num(float(g.perdita_media.median()), 3)
        m[f"ConfPHLossModel{w}"] = num(float(g.quota_modello.median()), 2)
        m[f"ConfPHLossMethod{w}"] = num(float(g.quota_metodo.median()), 2)
        m[f"ConfPHLossInter{w}"] = num(float(g.quota_interazione.median()), 2)
    return m


def h4_rows(df, confirm):
    p = df[df.family.isin(confirm.FLOAT_QUERY)].dropna(subset=["pred_recall@10_pred"]).copy()
    p["err"] = p["pred_recall@10_pred"] - p["recall@10"]
    p["ae"] = p.err.abs()
    return p


def fig_h4_bits(df, confirm) -> str:
    """Post hoc: where the law missed. (a) |error| by width, with the two thresholds of H4; (b) the largest error of
    each family at 1 bit or less and at 2 bits or more."""
    p = h4_rows(df, confirm)
    rng = np.random.default_rng(0)
    pos = {w: i for i, w in enumerate(WIDTHS_H4)}
    p = p[p.bits.isin(WIDTHS_H4)]
    x = p.bits.map(pos).to_numpy() + rng.uniform(-0.3, 0.3, len(p))
    inside = p.ae.to_numpy() <= 0.08
    labels = ",".join(f"{w:g}" for w in WIDTHS_H4)
    ymax = float(np.ceil(p.ae.max() * 20) / 20)
    L = [r"\begin{tikzpicture}",
         r"\begin{groupplot}[group style={group size=2 by 1, horizontal sep=3.3cm}, geoq, height=0.36\textwidth,"
         r" scaled ticks=false, tick label style={/pgf/number format/fixed}]",
         f"\\nextgroupplot[width=0.50\\textwidth, xmin=-0.6, xmax={len(WIDTHS_H4) - 0.4}, ymin=0, ymax={ymax},"
         f" xtick={{0,...,{len(WIDTHS_H4) - 1}}}, xticklabels={{{labels}}}, xmajorgrids=false,"
         r" xlabel={bits per dimension}, ylabel={$|$predicted $-$ measured recall@10$|$},"
         r" title={\small (a) every prediction, by width}, title style={text=ink}]",
         f"\\addplot[only marks, mark=*, mark size=0.7pt, ink3, opacity=0.3]"
         f" coordinates {{{coords(x[inside], p.ae.to_numpy()[inside])}}};",
         f"\\addplot[only marks, mark=*, mark size=1.5pt, mark options={{fill=warm, draw=white, line width=0.3pt}}]"
         f" coordinates {{{coords(x[~inside], p.ae.to_numpy()[~inside])}}};"]
    m = p.groupby("bits").ae.mean()
    L.append(f"\\addplot[only marks, mark=-, mark size=7pt, mark options={{draw=ink, line width=1.4pt}}]"
             f" coordinates {{{coords([pos[w] for w in m.index], m.values)}}};")
    L.append(f"\\draw[cA, dashed, line width=0.7pt] (axis cs:-0.6,0.02) -- (axis cs:{len(WIDTHS_H4) - 0.4},0.02)"
             r" node[pos=1, anchor=south east, font=\scriptsize, text=cA] {MAE threshold};")
    L.append(f"\\draw[warm, dashed, line width=0.7pt] (axis cs:-0.6,0.08) -- (axis cs:{len(WIDTHS_H4) - 0.4},0.08)"
             r" node[pos=1, anchor=south east, font=\scriptsize, text=warm] {largest-error threshold};")
    # (b) per family: worst error at <= 1 bit and at >= 2 bits
    fams = [f for f in confirm.FLOAT_QUERY if f in set(p.family)]
    lo = p[p.bits <= 1].groupby("family").ae.max()
    hi = p[p.bits >= 2].groupby("family").ae.max()
    ylab = ",".join(FAMILY_TEXT[f].replace("centered ", "c.\\ ") for f in fams)
    L.append(f"\\nextgroupplot[width=0.34\\textwidth, xmin=0, xmax={ymax}, ymin=-0.6, ymax={len(fams) - 0.4},"
             f" y dir=reverse, ytick={{0,...,{len(fams) - 1}}}, yticklabels={{{ylab}}}, ymajorgrids=false,"
             r" xlabel={largest $|$error$|$}, title={\small (b) worst case per family}, title style={text=ink},"
             r" legend style={at={(0.5,-0.30)}, anchor=north, legend columns=2}]")
    for i, f in enumerate(fams):
        a, b = lo.get(f, np.nan), hi.get(f, np.nan)
        if np.isfinite(a) and np.isfinite(b):
            L.append(f"\\draw[rule, line width=1.6pt] (axis cs:{min(a, b):.4f},{i}) -- (axis cs:{max(a, b):.4f},{i});")
    ib = [(hi[f], i) for i, f in enumerate(fams) if f in hi.index]
    ia = [(lo[f], i) for i, f in enumerate(fams) if f in lo.index]
    L.append(f"\\addplot[only marks, mark=*, mark size=2pt, mark options={{fill=cA, draw=white}}] coordinates"
             f" {{{coords(*zip(*ib))}}};\\addlegendentry{{$\\geq 2$ bits}}")
    L.append(f"\\addplot[only marks, mark=*, mark size=2pt, mark options={{fill=warm, draw=white}}] coordinates"
             f" {{{coords(*zip(*ia))}}};\\addlegendentry{{$\\leq 1$ bit}}")
    L.append(f"\\draw[warm, dashed, line width=0.7pt] (axis cs:0.08,-0.6) -- (axis cs:0.08,{len(fams) - 0.4});")
    L += [r"\end{groupplot}", r"\end{tikzpicture}"]
    return "\n".join(L)


def table_kstar(df, analysis, confirm) -> tuple[str, dict]:
    """Two-stage retrieval: candidates to rescore for recall@10 >= 0.99, measured and predicted by the law."""
    ks = analysis.k_star(df)
    kmax = max(int(c.rsplit("k", 1)[1]) for c in df.columns if c.startswith("ts_recall@10_k"))
    fams = [f for f in confirm.FLOAT_QUERY + ["bin-sym", "bin-sym-c"] if f in set(ks.family)]
    text = dict(FAMILY_TEXT, **{"bin-sym": "symmetric binary$^{b}$", "bin-sym-c": "centered symmetric binary$^{b}$"})
    L = [r"\begin{tabular}{lccc}", r"\toprule", r"Family & 1 bit & 2 bits & 4 bits \\", r"\midrule"]
    for f in fams:
        cells = []
        for b in (1, 2, 4):
            g = ks[(ks.family == f) & (ks.bits == b)]
            if g.empty:
                cells.append("--")
                continue
            # a configuration that never reaches the target counts as above the largest k, not as missing
            # the upper median keeps the value on the grid of k (an even count would average two steps)
            meas = g.k_star.fillna(np.inf).quantile(0.5, interpolation="higher")
            pred = g.k_star_previsto.fillna(np.inf).quantile(0.5, interpolation="higher")
            show = lambda v: f"{v:.0f}" if np.isfinite(v) else f"$>${kmax}"  # noqa: E731
            cells.append(show(meas) + (f" ({show(pred)})" if f in confirm.FLOAT_QUERY else ""))
        L.append(f"{text[f][0].upper() + text[f][1:]} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    fq = ks[ks.family.isin(confirm.FLOAT_QUERY)]
    both = fq.dropna(subset=["k_star", "k_star_previsto"])
    m = {"ConfDKstarAgree": f"{(both.k_star == both.k_star_previsto).mean() * 100:.0f}\\%",
         "ConfDKstarConfigs": f"{len(both):,}".replace(",", "{,}"),
         "ConfDKstarNever": str(int(ks.k_star.isna().sum())),
         "ConfDKstarMax": f"{kmax:,}".replace(",", "{,}"),
         "ConfDKstarOneBit": f"{fq[fq.bits == 1].k_star.fillna(np.inf).quantile(0.5, interpolation="higher"):.0f}",
         "ConfDKstarTwoBits": f"{fq[fq.bits == 2].k_star.fillna(np.inf).quantile(0.5, interpolation="higher"):.0f}",
         "ConfDKstarFourBits": f"{fq[fq.bits == 4].k_star.fillna(np.inf).quantile(0.5, interpolation="higher"):.0f}"}
    return "\n".join(L), m


def post_hoc_macros(df, analysis, confirm, res) -> dict:
    """Numbers of the post hoc reading of H4 and of the descriptive analyses (1) and (3)."""
    m = {}
    p = h4_rows(df, confirm)
    m["ConfPHRows"] = f"{len(p):,}".replace(",", "{,}")
    m["ConfPHOver"] = str(int((p.ae > 0.08).sum()))
    m["ConfPHOverShare"] = f"{(p.ae > 0.08).mean() * 100:.1f}\\%"
    m["ConfPHOverLowBits"] = str(int(((p.ae > 0.08) & (p.bits <= 1)).sum()))
    low = p[p.bits <= 1]                       # compared with the exploratory full grid in descriptive analysis (5)
    m["ConfPHLowRows"] = f"{len(low):,}".replace(",", "{,}")
    m["ConfPHLowMAE"] = num(float(low.ae.mean()), 3)
    nc, nall = int(low[low.ae > 0.08].dataset.nunique()), int(p.dataset.nunique())
    m["ConfPHLowOverColls"] = f"all {nall}" if nc == nall else f"{nc} of the {nall}"
    m["ConfPHWithinTwo"] = f"{(p.ae <= 0.02).mean() * 100:.0f}\\%"
    m["ConfPHWithinFive"] = f"{(p.ae <= 0.05).mean() * 100:.0f}\\%"
    for b, w in ((0.5, "Half"), (1, "One"), (2, "Two"), (4, "Four")):
        m[f"ConfPHMAE{w}"] = num(float(p[p.bits == b].ae.mean()), 3)
    hi = p[p.bits >= 2].groupby("family").ae.agg(["mean", "max"])
    ok = hi[(hi["mean"] <= 0.02) & (hi["max"] <= 0.08)]
    m["ConfPHFamHigh"] = str(len(hi))
    m["ConfPHFamHighPass"] = str(len(ok))
    bad = [f for f in hi.index if f not in ok.index]
    m["ConfPHFamHighFail"] = ", ".join(FAMILY_TEXT[f] for f in bad) if bad else "none"
    m["ConfPHFamHighFailMax"] = num(float(hi.loc[bad, "max"].max()), 3) if bad else "--"
    fam = p.groupby("family").ae.mean()
    m["ConfPHFamMAEPass"] = str(int((fam <= 0.02).sum()))
    m["ConfPHFamAll"] = str(len(fam))
    over = p[p.ae > 0.08]
    quick = confirm.expected_run_ids("quick")
    m["ConfPHOverNew"] = str(int((~over.run_id.isin(quick)).sum()))
    m["ConfPHOverPos"] = str(int((over.err > 0).sum()))
    m["ConfPHOverNeg"] = str(int((over.err < 0).sum()))
    m["ConfPHOverPosTrec"] = str(int(((over.err > 0) & (over.dataset == "trec-covid")).sum()))
    m["ConfPHOverModels"] = str(int(over.model.nunique()))
    # spread of nDCG@10 between models (same method) and between methods (same model), from H1's own tables
    v = analysis.variance(df)
    v = v[v.metodi == "tutti"]
    for b, w in ((1, "One"), (2, "Two")):
        g = v[v.bits == b]
        m[f"ConfDSpreadModels{w}"] = num(float(g.escursione_tra_modelli.median()), 3)
        m[f"ConfDSpreadMethods{w}"] = num(float(g.escursione_tra_metodi.median()), 3)
    # the same spans in recall@10, to compare with the recall@10 differences between quantizers in the discussion
    vr = analysis.variance(df, "recall@10")
    vr = vr[vr.metodi == "tutti"]
    for b, w in ((1, "One"), (2, "Two")):
        g = vr[vr.bits == b]
        m[f"ConfDSpreadModelsRecall{w}"] = num(float(g.escursione_tra_modelli.median()), 3)
        m[f"ConfDSpreadMethodsRecall{w}"] = num(float(g.escursione_tra_metodi.median()), 3)
    # rotation-based quantizers against each other and against the transform coder: median difference of recall@10
    pv = df[df.family.isin(["tq", "tq-c", "rabitq", "klt-doc"]) & df.bits.isin([1, 2, 4])] \
        .pivot_table(index=["dataset", "model", "bits"], columns="family", values="recall@10")
    for b, w in ((1, "One"), (2, "Two"), (4, "Four")):
        g = pv.xs(b, level="bits")
        m[f"ConfDRabitqOverTqc{w}"] = num(float((g["rabitq"] - g["tq-c"]).median()), 3)
        m[f"ConfDKltdOverRabitq{w}"] = num(float((g["klt-doc"] - g["rabitq"]).median()), 3)
        m[f"ConfDTqcOverTq{w}"] = num(float((g["tq-c"] - g["tq"]).median()), 3)
    # H3: how far reverse water-filling overstated the saving, case by case (the rule's own cases)
    _, t3, _ = evidence_data(df, analysis, confirm, res, True)
    gap = t3.risparmio_previsto - t3.risparmio_osservato
    m["ConfPHThreeGap"] = num(float(gap.median()), 2)
    m["ConfPHThreeOverShare"] = f"{(gap > 0).mean() * 100:.0f}\\%"
    # (1) memory: how much less memory the matching configuration used, over the matched float32 models
    dom = analysis.dominance(df)
    m["ConfDMatchedMedianFactor"] = f"{dom.memoria_in_meno.median():.0f}"
    m["ConfDMatchedMinFactor"] = f"{dom.memoria_in_meno.min():.0f}"
    m["ConfDMatchedMaxFactor"] = f"{dom.memoria_in_meno.max():.0f}"
    f = analysis.dominance(df[df.dataset == "fiqa"])
    f = f[f.modello_float32.isin(dict(HIGHLIGHT))].sort_values(["memoria_in_meno", "byte_float32"], ascending=False)
    if len(f):
        r = f.iloc[0]
        cfg = df[(df.dataset == "fiqa") & (df.model == r.battuto_da) & (df.run_id == r.configurazione)].iloc[0]
        m["TeaserFloatModel"] = analysis.short(r.modello_float32)
        m["TeaserFloatBytes"] = f"{r.byte_float32:,.0f}".replace(",", "{,}")
        m["TeaserFloatNDCG"] = f"{r.ndcg_float32:.3f}"
        m["TeaserMatchModel"] = analysis.short(r.battuto_da)
        m["TeaserMatchBits"] = f"{cfg.bits:g}"
        m["TeaserMatchFamily"] = FAMILY_TEXT.get(cfg.family, cfg.family)
        m["TeaserMatchBytes"] = f"{r.byte:.0f}"
        m["TeaserMatchNDCG"] = f"{r.ndcg:.3f}"
        m["TeaserFactor"] = f"{r.memoria_in_meno:.0f}"
    # (3) open against API models, and training for compression: share of float32 nDCG@10 kept by the best
    # configuration of the model at 1 and at 2 bits per dimension
    from geoq import config
    reg = config.models()
    fl = df[df.method == "float32"].set_index(["dataset", "model"])["ndcg@10"]
    rows = []
    for b in (1, 2):
        g = df[(df.bits == b) & df.family.isin(confirm.FLOAT_QUERY)].groupby(["dataset", "model"])["ndcg@10"].max()
        for (d, mo), v in g.items():
            rows.append({"bits": b, "model": mo, "keep": v / fl[(d, mo)],
                         "api": reg[mo]["provider"] != "st",
                         "trained": reg[mo].get("compression_training", "none") != "none"})
    import pandas as pd
    k = pd.DataFrame(rows)
    for b, w in ((1, "One"), (2, "Two")):
        g = k[k.bits == b]
        for tag, sel in (("Api", g.api), ("Open", ~g.api), ("Trained", g.trained), ("Untrained", ~g.trained)):
            m[f"ConfDKeep{w}{tag}"] = f"{g[sel].keep.median() * 100:.0f}\\%"
    m["ConfDTrainedModels"] = str(int(k[k.trained].model.nunique()))
    m["ConfDUntrainedModels"] = str(int(k[~k.trained].model.nunique()))
    best = df[df.method == "float32"].sort_values("ndcg@10").groupby("dataset").tail(1)
    m["ConfDBestFloatApi"] = ["none", "one", "two", "three", "four", "five"][int(sum(reg[mo]["provider"] != "st" for mo in best.model))]
    m["ConfDBestFloatList"] = "; ".join(f"{NAMES[d]}: {analysis.short(mo)}"
                                        for d, mo in sorted(zip(best.dataset, best.model),
                                                            key=lambda t: list(NAMES).index(t[0])))
    # does compression change the ranking of the models? Spearman, per collection, between each model's float32
    # nDCG@10 and its best nDCG@10 at 1 bit per dimension (descriptive, added in version 2)
    from scipy import stats
    fl = df[df.method == "float32"].set_index(["dataset", "model"])["ndcg@10"]
    one = df[df.bits == 1].groupby(["dataset", "model"])["ndcg@10"].max()
    rhos = []
    for ds in sorted(set(fl.index.get_level_values(0))):
        both = pd.concat([fl.xs(ds), one.xs(ds)], axis=1, join="inner").dropna()
        if len(both) >= 3:
            rhos.append(stats.spearmanr(both.iloc[:, 0], both.iloc[:, 1])[0])
    m["ConfDRankRhoOne"] = num(float(np.median(rhos)))
    m["ConfDRankRhoOneMin"] = num(float(np.min(rhos)))
    return m


def exploratory_full_macros(confirm) -> dict:
    """Descriptive analysis (4): the law on the exploratory collections with the full grid run after the freeze
    (current results, not the frozen copy), split at 2 bits as in the post hoc reading of H4."""
    from geoq import analysis
    ok, *_ = confirm.completeness(confirm.exploratory_pairs(), confirm.PASSES, "methods")
    m = {"ExplFullPairs": str(len(ok))}
    if not ok:
        return m
    p = h4_rows(analysis.load(pairs=ok), confirm)
    fails = {}
    for tag, sel in (("Low", p.bits <= 1), ("High", p.bits >= 2)):
        g = p[sel].groupby("family").ae.agg(["mean", "max"])
        bad = g[(g["mean"] > 0.02) | (g["max"] > 0.08)]
        fails[tag] = bad
        m[f"ExplFull{tag}Fams"] = str(len(g))
        m[f"ExplFull{tag}Pass"] = str(len(g) - len(bad))
        m[f"ExplFull{tag}Over"] = str(int((p[sel].ae > 0.08).sum()))
        m[f"ExplFull{tag}Rows"] = f"{int(sel.sum()):,}".replace(",", "{,}")
        m[f"ExplFull{tag}Max"] = num(float(p[sel].ae.max()), 3)
        m[f"ExplFull{tag}MAE"] = num(float(p[sel].ae.mean()), 3)
    # The text of analysis (5) reads: nothing missed by more than 8 points at any width, every family passed at
    # 2 bits or more, and below 2 bits the only failures were on the mean error. Stop if the data say otherwise.
    lo, hi = fails["Low"], fails["High"]
    if (m["ExplFullLowOver"], m["ExplFullHighOver"]) != ("0", "0") or len(hi) or len(lo) != 1 \
            or (lo["max"] > 0.08).any():
        raise SystemExit("exploratory full grid: the data no longer match descriptive analysis (5); rewrite it")
    m["ExplFullLowFail"] = FAMILY_TEXT[lo.index[0]]
    m["ExplFullLowFailMAE"] = num(float(lo["mean"].iloc[0]), 3)
    docs = {d: json.loads((ROOT / "data" / d / "meta.json").read_text())["n_docs"] for d in
            {d for d, _ in ok} | set(confirm.CONFIRMATORY)}
    for tag, ds in (("Expl", {d for d, _ in ok}), ("Conf", set(confirm.CONFIRMATORY))):
        m[f"ExplFull{tag}DocsMin"] = f"{min(docs[d] for d in ds):,}".replace(",", "{,}")
        m[f"ExplFull{tag}DocsMax"] = f"{max(docs[d] for d in ds):,}".replace(",", "{,}")
    return m


def kappa_cosine_macros(df, confirm) -> dict:
    """Post hoc, added in version 2: for centered TurboQuant, Equation noisevar predicts kappa_top / kappa_b =
    1 + (rho_b - 1) * mean cos^2(q, x - mu) over the calibration sample (cosines from scripts/kappa_cosine.py, rho_b
    simulated as in paper_numbers.py). Also: how far the documents around the tenth rank depart from that average."""
    from geoq import analysis
    path = ROOT / "results" / "posthoc" / "kappa_cosine.json"
    cs = json.loads(path.read_text()) if path.exists() else {}
    sys.path.insert(0, str(ROOT / "scripts"))
    from paper_numbers import noise_along_document
    rho = {}

    def rows(frame):
        k = frame[frame.family == "tq-c"].dropna(subset=["pred_kappa_top", "info.kappa_theory"]).copy()
        k["key"] = k.dataset + "/" + k.model
        if not k.key.isin(cs).all():
            return None
        for b in k.bits.unique():
            rho.setdefault(b, noise_along_document(int(b)))
        band = lambda s: float(np.mean(cs[s]["cos2_by_rank"][5:15]))  # noqa: E731  ranks 6 to 15
        k["m_top"], k["m_band"] = k.key.map(lambda s: cs[s]["cos2_mean_top"]), k.key.map(band)
        r1 = k.bits.map(rho) - 1
        k["obs"] = k.pred_kappa_top / k["info.kappa_theory"]
        k["pred"] = 1 + r1 * k.m_top
        k["f_band"] = (1 + r1 * k.m_band) / k.pred      # noise near the tenth rank relative to the calibrated constant
        k["err"] = k["pred_recall@10_pred"] - k["recall@10"]
        return k

    k = rows(df)
    keys = ["Rows", "Pairs", "R", "Slope", "Diff", "DiffClosed", "PredOne", "PredTwo", "PredFour", "Band",
            "OverOne", "UnderFour", "ErrOne", "ErrCorrOne", "ExplR", "ExplSlope"]
    if k is None:
        return {f"ConfK{s}": r"\pending{}" for s in keys}
    ok, *_ = confirm.completeness(confirm.exploratory_pairs(), confirm.PASSES, "methods")
    e = rows(analysis.load(pairs=ok)) if ok else None
    slope = lambda g: float(((g.obs - 1) * (g.pred - 1)).sum() / ((g.pred - 1) ** 2).sum())  # noqa: E731
    one, four = k[k.bits == 1], k[k.bits == 4]
    m = {"ConfKRows": str(len(k)), "ConfKPairs": str(k.key.nunique()),
         "ConfKR": num(float(np.corrcoef(k.obs, k.pred)[0, 1])), "ConfKSlope": num(slope(k)),
         "ConfKDiff": num(float((k.obs - k.pred).abs().median()), 3),
         "ConfKDiffClosed": num(float((k.obs - 1).abs().median()), 3),
         "ConfKBand": f"{float((k.m_band / k.m_top).median()):.1f}",
         "ConfKOverOne": f"{(1 - one.f_band.median()) * 100:.0f}\\%",
         "ConfKUnderFour": f"{(four.f_band.median() - 1) * 100:.0f}\\%",
         "ConfKErrOne": num(float(one.err.median()), 3),
         "ConfKErrCorrOne": num(float(np.corrcoef(one.f_band, one.err)[0, 1]))}
    for b, w in ((1, "One"), (2, "Two"), (4, "Four")):
        m[f"ConfKPred{w}"] = num(float(k[k.bits == b].pred.median()))
    m["ConfKExplR"] = num(float(np.corrcoef(e.obs, e.pred)[0, 1])) if e is not None else r"\pending{}"
    m["ConfKExplSlope"] = num(slope(e)) if e is not None else r"\pending{}"
    # the text of analysis (7) reads: the factor accounts for the ratios, documents near rank 10 sit closer to the
    # query than the top-200 average, so one constant overstates their noise at 1 bit (and the law underestimates
    # recall there) and understates it at 4 bits. Stop if the data say otherwise.
    if not (np.corrcoef(k.obs, k.pred)[0, 1] > 0.8 and (k.m_band / k.m_top).median() > 1
            and one.f_band.median() < 1 < four.f_band.median() and one.err.median() < 0):
        raise SystemExit("kappa cosine check: the data no longer match descriptive analysis (7); rewrite it")
    return m


def write_confirmatory_extras(df, analysis, confirm, res, head: str) -> None:
    out = {"fig_teaser.tex": fig_teaser(df, analysis), "fig_memory.tex": fig_memory(df, analysis),
           "fig_h1.tex": fig_h1(df, analysis, res), "fig_h4_bits.tex": fig_h4_bits(df, confirm)}
    tab, km = table_kstar(df, analysis, confirm)
    out["table_kstar.tex"] = tab
    lt = h1_loss_table(df, analysis)
    out["fig_h1_loss.tex"] = fig_h1_loss(lt)
    for name, text in out.items():
        (GEN / name).write_text(head + text + "\n", encoding="utf-8")
        print(f"  written: paper/generated/{name}")
    m = dict(km, **post_hoc_macros(df, analysis, confirm, res), **exploratory_full_macros(confirm),
             **h1_loss_macros(lt), **kappa_cosine_macros(df, confirm))
    (GEN / "posthoc_confirmatory.tex").write_text(
        head + "\n".join(f"\\newcommand{{\\{a}}}{{{b}}}" for a, b in sorted(m.items())) + "\n", encoding="utf-8")
    print("  written: paper/generated/posthoc_confirmatory.tex")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirmatory", action="store_true")
    a = ap.parse_args()
    df, analysis, confirm, res = frame(a.confirmatory)
    GEN.mkdir(parents=True, exist_ok=True)
    name = "fig_confirmatory.tex" if a.confirmatory else "fig_exploratory.tex"
    head = "% Generated by scripts/paper_figures.py. Do not edit.\n"
    (GEN / name).write_text(head + fig_evidence(df, analysis, confirm, res, a.confirmatory) + "\n", encoding="utf-8")
    dname = "descriptive_confirmatory.tex" if a.confirmatory else "descriptive_exploratory.tex"
    (GEN / dname).write_text(head + descriptive_macros(df, analysis, "ConfD" if a.confirmatory else "ExplD") + "\n",
                             encoding="utf-8")
    print(f"  written: paper/generated/{dname}")
    print(f"  written: paper/generated/{name} ({len(df)} rows, {df.groupby(['dataset', 'model']).ngroups} pairs)")
    if a.confirmatory:
        write_confirmatory_extras(df, analysis, confirm, res, head)


if __name__ == "__main__":
    main()
