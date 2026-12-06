"""Analisi dei risultati: una sezione per ciascuna delle quattro tesi, più k* per i due stadi.

  python -m geoq.analysis              # ricostruisce results/runs.parquet e analizza
  python -m geoq.analysis --no-collect # usa runs.parquet così com'è

Uscite in results/analysis/:
  summary.md                 numeri chiave, in italiano, rigenerato a ogni esecuzione
  t1_varianza.csv            T1: quota di varianza di nDCG@10 spiegata da modello e da metodo
  t1_dominanza.csv           T1: con quanta meno memoria un altro modello compresso batte il float32
  t1_pareto.csv              T1: frontiera memoria/qualità per dataset
  t2_centratura.csv          T2: guadagno della centratura e anisotropia ‖μ‖
  t2_dispersione.csv         T2: dispersione tra metodi, tutti o solo quelli che rispettano la geometria
  t3_tassa.csv               T3: bit risparmiati da KLT, osservati e previsti dallo spettro
  t4_predittore.csv          T4: errore del predittore per famiglia di metodi
  k_star.csv                 candidati da riordinare per recall@10 ≥ 0,99
  fig_*.png                  figure
Le analisi tollerano griglie incomplete: usano ciò che c'è e lo dichiarano.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy import stats

from . import collect, config

OUT = config.RESULTS / "analysis"
# collections already seen before protocol v1 (esci-us holds the pilot pair openai-3-large-1536 only)
EXPLORATORY_DATASETS = ["scifact", "nfcorpus", "arguana"]

SHORT = {
    "all-minilm-l6-v2": "MiniLM-L6", "all-mpnet-base-v2": "MPNet", "e5-base-v2": "e5-base",
    "multilingual-e5-base": "mE5-base", "multilingual-e5-large-instruct": "mE5-large-instr",
    "bge-base-en-v1.5": "BGE-base", "bge-m3": "BGE-M3", "gte-modernbert-base": "GTE-ModernBERT",
    "nomic-embed-text-v1.5": "Nomic-v1.5", "mxbai-embed-large-v1": "mxbai-large",
    "snowflake-arctic-embed-m-v2.0": "Arctic-M-v2", "embeddinggemma-300m": "EmbeddingGemma",
    "qwen3-embedding-0.6b": "Qwen3-0.6B", "granite-embedding-278m-multilingual": "Granite-278M",
    "openai-3-small": "OpenAI-3-small", "openai-3-large": "OpenAI-3-large",
    "openai-3-large-1536": "OpenAI-3-large-1536", "gemini-embedding-001": "Gemini-001", "voyage-4": "Voyage-4",
}
# famiglie confrontate a parità di bit per dimensione (T1, T2)
FAMILIES = {1: ["tq", "tq-c", "klt-mse", "klt-doc", "klt-query", "rabitq", "bin-sym-c"],
            2: ["tq", "tq-c", "klt-mse", "klt-doc", "klt-query", "rabitq", "pq"],
            4: ["tq", "tq-c", "klt-mse", "klt-doc", "klt-query", "rabitq", "sq"]}
AWARE = ["tq-c", "klt-doc", "rabitq"]  # metodi che tengono conto della geometria (centratura o spettro)
GROUP = {"tq": "rotazione", "tq-c": "rotazione", "rabitq": "rotazione", "sq": "rotazione", "pq": "rotazione",
         "klt-mse": "KLT", "klt-doc": "KLT", "klt-query": "KLT"}  # il resto (binario) è "altri"


def short(m: str) -> str:
    return SHORT.get(m, m)


def family(r) -> str:
    m, c = r["method"], str(r.get("centered")) == "True"
    if m == "turboquant":
        return "tq-c" if c else "tq"
    if m == "klt":
        return f"klt-{r['weighting']}"
    if m.startswith("binary"):
        return m.replace("binary_", "bin-") + ("-c" if c else "")
    return m


def load(refresh: bool = True, datasets: list[str] | None = None,
         pairs: list[tuple[str, str]] | None = None) -> pd.DataFrame:
    """Results as one table. With `datasets` and/or (dataset, model) `pairs`, only those folders are read
    (protocol v1: the confirmatory results are read only by the confirmatory run)."""
    if refresh or datasets is not None or pairs is not None:
        df = collect.collect(datasets, pairs=pairs)
    else:
        df = pd.read_parquet(config.RESULTS / "runs.parquet")
    df["family"] = df.apply(family, axis=1)
    df["bits"] = df["bits"].astype(float)
    return df


# ------------------------------------------------------------------ T1: il modello conta più del compressore
def _anova2(tab: pd.DataFrame) -> tuple[float, float, float]:
    """Quote di varianza (modello, metodo, interazione) di una tabella modelli × metodi completa."""
    v = tab.values
    g = v.mean()
    ss = ((v - g) ** 2).sum()
    ss_mod = v.shape[1] * ((v.mean(1) - g) ** 2).sum()
    ss_met = v.shape[0] * ((v.mean(0) - g) ** 2).sum()
    return ss_mod / ss, ss_met / ss, 1 - (ss_mod + ss_met) / ss


def _balanced(g: pd.DataFrame, fams: list[str], metric: str) -> pd.DataFrame:
    tab = g[g.family.isin(fams)].pivot_table(index="model", columns="family", values=metric)
    tab = tab.loc[:, tab.notna().mean() >= 0.8]
    return tab.dropna()


def variance(df: pd.DataFrame, metric: str = "ndcg@10") -> pd.DataFrame:
    rows = []
    for (ds, b), g in df[df.bits.isin([1, 2, 4])].groupby(["dataset", "bits"]):
        for subset, fams in (("tutti", FAMILIES[int(b)]), ("geometria", AWARE)):
            tab = _balanced(g, fams, metric)
            if tab.shape[0] < 3 or tab.shape[1] < 2:
                continue
            m, k, i = _anova2(tab)
            rows.append({"dataset": ds, "bits": int(b), "metodi": subset, "n_modelli": tab.shape[0],
                         "n_metodi": tab.shape[1], "quota_modello": m, "quota_metodo": k, "quota_interazione": i,
                         # in punti di nDCG: escursione tra modelli a metodo fisso e tra metodi a modello fisso
                         "escursione_tra_modelli": float((tab.max(axis=0) - tab.min(axis=0)).median()),
                         "escursione_tra_metodi": float((tab.max(axis=1) - tab.min(axis=1)).median())})
    return pd.DataFrame(rows)


def pareto(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for ds, g in df.groupby("dataset"):
        g = g.sort_values(["bytes_per_vec", "ndcg@10"], ascending=[True, False])
        best = -np.inf
        for _, r in g.iterrows():
            if r["ndcg@10"] > best:
                best = r["ndcg@10"]
                out.append(r[["dataset", "model", "run_id", "family", "bits", "bytes_per_vec", "ndcg@10"]])
    return pd.DataFrame(out)


def dominance(df: pd.DataFrame) -> pd.DataFrame:
    """Per ogni modello in float32: la configurazione più piccola di un altro modello che lo eguaglia."""
    rows = []
    for ds, g in df.groupby("dataset"):
        fl = g[g.method == "float32"]
        comp = g[g.method != "float32"]
        for _, f in fl.iterrows():
            c = comp[(comp.model != f.model) & (comp["ndcg@10"] >= f["ndcg@10"])]
            if c.empty:
                continue
            best = c.sort_values(["bytes_per_vec", "ndcg@10"], ascending=[True, False]).iloc[0]
            rows.append({"dataset": ds, "modello_float32": f.model, "ndcg_float32": f["ndcg@10"],
                         "byte_float32": f.bytes_per_vec, "battuto_da": best.model, "configurazione": best.run_id,
                         "byte": best.bytes_per_vec, "ndcg": best["ndcg@10"],
                         "memoria_in_meno": f.bytes_per_vec / best.bytes_per_vec})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ T2: le differenze dipendono dalla geometria
def centering(df: pd.DataFrame) -> pd.DataFrame:
    p = df[df.family.isin(["tq", "tq-c"])].pivot_table(index=["dataset", "model", "bits"], columns="family",
                                                       values="recall@10").dropna().reset_index()
    geo = df.groupby(["dataset", "model"])["geo.mean_norm"].first().reset_index()
    p = p.merge(geo, on=["dataset", "model"])
    p["guadagno_centratura"] = p["tq-c"] - p["tq"]
    return p.rename(columns={"geo.mean_norm": "norma_media_mu"})


def dispersion(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (ds, m, b), g in df[df.bits.isin([1, 2, 4])].groupby(["dataset", "model", "bits"]):
        r = g.set_index("family")["recall@10"]
        alln = r.reindex(FAMILIES[int(b)]).dropna()
        aw = r.reindex(AWARE).dropna()
        if len(alln) < 3 or len(aw) < 2:
            continue
        rows.append({"dataset": ds, "model": m, "bits": int(b), "escursione_tutti": alln.max() - alln.min(),
                     "escursione_geometria": aw.max() - aw.min(), "peggiore": alln.idxmin(), "migliore": alln.idxmax()})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ T3: la tassa della geometria in bit
def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _b_equiv(bs: np.ndarray, rs: np.ndarray, target: float) -> float:
    """Nominal bits/dim centered TurboQuant needs for recall@10 = `target` (protocol v1, H3).

    The curve is made monotone with a running maximum over increasing widths; the answer is the first measured
    width whose recall reaches the target, with logit(recall) interpolated linearly between it and the previous
    width. Returns NaN above the measured range (never reached) and -inf below it (the smallest width already
    does better: the saving is negative)."""
    o = np.argsort(bs)
    bs, ls = np.asarray(bs, float)[o], np.maximum.accumulate(_logit(np.asarray(rs, float)[o]))
    t = _logit(target)
    if t < ls[0]:
        return -np.inf
    if t > ls[-1]:
        return np.nan
    k = int(np.argmax(ls >= t))
    if k == 0:
        return float(bs[0])
    return float(bs[k - 1] + (t - ls[k - 1]) / (ls[k] - ls[k - 1]) * (bs[k] - bs[k - 1]))


def tax(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (ds, m), g in df.groupby(["dataset", "model"]):
        tq = g[g.family == "tq-c"]
        if len(tq) < 2:
            continue
        bs, rs = tq.bits.values, tq["recall@10"].values
        for w in ("mse", "doc", "query"):
            for _, k in g[g.family == f"klt-{w}"].iterrows():
                b = k.bits
                pred = k.get(f"geo.bits_saved_rwf_{w}_b{b:g}")
                be = _b_equiv(bs, rs, k["recall@10"])
                where = "sotto" if be == -np.inf else ("sopra" if np.isnan(be) else "")
                rows.append({"dataset": ds, "model": m, "pesi": w, "bits": b, "recall_klt": k["recall@10"],
                             "bit_equivalenti_tq": be if np.isfinite(be) else np.nan, "fuori_intervallo": where,
                             "risparmio_osservato": be - b if np.isfinite(be) else np.nan,
                             "risparmio_previsto": pred, "tq_bits_misurati": int(len(tq))})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ T4: il predittore
def predictor(df: pd.DataFrame) -> pd.DataFrame:
    p = df.dropna(subset=["pred_recall@10_pred"]).copy()
    p["errore"] = p["pred_recall@10_pred"] - p["recall@10"]
    p["errore_due_stadi_k100"] = p.get("pred_ts_recall@10_k100") - p.get("ts_recall@10_k100")
    agg = p.groupby("family").agg(n=("errore", "size"), bias=("errore", "mean"),
                                  errore_medio_ass=("errore", lambda e: e.abs().mean()),
                                  errore_max_ass=("errore", lambda e: e.abs().max()),
                                  errore_medio_ass_k100=("errore_due_stadi_k100", lambda e: e.abs().mean()))
    agg["pearson"] = p.groupby("family").apply(
        lambda g: g["pred_recall@10_pred"].corr(g["recall@10"]) if len(g) > 2 else np.nan)
    return agg.reset_index()


def k_star(df: pd.DataFrame, target: float = 0.99) -> pd.DataFrame:
    ks = sorted(int(c.rsplit("k", 1)[1]) for c in df.columns if c.startswith("ts_recall@10_k"))
    def first(r, pre):
        for k in ks:
            v = r.get(f"{pre}{k}")
            if v is not None and np.isfinite(v) and v >= target:
                return k
        return np.nan
    d = df[df.method != "float32"].copy()
    d["k_star"] = d.apply(lambda r: first(r, "ts_recall@10_k"), axis=1)
    d["k_star_previsto"] = d.apply(lambda r: first(r, "pred_ts_recall@10_k"), axis=1)
    return d[["dataset", "model", "run_id", "family", "bits", "bytes_per_vec", "recall@10", "k_star", "k_star_previsto"]]


# ------------------------------------------------------------------ figure
INK, INK2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
SERIES = ["#257de0", "#f47230", "#00b894"]  # primi tre slot della palette categorica (validi su tutte le coppie)
MUTED = "#c8c8c8"


def _style(plt):
    plt.rcParams.update({
        "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "font.size": 10,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
        "axes.spines.right": False, "axes.titlesize": 11, "axes.titlecolor": INK, "axes.titleweight": "bold",
        "legend.frameon": False, "legend.labelcolor": INK, "lines.linewidth": 1.6, "lines.markersize": 6})


def _diag(ax, lo, hi):
    ax.plot([lo, hi], [lo, hi], color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)


def figures(df, var, cen, tx, pr_rows, highlight):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    made = []

    # F1 — memoria contro qualità: frontiera di ogni modello, tre modelli evidenziati
    dsets = [d for d, g in df.groupby("dataset") if g.model.nunique() >= 3]
    if dsets:
        n = len(dsets)
        cols = min(n, 4)
        rows_ = int(np.ceil(n / cols))
        fig, axes = plt.subplots(rows_, cols, figsize=(4.2 * cols, 3.6 * rows_), squeeze=False)
        for ax, ds in zip(axes.flat, dsets):
            g = df[df.dataset == ds]
            for m, gm in g.groupby("model"):
                fr = pareto(gm.assign(dataset=ds))
                hl = m in highlight
                c = SERIES[highlight.index(m)] if hl else MUTED
                ax.plot(fr.bytes_per_vec, fr["ndcg@10"], color=c, lw=2 if hl else 1, zorder=3 if hl else 2,
                        label=short(m) if hl else None, marker="o" if hl else None, ms=4)
                f = gm[gm.method == "float32"]
                ax.scatter(f.bytes_per_vec, f["ndcg@10"], s=36, facecolor=SURF, edgecolor=c, lw=1.6, zorder=4)
            ax.set_xscale("log", base=2)
            ax.set_title(ds, loc="left")
            ax.set_xlabel("byte per vettore")
            ax.set_ylabel("nDCG@10")
        for ax in axes.flat[n:]:
            ax.axis("off")
        h, lab = axes.flat[0].get_legend_handles_labels()
        fig.legend(h, lab, loc="upper right", ncol=3)
        fig.suptitle("Qualità contro memoria: ogni linea è un modello (migliore metodo a ogni budget); "
                     "cerchi vuoti = float32", x=0.01, ha="left", fontsize=11, color=INK)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        fig.savefig(OUT / "fig_t1_memoria_qualita.png", dpi=150)
        plt.close(fig)
        made.append("fig_t1_memoria_qualita.png")

    # F2 — quote di varianza: modello, metodo, interazione
    if not var.empty:
        v = var[var.metodi == "tutti"].sort_values(["dataset", "bits"])
        fig, ax = plt.subplots(figsize=(7, 0.42 * len(v) + 1.2))
        y = np.arange(len(v))
        left = np.zeros(len(v))
        for col, lab, c in (("quota_modello", "modello", SERIES[0]), ("quota_metodo", "metodo", SERIES[1]),
                            ("quota_interazione", "interazione", MUTED)):
            ax.barh(y, v[col], left=left, color=c, edgecolor=SURF, lw=2, label=lab, height=0.7)
            left += v[col].values
        ax.set_yticks(y, [f"{d} · {b} bit" for d, b in zip(v.dataset, v.bits)])
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
        ax.grid(axis="y", visible=False)
        ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
        ax.set_title("Varianza di nDCG@10 spiegata da modello e da metodo, a parità di bit", loc="left", pad=28)
        fig.tight_layout()
        fig.savefig(OUT / "fig_t1_varianza.png", dpi=150)
        plt.close(fig)
        made.append("fig_t1_varianza.png")

    # F3 — guadagno della centratura contro anisotropia
    if not cen.empty:
        fig, ax = plt.subplots(figsize=(6, 4.2))
        for b, c in zip((1, 2, 4), SERIES):
            s = cen[cen.bits == b]
            ax.scatter(s.norma_media_mu, s.guadagno_centratura, s=30, color=c, edgecolor=SURF, lw=1, label=f"{b} bit",
                       zorder=3)
        ax.axhline(0, color=INK2, lw=1)
        ax.set_xlabel("‖μ‖: quanto i vettori puntano tutti nella stessa direzione")
        ax.set_ylabel("recall@10: centrato − non centrato")
        ax.set_title("TurboQuant: la centratura aiuta tanto più quanto il modello è anisotropo", loc="left")
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUT / "fig_t2_centratura.png", dpi=150)
        plt.close(fig)
        made.append("fig_t2_centratura.png")

    # F4 — tassa della geometria: previsto contro osservato
    t = tx[(tx.pesi == "doc")].dropna(subset=["risparmio_osservato", "risparmio_previsto"]) if not tx.empty else tx
    if len(t):
        fig, ax = plt.subplots(figsize=(5.2, 4.6))
        for b, c in zip((1, 2), SERIES):
            s = t[t.bits == b]
            ax.scatter(s.risparmio_previsto, s.risparmio_osservato, s=30, color=c, edgecolor=SURF, lw=1,
                       label=f"KLT a {b} bit", zorder=3)
        lo = float(min(t.risparmio_previsto.min(), t.risparmio_osservato.min(), 0))
        hi = float(max(t.risparmio_previsto.max(), t.risparmio_osservato.max()))
        _diag(ax, lo, hi)
        ax.set_xlabel("bit/dim risparmiabili, previsti dallo spettro")
        ax.set_ylabel("bit/dim risparmiati, osservati")
        ax.set_title("La tassa della geometria si calcola prima di comprimere", loc="left")
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUT / "fig_t3_tassa.png", dpi=150)
        plt.close(fig)
        made.append("fig_t3_tassa.png")

    # F5 — predittore: recall prevista contro misurata
    p = df.dropna(subset=["pred_recall@10_pred"])
    if len(p):
        fig, ax = plt.subplots(figsize=(5.2, 4.8))
        groups = p.family.map(lambda f: GROUP.get(f, "altri"))
        for gname, c in zip(("rotazione", "KLT", "altri"), SERIES):
            s = p[groups == gname]
            lab = {"rotazione": "TurboQuant, RaBitQ, PQ, SQ", "KLT": "KLT",
                   "altri": "binario (il predittore lo sottostima)"}[gname]
            ax.scatter(s["pred_recall@10_pred"], s["recall@10"], s=22, color=c, edgecolor=SURF, lw=0.8,
                       label=lab, zorder=3, alpha=0.9)
        _diag(ax, 0, 1)
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("recall@10 prevista (senza comprimere)")
        ax.set_ylabel("recall@10 misurata")
        ax.set_title("La recall compressa si prevede dalla geometria", loc="left")
        ax.legend(loc="upper left")
        fig.tight_layout()
        fig.savefig(OUT / "fig_t4_predittore.png", dpi=150)
        plt.close(fig)
        made.append("fig_t4_predittore.png")
    return made


# ------------------------------------------------------------------ sintesi
def _fmt(x, d=3):
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}".replace(".", ",")


def summary(df, var, dom, cen, disp, tx, pr, ks, made) -> str:
    L = ["# Analisi intermedia", "",
         f"*Generato da `python -m geoq.analysis`. Righe: {len(df)}; dataset: "
         f"{', '.join(f'{d} ({g.model.nunique()} modelli)' for d, g in df.groupby('dataset'))}.*", ""]

    L += ["## T1. Il modello conta più del compressore", ""]
    if not var.empty:
        v = var[var.metodi == "tutti"]
        L += [f"- A parità di bit per dimensione, il **modello** spiega in mediana il "
              f"**{_fmt(100 * v.quota_modello.median(), 0)}%** della varianza di nDCG@10, il **metodo** il "
              f"**{_fmt(100 * v.quota_metodo.median(), 0)}%** (interazione {_fmt(100 * v.quota_interazione.median(), 0)}%).",
              f"- In punti di nDCG@10: a metodo fisso i modelli distano in mediana "
              f"{_fmt(v.escursione_tra_modelli.median())}, a modello fisso i metodi {_fmt(v.escursione_tra_metodi.median())}."]
        va = var[var.metodi == "geometria"]
        if len(va):
            L += [f"- Tra i soli metodi che rispettano la geometria ({', '.join(AWARE)}) la quota del metodo ha mediana "
                  f"{_fmt(100 * va.quota_metodo.median(), 1)}% (massimo {_fmt(100 * va.quota_metodo.max(), 1)}%)."]
    if not dom.empty:
        L += [f"- In {len(dom)} casi su {int((df.method == 'float32').sum())} un altro modello compresso eguaglia "
              f"il nDCG@10 di un modello in float32; la memoria in meno ha mediana "
              f"**{_fmt(dom.memoria_in_meno.median(), 0)}×** (massimo {_fmt(dom.memoria_in_meno.max(), 0)}×)."]
        top = dom.sort_values("memoria_in_meno", ascending=False).head(3)
        for _, r in top.iterrows():
            L += [f"  - {r.dataset}: {short(r.battuto_da)} `{r.configurazione}` ({_fmt(r.byte, 0)} B, nDCG "
                  f"{_fmt(r.ndcg)}) ≥ {short(r.modello_float32)} in float32 ({_fmt(r.byte_float32, 0)} B, "
                  f"{_fmt(r.ndcg_float32)})."]
    L += [""]

    L += ["## T2. Le differenze tra quantizzatori dipendono dalla geometria", ""]
    if not cen.empty:
        for b in (1, 2, 4):
            s = cen[cen.bits == b]
            if len(s) > 3:
                rho = stats.spearmanr(s.norma_media_mu, s.guadagno_centratura)[0]
                L += [f"- TurboQuant a {b} bit: la centratura guadagna in mediana {_fmt(s.guadagno_centratura.median())} "
                      f"di recall@10 (massimo {_fmt(s.guadagno_centratura.max())}); correlazione con ‖μ‖: ρ = {_fmt(rho, 2)}."]
    if not disp.empty:
        for b in (1, 2, 4):
            s = disp[disp.bits == b]
            if len(s):
                L += [f"- {b} bit: escursione mediana di recall@10 tra tutti i metodi {_fmt(s.escursione_tutti.median())}, "
                      f"tra quelli che rispettano la geometria {_fmt(s.escursione_geometria.median())}."]
    L += [""]

    L += ["## T3. La tassa della geometria si calcola in bit", ""]
    t = tx.dropna(subset=["risparmio_osservato", "risparmio_previsto"]) if not tx.empty else tx
    for w in ("doc", "mse", "query"):
        s = t[t.pesi == w] if len(t) else t
        if len(s) > 3:
            err = s.risparmio_osservato - s.risparmio_previsto
            L += [f"- KLT ({w}) contro TurboQuant centrato: risparmio osservato mediano "
                  f"{_fmt(s.risparmio_osservato.median(), 2)} bit/dim, previsto {_fmt(s.risparmio_previsto.median(), 2)}; "
                  f"errore medio assoluto {_fmt(err.abs().mean(), 2)}, correlazione {_fmt(s.risparmio_osservato.corr(s.risparmio_previsto), 2)} "
                  f"(n = {len(s)}; {int(tx[tx.pesi == w].risparmio_osservato.isna().sum())} casi fuori dall'intervallo misurato)."]
    L += [""]

    L += ["## T4. La recall compressa si prevede senza comprimere", ""]
    if not pr.empty:
        L += ["| famiglia | n | bias | errore medio ass. | errore max | Pearson | errore medio ass. due stadi (k=100) |",
              "|---|---|---|---|---|---|---|"]
        for _, r in pr.sort_values("errore_medio_ass").iterrows():
            L += [f"| {r.family} | {r.n} | {_fmt(r.bias)} | {_fmt(r.errore_medio_ass)} | {_fmt(r.errore_max_ass)} | "
                  f"{_fmt(r.pearson, 2)} | {_fmt(r.errore_medio_ass_k100)} |"]
    L += [""]

    L += ["## Due stadi: quanti candidati riordinare (recall@10 ≥ 0,99)", ""]
    if not ks.empty:
        piv = ks[ks.bits.isin([1, 2, 4])].pivot_table(index="family", columns="bits", values="k_star", aggfunc="median")
        L += ["| famiglia | " + " | ".join(f"{int(b)} bit" for b in piv.columns) + " |",
              "|---|" + "---|" * len(piv.columns)]
        for f, r in piv.iterrows():
            L += [f"| {f} | " + " | ".join(_fmt(x, 0) for x in r.values) + " |"]
        L += ["", "Mediana tra modelli e dataset; i valori possibili sono 10, 20, 50, 100, 200, 500, 1000."]
    L += ["", "## Figure", ""] + [f"- [{m}]({m})" for m in made]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description="Analisi descrittiva delle quattro tesi")
    ap.add_argument("--no-collect", action="store_true")
    ap.add_argument("--all", action="store_true",
                    help="tutte le collezioni; prima dell'analisi confermativa (protocollo v1) solo le esplorative")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    df = load(refresh=not a.no_collect, datasets=None if a.all else EXPLORATORY_DATASETS)
    var, dom, par = variance(df), dominance(df), pareto(df)
    cen, disp, tx = centering(df), dispersion(df), tax(df)
    pr, ks = predictor(df), k_star(df)
    for name, t in (("t1_varianza", var), ("t1_dominanza", dom), ("t1_pareto", par), ("t2_centratura", cen),
                    ("t2_dispersione", disp), ("t3_tassa", tx), ("t4_predittore", pr), ("k_star", ks)):
        t.to_csv(OUT / f"{name}.csv", index=False)
    fl = df[df.method == "float32"].copy()
    fl["pct"] = fl.groupby("dataset")["ndcg@10"].rank(pct=True)
    rank = fl.groupby("model")["pct"].mean().sort_values()
    # tre modelli evidenziati, sempre gli stessi colori: il migliore, mE5-base (riferimento dei pilota, DEVIATIONS.md
    # D1), il più debole
    highlight = [rank.index[-1]]
    for m in ["multilingual-e5-base", *rank.index[len(rank) // 2:], *rank.index]:
        if m in rank.index and m not in highlight and len(highlight) < 2:
            highlight.append(m)
    highlight += [next(m for m in rank.index if m not in highlight)]
    made = figures(df, var, cen, tx, pr, highlight)
    (OUT / "summary.md").write_text(summary(df, var, dom, cen, disp, tx, pr, ks, made))
    print((OUT / "summary.md").read_text())


if __name__ == "__main__":
    main()
