"""Pilota 3 — il guadagno di codifica spettrale (forma chiusa) predice i bit risparmiati
da un quantizzatore che rispetta la geometria (KLT) rispetto a uno data-oblivious (rotazione casuale).
  pesi w_j=1          : G = AM(λ)/GM(λ)
  pesi w_j=E[(u_jᵀq)²] : G = AM(w)·AM(λ)/GM(w·λ)
Bit/dim risparmiati (alta risoluzione) = 10·log10(G)/6.02. Confronto con l'equivalenza osservata
(bit di TurboQuant-centrato necessari per eguagliare la recall del KLT), interpolando in log(1-recall)."""
import json
import numpy as np
import pandas as pd
from common import LAB, MODELS, OUT, load

p2 = pd.read_csv(OUT / "p2_query_weighted_klt.csv")
out = {}
for model in MODELS:
    X, Q = load(model)
    rng = np.random.default_rng(0)
    mu = X.mean(0)
    xs = X[rng.choice(len(X), 50_000, replace=False)] - mu
    lam, U = np.linalg.eigh(xs.T @ xs / len(xs))
    lam, U = lam[::-1].clip(1e-12), U[:, ::-1]
    gm = lambda v: np.exp(np.log(v).mean())
    wq = ((Q @ U) ** 2).mean(0)
    wd = lam + (U.T @ mu) ** 2
    G = {"mse": lam.mean() / gm(lam), "doc": wd.mean() * lam.mean() / gm(wd * lam),
         "query": wq.mean() * lam.mean() / gm(wq * lam)}
    pred_bits = {k: float(10 * np.log10(v) / 6.02) for k, v in G.items()}
    b = pd.read_csv(LAB / f"results/bench_{model}.csv")
    tq = b[b.method.str.match(r"TurboQuant-mse\d-centered")].sort_values("bits")
    tb, tr = tq.bits.values.astype(float), tq["recall@10"].values
    def equiv_bits(r):  # bit di TQ-centrato che danno recall r (interp. lineare in log(1-r))
        return float(np.interp(-np.log(1 - r), -np.log(1 - tr), tb, left=np.nan, right=np.nan))
    obs = {}
    for meth in ("KLT-MSE", "KLT-DOC", "KLT-QW"):
        for bits in (1, 2, 4):
            r = p2[(p2.model == model) & (p2.method == meth) & (p2.bits == bits)]["recall@10"].item()
            obs[f"{meth}@{bits}"] = round(equiv_bits(r) - bits, 2)
    out[model] = {"coding_gain_db": {k: round(float(10 * np.log10(v)), 2) for k, v in G.items()},
                  "predicted_bits_saved": {k: round(v, 2) for k, v in pred_bits.items()},
                  "observed_bits_saved_vs_TQc": obs,
                  "TQc_recall_by_bits": dict(zip(tb.astype(int).tolist(), tr.round(3).tolist()))}
    print(model, json.dumps(out[model], indent=1))
json.dump(out, open(OUT / "p3_coding_gain.json", "w"), indent=1)
