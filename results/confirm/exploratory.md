# Protocol v1 — exploratory

Pairs used: 41 of 44 expected; coverage {'arguana': 13, 'nfcorpus': 13, 'scifact': 15}.
Missing: 3; not from the frozen code: 0; pairs with configuration errors: 0; pairs with configurations of the grid without a result: 0 (details in exploratory.json).

| hypothesis | rule | verdict |
|---|---|---|
| H1 | model share >= 0.50 in >= 80% of (collection, b) cells, and median model share >= 0.70 | **supported** |
| H2 | Spearman rho(|mu|, centering gain of TurboQuant at b=2) >= 0.5, 95% bootstrap interval over models excludes 0 | **supported** |
| H3 | KLT-query, b in {1,2}: not decided if > 25% of cases above the measured range; not supported if > 10% below it; otherwise Pearson r(observed, predicted saving) >= 0.6 and MAE <= 0.35 nominal bit/dim over in-range cases | **supported** |
| H4 | all 11 families with float32 queries present; each: MAE(predicted, measured recall@10) <= 0.02 and max |error| <= 0.08 | **supported** |

```json
{
 "H1": {
  "cells": 9,
  "share_cells_model_share_ge_0.5": 1.0,
  "median_model_share": 0.966867837907422,
  "median_method_share": 0.017356739519229773,
  "descriptive_share_cells_model_gt_method": 1.0,
  "descriptive_float_models_matched_with_8x_less_memory": "38/41",
  "verdict": "supported"
 },
 "H2": {
  "n_pairs": 41,
  "n_models": 15,
  "rho": 0.95801393728223,
  "ci95": [
   0.8349696668202128,
   0.9788298033383828
  ],
  "verdict": "supported"
 },
 "H3": {
  "cases": 82,
  "share_above_range": 0.07317073170731707,
  "share_below_range": 0.0,
  "in_range": 76,
  "pearson_r": 0.8925691126372501,
  "mae_bits": 0.12702548731331492,
  "median_observed": 1.4195466748502614,
  "median_predicted": 1.4836464671102965,
  "verdict": "supported"
 },
 "H4": {
  "families": {
   "klt-doc": {
    "n": 123,
    "mae": 0.0054923345247383844,
    "max_abs": 0.030959752321981338,
    "bias": 0.004195568937887411,
    "pass": true
   },
   "klt-mse": {
    "n": 123,
    "mae": 0.005460533866948533,
    "max_abs": 0.03410000000000002,
    "bias": 0.0033342344383195284,
    "pass": true
   },
   "klt-query": {
    "n": 123,
    "mae": 0.005682428452767437,
    "max_abs": 0.02461300309597525,
    "bias": 0.004209247652847959,
    "pass": true
   },
   "pq": {
    "n": 41,
    "mae": 0.00443144931913709,
    "max_abs": 0.016640866873064764,
    "bias": 0.0033047975030832933,
    "pass": true
   },
   "rabitq": {
    "n": 123,
    "mae": 0.005703024868484011,
    "max_abs": 0.02739938080495352,
    "bias": -0.0038748640791362106,
    "pass": true
   },
   "sq": {
    "n": 82,
    "mae": 0.0017266445795262935,
    "max_abs": 0.010061919504644301,
    "bias": -0.000548184260867454,
    "pass": true
   },
   "tq": {
    "n": 123,
    "mae": 0.008137461510064028,
    "max_abs": 0.048125000000000084,
    "bias": -0.006566533053101493,
    "pass": true
   },
   "tq-c": {
    "n": 123,
    "mae": 0.004754694094154573,
    "max_abs": 0.023450000000000082,
    "bias": -0.0012726650138019124,
    "pass": true
   }
  },
  "absent_families": [
   "opq",
   "bin-asym",
   "bin-asym-c"
  ],
  "rows_without_prediction": {},
  "symmetric_binary_descriptive": {
   "bin-sym-c": {
    "n": 41,
    "mae": 0.10850209922223066,
    "bias": -0.10850209922223066
   }
  },
  "failing": [],
  "verdict": "supported"
 }
}
```
