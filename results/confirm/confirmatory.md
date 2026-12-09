# Protocol v1 — confirmatory

Pairs used: 80 of 80 expected; coverage {'esci-us': 15, 'fiqa': 17, 'quora': 17, 'scidocs': 17, 'trec-covid': 14}.
Missing: 0; not from the frozen code: 0; pairs with configuration errors: 0; pairs with configurations of the grid without a result: 0 (details in confirmatory.json).

| hypothesis | rule | verdict |
|---|---|---|
| H1 | model share >= 0.50 in >= 80% of (collection, b) cells, and median model share >= 0.70 | **supported** |
| H2 | Spearman rho(|mu|, centering gain of TurboQuant at b=2) >= 0.5, 95% bootstrap interval over models excludes 0 | **supported** |
| H3 | KLT-query, b in {1,2}: not decided if > 25% of cases above the measured range; not supported if > 10% below it; otherwise Pearson r(observed, predicted saving) >= 0.6 and MAE <= 0.35 nominal bit/dim over in-range cases | **supported** |
| H4 | all 11 families with float32 queries present; each: MAE(predicted, measured recall@10) <= 0.02 and max |error| <= 0.08 | **not supported** |

```json
{
 "H1": {
  "cells": 15,
  "share_cells_model_share_ge_0.5": 1.0,
  "median_model_share": 0.9675738674742974,
  "median_method_share": 0.01235866113151107,
  "descriptive_share_cells_model_gt_method": 1.0,
  "descriptive_float_models_matched_with_8x_less_memory": "76/80",
  "verdict": "supported"
 },
 "H2": {
  "n_pairs": 80,
  "n_models": 17,
  "rho": 0.9254508055175648,
  "ci95": [
   0.8245845708192729,
   0.9542612877591546
  ],
  "verdict": "supported"
 },
 "H3": {
  "excluded_incomplete_tq_curve": 0,
  "cases": 160,
  "share_above_range": 0.0,
  "share_below_range": 0.0125,
  "in_range": 158,
  "pearson_r": 0.8300171252124234,
  "mae_bits": 0.31436649837570735,
  "median_observed": 1.1975414832175095,
  "median_predicted": 1.4394307000802602,
  "verdict": "supported"
 },
 "H4": {
  "families": {
   "bin-asym": {
    "n": 80,
    "mae": 0.02771785879629631,
    "max_abs": 0.184575,
    "bias": -0.013672488425925949,
    "pass": false
   },
   "bin-asym-c": {
    "n": 80,
    "mae": 0.01575582561728396,
    "max_abs": 0.11219999999999997,
    "bias": -0.005751064814814822,
    "pass": false
   },
   "klt-doc": {
    "n": 320,
    "mae": 0.012533793402777788,
    "max_abs": 0.10949999999999999,
    "bias": 0.004352682291666595,
    "pass": false
   },
   "klt-mse": {
    "n": 320,
    "mae": 0.011989200424382706,
    "max_abs": 0.11207561728395066,
    "bias": 0.005655332754629566,
    "pass": false
   },
   "klt-query": {
    "n": 320,
    "mae": 0.01297718267746914,
    "max_abs": 0.10299999999999998,
    "bias": 0.005912568479938209,
    "pass": false
   },
   "opq": {
    "n": 240,
    "mae": 0.005244457304526717,
    "max_abs": 0.03412499999999996,
    "bias": 0.0027746373456789433,
    "pass": true
   },
   "pq": {
    "n": 240,
    "mae": 0.006932028034979415,
    "max_abs": 0.07549999999999996,
    "bias": 0.0035013413065843033,
    "pass": true
   },
   "rabitq": {
    "n": 240,
    "mae": 0.009045221193415701,
    "max_abs": 0.03650000000000009,
    "bias": -0.00851540123456797,
    "pass": true
   },
   "sq": {
    "n": 160,
    "mae": 0.002070790895061754,
    "max_abs": 0.03149999999999997,
    "bias": -0.0002788464506173552,
    "pass": true
   },
   "tq": {
    "n": 320,
    "mae": 0.010222717013888901,
    "max_abs": 0.09699999999999998,
    "bias": -0.007661223958333405,
    "pass": false
   },
   "tq-c": {
    "n": 480,
    "mae": 0.004294298482510275,
    "max_abs": 0.06349999999999989,
    "bias": -0.0011062853652264186,
    "pass": true
   }
  },
  "absent_families": [],
  "rows_without_prediction": {},
  "symmetric_binary_descriptive": {
   "bin-sym": {
    "n": 80,
    "mae": 0.07568878472222222,
    "bias": -0.07568878472222222
   },
   "bin-sym-c": {
    "n": 80,
    "mae": 0.11296129243827162,
    "bias": -0.11296129243827162
   }
  },
  "failing": [
   "bin-asym",
   "bin-asym-c",
   "klt-doc",
   "klt-mse",
   "klt-query",
   "tq"
  ],
  "verdict": "not supported"
 }
}
```
