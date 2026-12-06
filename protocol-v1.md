# Protocol v1 · Geometry before quantizers: does the representation matter more than the compressor?

**Preregistered on 6 December 2026 and approved by the author, before any result of the confirmatory collections
was computed.** The protocol, the configurations, the harness, the analysis code and the hashes of the query samples
are frozen in `protocol-v1.lock` (SHA256 of each file, written by `scripts/freeze.py`); the commit that adds the lock
is tagged `protocol-v1` in git. At the freeze the grid had produced no result on the confirmatory collections: it was
paused before reaching them and restarted with the frozen code.

## Why

Two pilots on Amazon ESCI (e5-base-v2 and text-embedding-3-large at 1,536 dimensions) and an exploratory pass on
three BEIR collections (SciFact, NFCorpus, ArguAna) suggested four claims. The exploration chose the claims, the
analyses and the thresholds below, so it cannot confirm them. Five collections not yet analysed do.

1. **H1 · The model matters more than the compressor.** At the same bits per dimension, the choice of model explains
   most of the variation in retrieval quality; the choice of quantizer a small part.
2. **H2 · Quantizer differences depend on the common mode of the representation.** What centering gains for a random
   rotation (TurboQuant) grows with the anisotropy of the model (the norm of the mean vector, ‖μ‖).
3. **H3 · The tax of the spectrum can be computed in bits.** The bits per dimension saved by a transform coder that
   follows the spectrum (KLT), over a centered random rotation, are predicted by reverse water-filling on the
   covariance, before compressing.
4. **H4 · Compressed recall can be predicted without compressing.** A noise/margin law with one constant per
   quantizer, calibrated on a sample of queries, predicts recall@10 relative to float32.

H2 and H3 split the geometry into its two parts, the common mode and the spectrum.

## Data

| Role | Collections | Models |
|---|---|---|
| Exploratory, already seen | SciFact, NFCorpus, ArguAna; ESCI only for e5-base-v2 and openai-3-large-1536 (the pilots) | every model run on them |
| **Confirmatory, held out** | **SciDocs, FiQA, TREC-COVID, Quora, ESCI** | the 14 open models of `configs/models.yaml` (EmbeddingGemma included); openai-3-small, openai-3-large and gemini-embedding-001 on all but TREC-COVID |

- The confirmatory set is the fixed list of 80 (collection, model) pairs returned by
  `confirm.preregistered_pairs()`. Nothing outside it enters the decision rules, whatever the pipeline computes.
- Excluded as already seen: ESCI × e5-base-v2 and ESCI × openai-3-large-1536 (the pilots), and ESCI × openai-3-large,
  whose first 1,536 values are, up to normalisation, the pilot's vectors (Matryoshka truncation).
- openai-3-large-1536 is derived from openai-3-large by truncation and renormalisation, so it is not an independent
  model: it is reported descriptively and never enters the rules.
- TREC-COVID is excluded for the API models for cost, decided by the author on 6 December 2026, before any result.
  Cohere and Voyage are not included (no usable key); results added for them later are exploratory.
- Queries: only queries with at least one positive judgement are kept; at most 1,000 per collection, sampled with
  `random_state=42` where there are more (`src/geoq/data.py`). The hashes of each corpus and query sample
  (`data/*/meta.json`) are in the lock. BEIR's rule of excluding a document identical to the query applies. ESCI
  documents are truncated at 600 characters.
- No model or collection is dropped after results are seen. A pair or configuration that fails for technical reasons
  (for instance memory) is reported as missing, with its error.

## Methods

The grid `methods` of `configs/grid.yaml` at the locked hash: binary (symmetric and asymmetric, ± centering),
TurboQuant-mse (1–4 bits ± centering, and 5–6 bits centered, added by this protocol for H3), FAISS RaBitQ (1, 2, 4
bits, float queries, `qb=0`), scalar (4, 8 bits), KLT (0.5, 1, 2, 4 bits; weights mse, doc, query, the last
cross-fitted on two folds of queries, the folds fixed by seed and configuration name), PQ and OPQ (1, 2, 4 bits).
Queries are float32 for every method except the symmetric binary. Seed 0 throughout. **Bits are nominal**: they
exclude per-vector side information (TurboQuant's 4-byte norm, which costs 32/d bits per dimension) and global
parameters; the measured bytes are reported alongside. Model revisions and API call dates are recorded in each
`cache/emb/<collection>/<model>/meta.json`.

## Measures

- Quality: nDCG@10 on the collection's judgements (ESCI gains E = 1, S = 0.1, C = 0.01, I = 0); recall@10 against the
  exact float32 top 10; recall@10 after rescoring k ∈ {10 … 1000} candidates in float32.
- Geometry (no labels used): ‖μ‖, eigenvalues of the centered covariance, predicted bits saved by reverse
  water-filling (`src/geoq/geometry.py`).
- Predictor (`src/geoq/predictor.py`): on 200 calibration queries drawn with seed 0 (for KLT-query, those in the fold
  held out from fitting, about 100), the slope α and each query's offset are fitted on the scores of the query's exact
  top 200 and of 200 random documents; the noise constant used, κ_top, is the mean normalised squared residual over
  the top 200. Recall@10 is then simulated on all queries with κ_top. Calibration queries are also scored; on
  TREC-COVID, with 50 queries, they are all of them.

## Completeness and provenance

- A pair counts only if its folder holds the three pass markers of the grid (`.pass_quick`, `.pass_full`,
  `.pass_opq`) and no failed one. Pairs that do not are reported as missing, with the reason. For the pairs that
  count, the configurations of the grid without a result are listed, with the error of those that raised one and
  never succeeded (a pass marker is set even when a configuration inside it failed).
- Every result and geometry file written by `src/geoq/run.py` carries `lock_sha256` (`src/geoq/lock.py`): the digest
  of `protocol-v1.lock` if, when the file was written, every locked file matched the lock and no new file matching
  its patterns existed; `dirty:<digest>` otherwise; nothing before the freeze. A confirmatory pair with any row not
  stamped with an accepted digest is excluded and reported. The accepted digests are the lock's and any that a
  declared re-freeze records in `DEVIATIONS.md` as `accepted lock sha256: <digest>`. `geoq.confirm` refuses to run
  unless the code running it is itself the frozen one.
- Until the confirmatory run, no tool reads the confirmatory results: `geoq.collect`, `geoq.analysis` and
  `scripts/explainer_data.py` read only the folders they are given, by default the exploratory ones; `geoq.collect`
  writes `results/runs.parquet` and `.csv` only with `--all`, and the pipeline no longer runs it at the end;
  `logs/run.log`, which prints per-run metrics, stays unread.

## Decision rules

Computed by `python -m geoq.confirm` (`src/geoq/confirm.py`, built on `src/geoq/analysis.py`) at the locked hash.
Method families are those of `analysis.FAMILIES`.

| | Rule | Supported if |
|---|---|---|
| **H1** | For each collection and b ∈ {1, 2, 4}, a two-way decomposition (models × method families of `analysis.FAMILIES[b]`) of nDCG@10. Each table is balanced first: families present for at least 80% of the models are kept, then models missing any of them are dropped; a cell needs at least 3 models and 2 families | model share ≥ 0.50 in at least 80% of the cells, **and** median model share ≥ 0.70 |
| **H2** | Spearman ρ between ‖μ‖ and the gain of centering for TurboQuant at 2 bits (recall@10, centered minus raw), over model × collection pairs | ρ ≥ 0.5 **and** the 95% bootstrap interval (resampling models with all their pairs, 10,000 draws, seed 0) excludes 0 |
| **H3** | For KLT-query at 1 and 2 bits, in pairs with centered TurboQuant measured at all six widths: observed saving = b′ − b, where b′ is the first measured width at which centered TurboQuant's recall@10 (made monotone by a running maximum over increasing widths) reaches KLT's, with logit(recall) interpolated linearly between that width and the previous one; predicted saving = reverse water-filling with query weights (`geo.bits_saved_rwf_query_b*`); pooled over models, collections and both bit widths | **Not decided** if more than 25% of the cases fall above the measured range (b′ > 6); **not supported** if more than 10% fall below it (KLT worse than TurboQuant at 1 bit: a negative saving); otherwise supported if Pearson r ≥ 0.6 **and** mean absolute error ≤ 0.35 bit/dim over the cases in range |
| **H4** | Predicted minus measured recall@10, per family with float32 queries: TurboQuant ± centering, KLT (three weights), RaBitQ, PQ, OPQ, scalar, asymmetric binary ± centering | **Not decided** if any of the 11 families has no prediction; otherwise supported if every family has mean absolute error ≤ 0.02 **and** maximum absolute error ≤ 0.08. Failing families are named; rows without a prediction are counted |

Reported descriptively: the symmetric binary in H4 (it quantizes the query too, which the law does not model); the
share of cells where the model share exceeds the method share and the float32 models matched by another model's
compressed configuration with at least 8 times less memory (H1); the ratio between the range of recall@10 among
geometry-aware methods (centered TurboQuant, KLT-doc, RaBitQ) and among all families.

## Exploratory evidence

`python -m geoq.confirm --exploratory` applies the same rules to the collections already seen, with three
differences forced by the quick grid: only the quick pass is required, no stamp is required, and H3's six-width
requirement and H4's all-families requirement are relaxed. Its pairs are every model run on SciFact, NFCorpus and
ArguAna except the derived openai-3-large-1536, plus the ESCI pilot pair openai-3-large-1536 (the e5-base-v2 pilot
ran outside the harness and has no rows). Results are in `results/confirm/exploratory.md`: H1, H2, H3 and H4 are all
supported there, as they must be, since the thresholds come from those data. The exploratory grid was the quick
one: OPQ, the asymmetric binary, centered TurboQuant at 3, 5 and 6 bits and KLT at 0.5 bits were never seen. The
thresholds are not revised for them. The rest of the exploratory grid, computed after the freeze, is reported as
exploratory.

## When the analysis runs

Once, after the pipeline has finished the three passes of the grid on every confirmatory pair. If some pair has not
finished by 31 January 2027, the analysis runs on the pairs finished at that date and the others are reported as
missing, with the reason. Exploratory and descriptive analyses of the confirmatory collections come after this run,
not before.

## Not confirmatory

The number of rescoring candidates needed (k*), the two-stage curves, open against API models, the grouping by how
models were trained with respect to compression, timings and memory, and any analysis written after the freeze. The
paper labels them exploratory or descriptive.

## Pre-freeze review

Before the freeze, a sub-agent with its own context reviewed this protocol and its code as a referee, without access
to any confirmatory result. What it found, and what changed in response:

- **B1.** The first draft had a second part of H2, "the range of recall among geometry-aware methods is at most 0.7
  of the range among all methods". A subset's range can never exceed the full set's, and under pure noise the ratio
  is already about 0.64, so the rule held by construction. It was dropped: the ratio is now descriptive, and H2 is
  the common-mode claim alone.
- **B2.** The rules did not check completeness: a family without predictions vanished from H4, unfinished pairs
  entered, failures were not reported. Fixed by the completeness and provenance section and by "not decided" in H4.
- **I1.** Nothing restricted the analysis to the preregistered models. Fixed by the fixed list of 80 pairs.
- **I2.** Results from earlier code were indistinguishable from frozen-code results. Fixed by the lock stamp, the
  pause of the grid and the query-sample hashes in the lock.
- **I3.** Tools could expose confirmatory numbers before the run. Fixed by filtered reads, sealed logs, counts only.
- **I4.** H3's estimator was not pinned down: ties and dips, negative savings counted as "out of range", nominal
  versus measured bits. Fixed by the exact estimator, the 10% rule and the nominal-bits statement.
- **I5.** The exploratory evidence came from the quick grid. Declared above; thresholds not revised.
- **M1.** The first clause of H1 ("model share > method share") held under pure noise. Replaced by "model share
  ≥ 0.50".
- **M2.** The KLT-query folds depended on which configurations ran before. Fixed: folds seeded by configuration.
- **M3, M4, M5.** Wording of the predictor, the derived model, the query filter: fixed above.

A second pass by the same reviewer checked these fixes (synthetic tests of the stamp filter, the estimator, the rules)
and found nothing blocking. It raised: the stamp proved only that the lock existed, not that the frozen code wrote the
result (now the stamp re-hashes the locked files); `geoq.collect` still wrote every row to `runs.csv` at the end of
the pipeline (now exploratory by default, `--all` to write, removed from the pipeline); the predictor's wording; the
three differences of the exploratory run; crashes on very sparse data; no regression test of the stamp filter; errors
of configurations that later succeeded; the query-sample hashes not committed (they are, forced past `.gitignore`).
All were fixed before the freeze, each with a test where it applies.

## Deviations

Every change after the freeze goes in `DEVIATIONS.md`, with date, reason and effect. If a bug affecting results is
found in the harness, it is fixed with a regression test, the affected configurations are run again, and both results
are reported.

## Freeze

`scripts/freeze.py` writes `protocol-v1.lock` with the SHA256 of the files matched by the patterns of
`src/geoq/lock.py`: this file, `configs/*.yaml`, `src/geoq/**/*.py`, `scripts/pipeline.sh`, `scripts/freeze.py`,
`pyproject.toml`, `requirements-frozen.txt` and `data/*/meta.json`. `python scripts/freeze.py protocol-v1 --check`
verifies them. The commit that adds the lock, with the `data/*/meta.json` files it hashes, is tagged `protocol-v1`.
