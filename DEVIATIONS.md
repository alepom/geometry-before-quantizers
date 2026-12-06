# Deviations from protocol v1

Changes made after the freeze (`protocol-v1.lock`, tag `protocol-v1`), with date, reason and effect. The text of
`protocol-v1.md` stays as it was frozen; each entry below amends it.

## D1 · 6 December 2026 · The model of the ESCI pilot (confirmatory population)

**What was wrong.** `protocol-v1.md` (sections "Why", "Data" and "Exploratory evidence") says that the two ESCI pilots
used e5-base-v2 and text-embedding-3-large at 1,536 dimensions. The second is right; the first is not. The pilot used
**multilingual-e5-base**: `pilot/common.py` sets `MODELS = ["multilingual-e5-base", "text-embedding-3-large-1536"]`,
and every output in `pilot/results/` names that model. Its geometry on ESCI (‖μ‖ = 0.88) and its recall under
compression shaped the claims. As frozen, the confirmatory set therefore held a pair already seen (ESCI ×
multilingual-e5-base) and left out a pair never seen (ESCI × e5-base-v2), against the rule of the protocol that pairs
seen before the freeze do not enter the decision rules.

**How it was found.** While writing the paper, by checking the pilot code against the protocol. No result was read
to find it or to decide the correction: it follows from the pilot code alone.

**State of the data when it was corrected.** No confirmatory analysis had run. The grid had not reached ESCI with any
open model: no embedding, geometry or result of ESCI × e5-base-v2 or ESCI × multilingual-e5-base existed. On the
confirmatory collections only the quick pass had run, on part of SciDocs, and its results stay unread.

**Change.**
- `src/geoq/confirm.py`, `EXCLUDED_PAIRS`: `("esci-us", "e5-base-v2")` replaced by
  `("esci-us", "multilingual-e5-base")`. The confirmatory set still has 80 pairs: ESCI × e5-base-v2 enters it,
  ESCI × multilingual-e5-base leaves it. The comments of `EXCLUDED_PAIRS` and `exploratory_pairs()` name the right
  model.
- `src/geoq/analysis.py`: the descriptive figures highlight multilingual-e5-base, not e5-base-v2, as the pilots'
  reference model. No rule reads it.
- `tests/test_analysis_confirm.py`: the test of the preregistered pairs checks the corrected exclusion.

**What does not change.** The hypotheses, the decision rules, the thresholds, the seeds, the grid, the other
populations and the exploratory set (whose ESCI member stays the pilot pair run in the harness,
openai-3-large-1536; the multilingual-e5-base pilot, like the one the protocol attributed to e5-base-v2, ran outside
the harness). The pipeline was not stopped: it runs every model on every collection whatever the populations are, so
nothing had to be computed again.

**Re-freeze.** `protocol-v1.lock` was rewritten by `scripts/freeze.py protocol-v1` right after the change, in the same
command, at 14:31 on 6 December 2026; the lock still covers 35 files and its new digest is
`f727460c29ed50246def1edde0ff19ac480c67ff3eceea886e09859128b3b16a`. The commit that adds this entry and the new
lock is tagged `protocol-v1-dev1`. Results stamped with the original lock stay valid:

accepted lock sha256: 4116d988f12b62bd8b1d0404822f37eb7cbcf8f434283e8525216a29a972a48f
