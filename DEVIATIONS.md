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

## O1 · 6 December 2026 · How the grid is run (operational note, not a deviation)

Nothing locked changes: code, configurations, rules and lock are those of `protocol-v1-dev1`. What changes is how the
commands of the grid are scheduled and where the embeddings are stored.

- **Parallel runner.** From 6 December, 16:00, the passes run through `scripts/parallel_grid.py` instead of the loop of
  `scripts/pipeline.sh`. It issues, for each pass, the same `geoq.run` command as the pipeline (it checks them against
  `scripts/pipeline.sh` before starting) and writes the same markers. Several pairs run at once, each process with one
  to four threads, instead of one pair at a time with every thread. Reason: with every thread in contention, FAISS
  trained PQ and OPQ about 2 and 10 times slower per unit of work than on one thread (measured on synthetic data; no
  result was read), which would have put the end of the grid past 31 January 2027. A memory budget decides how many
  processes run together.
- **Order.** Only the 80 confirmatory pairs run before the confirmatory analysis. The full and OPQ passes of the
  exploratory collections, and the pairs outside the confirmatory set (the derived openai-3-large-1536, the ESCI pairs
  seen by the pilots), run afterwards, for the descriptive analyses only. A failed pass stops its pair (the pipeline
  went on to the next pass; the pair was missing from the rules either way). A pass killed by a signal (memory, a
  restart of the machine) is run again, at most twice.
- **Embeddings.** The missing embeddings of the confirmatory pairs are computed by `scripts/embed_queue.py` with the
  same command as the pipeline's embedding loop, one at a time, Quora and ESCI first. From 6 December the embedding
  cache (`cache/emb`) lives on an external disk, linked from its usual path, because the internal disk was full; the
  files were copied and checked with SHA256 before the originals were removed.
- **Sealed reads.** The standard output of `geoq.run`, with the metrics, still goes to `logs/run.log`, unread; the
  standard error (warnings, tracebacks) goes to `logs/grid_err/`, which may be read to diagnose failures. Before each
  pass, result files of the pair that do not parse (JSON) or open (NPZ), the trace of a process killed while writing,
  are deleted and computed again; their values are not read.
- **Interruption.** At about 16:07 on 6 December the machine ran out of memory while the runner was being restarted;
  every process stopped and nothing ran until about 23:00. Partial files are handled as above.
- **Numerics.** Results can differ in the last digits with the number of threads; no rule depends on such differences.
  Earlier the same day the pipeline's processes were limited to 8 cores (CPU affinity) to keep the computer usable;
  that affects speed only.
- **7 December, runner adjustments.** The memory model of the runner underestimated the OPQ passes on small corpora
  (FAISS keeps several copies of the 50k training sample: 4.1 GB measured on FiQA at 3,072 dimensions against 2.7
  planned); the model now counts them, and every OPQ pass runs on one thread. The runner was restarted at 08:28: the
  passes already running went on undisturbed, their threads and memory are counted, and when each ends its pass is
  started again, which skips every configuration already written and only adds the marker. From 10:27 the runner
  writes that marker itself when every file of the pass is already there (existence only, values unread), which is
  what that run would do. From 11:48 quick and full passes on corpora of 150k documents or more get 4 to 8 threads,
  since memory, not the processor, caps how many passes run. Scheduling only. From 12:36 on 8 December the quick and
  full passes whose planned peak exceeds 15 GB (Quora at 3,072 dimensions, which run alone) get 12 threads; same
  restart, same adoption of the passes already running.
- **7 December, an embedding retried.** The embedding of qwen3-embedding-0.6b on ESCI stopped at 07:32 with a generic
  CUDA error (the next model ran on the same GPU without trouble); it is computed again after the rest of the queue.
- **9 December, end of the grid and the non-confirmatory passes.** The grid finished on the 80 confirmatory pairs at
  01:32 (240 passes, no error file) and the confirmatory analysis ran once at 06:43. From 07:04 the passes still
  missing on non-confirmatory pairs (full and OPQ on SciFact, NFCorpus and ArguAna; quick, full and OPQ of
  openai-3-large-1536 on SciDocs and FiQA) run with the same `geoq.run` commands as `scripts/pipeline.sh`, one pair per
  process, one thread each, six at a time. No locked file changed; their results carry the same stamp.
