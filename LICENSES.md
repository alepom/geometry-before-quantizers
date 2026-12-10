# License map

| Material | Path | License | Notes |
|---|---|---|---|
| Harness, analysis and paper scripts, tests, pilot code | `src/`, `scripts/`, `tests/`, `configs/`, `pilot/`, `pyproject.toml` | MIT (`LICENSE`) | |
| Paper text, figures and their sources | `paper/` | CC BY 4.0 | |
| Protocol, lock, deviations, documentation | `protocol-v1.md`, `protocol-v1.lock`, `DEVIATIONS.md`, `README.md`, `CITATION.cff`, `explainer/` | CC BY 4.0 | |
| Results | `results/` | CC BY 4.0 | metrics, constants, predictions and geometry statistics only; no text of the collections |
| Collection metadata | `data/*/meta.json` | CC BY 4.0 | counts and hashes only; no text of the collections |
| Embeddings of the API models | not in this repository | available from the author on request, for verification | not released publicly: they derive from texts whose licenses differ by collection, some of them non-commercial |

## Third-party material used, not redistributed in this repository

| Material | Use | Terms |
|---|---|---|
| BEIR collections: SciFact, NFCorpus, ArguAna, SciDocs, FiQA, TREC-COVID, Quora | corpora, queries and judgements | each under the terms of its original release (SciFact, for example, CC BY-NC 2.0); downloaded by the harness, not redistributed |
| Shopping Queries Dataset (ESCI, US) | corpus, queries and judgements | terms of its release; downloaded by the harness, not redistributed |
| Open embedding models (the paper's table of models) | embeddings | weights downloaded from Hugging Face under each model's license; not redistributed |
| OpenAI `text-embedding-3-small`, `text-embedding-3-large`; Google `gemini-embedding-001` | embeddings via the providers' APIs | providers' terms; embeddings not released publicly (see above) |
| FAISS | RaBitQ, PQ and OPQ | MIT; installed as a dependency, not vendored |
