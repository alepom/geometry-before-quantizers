# studio-embeddings — Geometry before quantizers

Harness sperimentale per il paper sulla compressione degli embedding. La tesi, i contributi e i risultati sono nel paper
([`paper/`](paper/)); il codice dei pilota è in [`pilot/`](pilot/).

> Le differenze tra quantizzatori sono quasi tutte un disallineamento con la geometria della rappresentazione.
> Una volta tenuta in conto la geometria, la perdita che resta dipende dai margini del modello, e la qualità finale dal modello.

## Setup

```bash
python3.13 -m venv .venv
.venv/bin/pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.venv/bin/pip install -e ".[api,dev]"
.venv/bin/python -m pytest -q          # 25 test, 15-30 s
```

Le versioni esatte dell'ambiente usato sono in `requirements-frozen.txt`.

- **Modelli gated** (es. EmbeddingGemma): serve un token Hugging Face (`HF_TOKEN`).
- **API:** le chiavi si leggono dalle variabili `OPENAI_API_KEY`, `GEMINI_API_KEY`, `VOYAGE_API_KEY` e `CO_API_KEY`.

## Pipeline

```bash
# 1. dataset nel formato unificato (BEIR scaricato in data/_downloads; ESCI da search-tech-2026)
.venv/bin/python -m geoq.data prepare scifact nfcorpus fiqa arguana scidocs trec-covid quora esci-us
.venv/bin/python -m geoq.data list

# 2. embedding (cache in cache/emb/<dataset>/<modello>/, riprendibile a blocchi da 20.000)
.venv/bin/python -m geoq.embed run --models e5-base-v2 bge-base-en-v1.5 --datasets scifact fiqa
.venv/bin/python -m geoq.embed import-lab2      # OpenAI 3-large-1536 su ESCI, già pagati nel Lab 2
.venv/bin/python -m geoq.embed estimate --models openai-3-large gemini-embedding-001   # stima costi
.venv/bin/python -m geoq.embed run --models openai-3-large --datasets scifact --yes    # solo con --yes
.venv/bin/python -m geoq.embed status

# 3. griglia dei metodi (configs/grid.yaml: 'methods' completa, 'quick' ridotta)
.venv/bin/python -m geoq.run --datasets scifact --models all-minilm-l6-v2 --grid quick
.venv/bin/python -m geoq.run --datasets esci-us --models openai-3-large-1536 --only klt turboquant

# 4. tabella unica
.venv/bin/python -m geoq.collect                # conteggio, solo collezioni esplorative (protocollo v1)
.venv/bin/python -m geoq.collect --all          # results/runs.parquet e .csv: solo dopo l'analisi confermativa
```

Per i run lunghi sui modelli open:

```bash
setsid nohup bash scripts/pipeline.sh > logs/pipeline.out 2>&1 < /dev/null &   # staccato dalla sessione
tail -f logs/pipeline.log                                                      # avanzamento
kill -- -$(cat logs/pipeline.pid)                                              # stop (riprende da dove era)
```

Come funziona la pipeline:
- l'embedding su GPU (dataset piccoli prima) e la griglia su CPU girano in parallelo;
- la griglia procede in tre passate: `quick`, poi completa senza OPQ, poi solo OPQ;
- variabili utili: `DATASETS`, `MODELS`, `API_MODELS` e `API_DATASETS`. Impostare `API_MODELS` vale come consenso alla spesa;
- un modello non disponibile (chiave API assente, licenza HF non accettata) viene saltato senza marker: basta rilanciare;
- marker: `cache/emb/<d>/<m>/.failed` e `results/runs/<d>/<m>/.pass_*`. Cancellandoli, quel passo viene rifatto.

## Protocollo v1 (prespecificato, congelato in git)

Lo studio ha due parti.
- **Esplorativa:** SciFact, NFCorpus, ArguAna e i pilota ESCI. Lì sono nate le quattro tesi e le soglie.
- **Confermativa:** SciDocs, FiQA, TREC-COVID, Quora ed ESCI, su 80 coppie (dataset, modello) fissate in anticipo.

Regole, soglie e popolazioni sono in [protocol-v1.md](protocol-v1.md), congelato in `protocol-v1.lock` con il tag git `protocol-v1`. Ogni modifica successiva va in [DEVIATIONS.md](DEVIATIONS.md): finora una, D1 (il modello del pilota ESCI), con il lock ricongelato nel tag `protocol-v1-dev1`.

```bash
.venv/bin/python -I scripts/freeze.py protocol-v1 --check   # il codice è ancora quello congelato?
.venv/bin/python -I -m geoq.confirm --exploratory           # regole sui dati già visti (prova del codice)
.venv/bin/python -I -m geoq.confirm                         # analisi confermativa: una volta sola, a griglia finita
```

Finché l'analisi confermativa non è stata eseguita:
- `geoq.analysis` e `scripts/explainer_data.py` leggono solo le collezioni esplorative (`geoq.analysis --all` solo dopo);
- `geoq.collect` legge solo le collezioni esplorative e non scrive file, a meno di `--all`;
- `logs/run.log` resta chiuso, perché contiene le metriche di ogni configurazione;
- ogni risultato porta `lock_sha256`, che certifica il codice congelato (oppure `dirty:…`).

## Paper

Bozza LaTeX in `paper/`, sul modello di tracetrim: nessun numero scritto a mano.

```bash
.venv/bin/python -I scripts/paper_numbers.py     # paper/generated/numbers.tex, meta.tex, table_*.tex
.venv/bin/python -I scripts/paper_figures.py     # figura e numeri descrittivi esplorativi (copia nel tag protocol-v1)
(cd paper && ~/.local/bin/tectonic -X compile main.tex)
```

- La parte esplorativa legge i risultati congelati nel tag `protocol-v1`, non la copia di lavoro.
- La parte confermativa legge solo `results/confirm/confirmatory.json`: finché non esiste, i numeri escono come
  **[pending]**. Dopo l'analisi: `paper_numbers.py`, poi `paper_figures.py --confirmatory`.
- Le scelte dell'autore (versione, licenze, repository, embedding API, `RELEASED`) stanno in testa a
  `scripts/paper_numbers.py`; finché un valore manca, nel paper esce **[author to decide]**.
- `paper/references_check.md`: fonte primaria e stato di verifica di ogni voce della bibliografia.

## Struttura

| Percorso | Contenuto |
|---|---|
| `configs/models.yaml` | 15 modelli open e 7 configurazioni API (il 1536 di OpenAI è derivato dal 3072): prefissi, max_len, tipo di training rispetto alla compressione |
| `configs/datasets.yaml` | ESCI (200k prodotti) e 7 dataset BEIR, massimo 1.000 query ciascuno |
| `configs/grid.yaml` | metodi × bit, candidati per i due stadi, parametri del predittore |
| `src/geoq/data.py` | preparazione e caricamento; esclusione del documento-query come in BEIR |
| `src/geoq/embed.py` | sentence-transformers su GPU, OpenAI, Gemini, Voyage, Cohere; cache e stima dei costi |
| `src/geoq/quantizers/` | TurboQuant-mse (± centratura), KLT (mse/doc/query), binario (sim./asim.), SQ 4/8, PQ, OPQ, RaBitQ |
| `src/geoq/metrics.py` | recall@10 rispetto al float32, nDCG@10, due stadi, IC bootstrap |
| `src/geoq/geometry.py` | anisotropia, spettro, guadagno di codifica, bit risparmiabili (reverse water-filling), margini |
| `src/geoq/predictor.py` | legge rumore/margine: calibrazione di (α, κ) e recall simulata, anche con rescoring |
| `src/geoq/run.py` | runner riprendibile; un JSON e un NPZ (metriche per query) per configurazione |
| `src/geoq/analysis.py` | analisi descrittiva delle quattro tesi (varianza modello/metodo, dominanza, centratura, tassa in bit, predittore, k*); tabelle, figure e `summary.md` in `results/analysis/` |
| `src/geoq/confirm.py` | regole di decisione del protocollo v1 sulle coppie prespecificate, con controlli di completezza e provenienza; esito in `results/confirm/` |
| `protocol-v1.md`, `.lock`, `DEVIATIONS.md` | protocollo prespecificato, impronte SHA256 dei file congelati, deviazioni |
| `explainer/` | pagina divulgativa (`index.html` più `data.json` da `scripts/explainer_data.py`), pubblicata come artifact |
| `pilot/` | i tre pilota iniziali su ESCI (codice autonomo, venv di search-tech-2026) |

## Uscite

- `results/runs/<dataset>/<modello>/<run_id>.json`, con:
  - byte per vettore e byte globali;
  - tempi;
  - recall@10 e @100 rispetto al float32;
  - nDCG@10 con IC al 95%;
  - Δ nDCG;
  - due stadi (recall e nDCG dopo il rescoring di k ∈ {10…1000} candidati);
  - predittore: α, κ, recall prevista, correlazione per query, due stadi previsti.
- `results/runs/.../<run_id>.npz`: le stesse metriche per query, per bootstrap e test appaiati.
- `results/geometry/<dataset>__<modello>.json`: statistiche di geometria, senza etichette.
- `cache/exact/<dataset>/<modello>.npz`: top-1000 esatto in float32.

## Scelte metodologiche da ricordare

- **Query sempre in float32** (ricerca asimmetrica) per tutti i metodi, tranne il binario simmetrico. FAISS `IndexRaBitQ` di default quantizza la query a 4 bit (`qb=4`); qui `qb=0`. Il Lab 2 usava il default.
- **KLT con pesi dalle query:** cross-fitting a 2 fold. I pesi stimati su metà delle query servono l'altra metà, quindi nessuna query vede la propria statistica.
- **Il predittore** calibra (α, κ) su 200 query (top-200 esatti più 200 documenti casuali), rimuovendo l'offset per query, che non conta per il ranking. Poi simula su tutte le query. Il κ usato è quello stimato sui top.
- **OPQ in FAISS è lento:** 10 iterazioni e 50.000 vettori di training. È nella griglia completa, non in `quick`.
- **ESCI** è troncato a 600 caratteri per documento, come gli embedding OpenAI già pagati.
- **Compatibilità con transformers 5** (`embed._compat_patches`), per il codice remoto scritto per transformers 4:
  - nomic-bert: ripristino di `get_extended_attention_mask`;
  - GTE/arctic-v2: ricostruzione dei buffer `position_ids` e della cache RoPE, che restano non inizializzati;
  - arctic gira senza xformers (`config_kwargs` in `models.yaml`).
  Il controllo è l'nDCG@10 in float32 su SciFact, in linea con MTEB: nomic 0,703, arctic 0,718, gte-modernbert 0,760, mxbai 0,739.

## Da fare

- Libreria RaBitQ ufficiale (VectorDB-NTU) accanto a quella di FAISS, per chiarire l'anomalia su e5 (vedi la proposta, §7).
- Metodo "native": output int8/binari di Voyage e Cohere (training consapevole della quantizzazione).
- Troncamento Matryoshka più quantizzazione, per i modelli MRL.
- Un dataset italiano.
- `geoq.examples`: titoli dei primi 10 risultati per circa 30 query ESCI, in float32 e compressi, per la pagina divulgativa (proposta, §10).
- Analisi: versione finale delle figure per il paper. La tassa in bit va stimata anche fuori dall'intervallo misurato (oggi molti casi KLT a 2 bit superano TurboQuant a 4 bit).
