# references_check.md: bibliography verification log

Checked on 2026-12-06 for `paper/references.bib` (64 keys: the original 63 plus `guo2020scann`, added in a follow-up; see section 3).

**How the sources were read**
- arXiv metadata (title, authors, dates, comments, journal-ref, DOI) came from the arXiv API (`export.arxiv.org/api/query`), which serves the same record as the `arxiv.org/abs/<id>` page linked below.
- DOI metadata came from the DOI registry record (Crossref REST API, `api.crossref.org/works/<doi>`). IEEE Xplore, SpringerLink, Wiley Online Library and DBLP block automated access (bot challenge or 403), so for those publishers the Crossref record behind the DOI was the primary source.
- ACL Anthology and NeurIPS entries were checked against the official `.bib` files on aclanthology.org and proceedings.neurips.cc.
- ICLR, TMLR, COLM and workshop entries were checked against the OpenReview forum records (venue field and official BibTeX) through the OpenReview API.

**Status legend**
- `verified`: every fact you gave matches the source. A shortened title may have been completed to the full one.
- `corrected`: a fact you gave (title, authors, venue, year) was wrong, or a later venue version now exists. The change is described in the row.
- `not found`: no such entry. **None of the 63 keys is in this state.**

**Style notes**
- `plainnat` does not print `eprint`. For that reason, arXiv-only entries also carry `howpublished = {arXiv preprint arXiv:<id>}`. Venue versions keep the arXiv id in `eprint`.
- For more than 10 authors, `and others` is used only for EmbeddingGemma (87 authors), Gemini Embedding (47) and Granite (22). Every other entry lists all authors.

---

## 1. Per-key verification

### Quantization and coding

| Key | Primary source(s) | Status | Notes |
|---|---|---|---|
| `jegou2011pq` | https://doi.org/10.1109/TPAMI.2010.57 | verified | TPAMI 33(1):117–128, Jan 2011. The DOI record gives the authors as initials (H. Jégou, M. Douze, C. Schmid). |
| `ge2013opq` | https://doi.org/10.1109/CVPR.2013.379 | **corrected** | The CVPR 2013 title is **"Optimized Product Quantization for Approximate Nearest Neighbor Search"**, pp. 2946–2953. The short title "Optimized Product Quantization" belongs to the TPAMI 2014 journal version (doi:10.1109/TPAMI.2013.240). Authors: Tiezheng Ge, Kaiming He, Qifa Ke, Jian Sun. |
| `guo2020scann` | https://proceedings.mlr.press/v119/guo20h.html (official PMLR BibTeX) | verified | Added in a follow-up. Title matches exactly. ICML 2020, PMLR vol. 119, pp. 3887–3896. Seven authors: Ruiqi Guo, Philip Sun, Erik Lindgren, Quan Geng, David Simcha, Felix Chern, Sanjiv Kumar. Editors: Hal Daumé III, Aarti Singh. ScaNN's anisotropic loss "more greatly penalizes the parallel component of a datapoint's residual relative to its orthogonal component" (abstract). |
| `brandt2010transform` | https://doi.org/10.1109/CVPR.2010.5539852 | verified | CVPR 2010, pp. 1815–1822. Single author: Jonathan Brandt. |
| `gao2024rabitq` | https://doi.org/10.1145/3654970 ; https://arxiv.org/abs/2405.12497 | verified | Proc. ACM Manag. Data (PACMMOD) 2(3):1–27, 2024. The arXiv comment reads "accepted by SIGMOD 2024". Authors: Jianyang Gao, Cheng Long. |
| `gao2025extrabitq` | https://doi.org/10.1145/3725413 ; https://arxiv.org/abs/2409.09913 | verified | PACMMOD 3(3):1–26, June 2025 (SIGMOD 2025 issue). Six authors: Gao, Gou, Xu, Yang, Long, Wong. Title matches exactly. |
| `zandieh2025turboquant` | https://arxiv.org/abs/2504.19874 ; https://openreview.net/forum?id=tO3ASKZlok | **corrected** | **Published at ICLR 2026** (poster, "The Fourteenth International Conference on Learning Representations"). The entry is now `@inproceedings`, year 2026, with arXiv 2504.19874 in `eprint`. The title and the four authors (Zandieh, Daliri, Hadian, Mirrokni) are unchanged. |
| `douze2024faiss` | https://arxiv.org/abs/2401.08281 ; https://doi.org/10.1109/TBDATA.2025.3618474 | **corrected** | **Published in IEEE Transactions on Big Data 12(2):346–361, April 2026**, under the journal title "The Faiss Library". The entry now cites the journal version, year 2026. The nine authors match arXiv. |
| `lloyd1982` | https://doi.org/10.1109/TIT.1982.1056489 | verified | IEEE Trans. Inf. Theory 28(2):129–137, March 1982. The DOI record gives the author as "S. Lloyd". |
| `max1960` | https://doi.org/10.1109/TIT.1960.1057548 | verified | Vol. 6, no. 1, pp. 7–12, March 1960. The DOI record files it under the journal's current name, *IEEE Transactions on Information Theory*. In 1960 the journal was the *IRE Transactions on Information Theory*, and the .bib uses that name. Author: J. Max. |
| `cover2006elements` | https://doi.org/10.1002/047174882X ; https://www.wiley.com/en-us/Elements+of+Information+Theory%2C+2nd+Edition-p-9780471241959 | verified | 2nd ed., Wiley, hardcover July 2006, ISBN 978-0-471-24195-9. The Crossref record dates the online version to 2005. |
| `gersho1992vq` | https://doi.org/10.1007/978-1-4615-3626-0 ; library catalog record (Texas A&M libcat, "Vector quantization and signal compression") | verified | Kluwer Academic Publishers, Boston, 1992. Kluwer International Series in Engineering and Computer Science, vol. 159. ISBN 0-7923-9181-0. The DOI record now lists Springer US as the imprint. |
| `goyal2001transform` | https://doi.org/10.1109/79.952802 | verified | IEEE Signal Processing Magazine 18(5):9–21, 2001. Author: V. K. Goyal. |
| `huang1963block` | https://doi.org/10.1109/TCOM.1963.1088759 | verified | Vol. 11, no. 3, pp. 289–296, Sept 1963. The DOI record uses the journal's later name, *IEEE Transactions on Communications*. IEEE indexes the 1963 volume as *Communications Systems*, and the .bib uses that name. The DOI record gives the authors as "J. Huang, P. Schultheiss". |

### Embedding geometry

| Key | Primary source(s) | Status | Notes |
|---|---|---|---|
| `ethayarajh2019contextual` | https://aclanthology.org/D19-1006/ | verified | Full title completed: "How Contextual are Contextualized Word Representations? Comparing the Geometry of BERT, ELMo, and GPT-2 Embeddings". EMNLP-IJCNLP 2019, pp. 55–65. |
| `mu2018allbutthetop` | https://openreview.net/forum?id=HkuGJ3kCb ; https://arxiv.org/abs/1702.01417 | verified | ICLR 2018. **Author note:** the ICLR/OpenReview version lists only Jiaqi Mu and Pramod Viswanath. arXiv v2 also lists Suma Bhat as the second author. The .bib follows the venue version (2 authors). |
| `gao2019degeneration` | https://openreview.net/forum?id=SkEYojRqtm ; https://arxiv.org/abs/1907.12009 | verified | ICLR 2019 (poster). Authors: Gao, He, Tan, Qin, Wang, Liu. |
| `li2020bertflow` | https://aclanthology.org/2020.emnlp-main.733/ | verified | EMNLP 2020, pp. 9119–9130. Six authors (Bohan Li et al.). |
| `su2021whitening` | https://arxiv.org/abs/2103.15316 | verified | arXiv only: the record has no journal-ref and no venue version turned up. Authors: Jianlin Su, Jiarun Cao, Weijie Liu, Yangyiwen Ou. |
| `timkey2021rogue` | https://aclanthology.org/2021.emnlp-main.372/ | verified | Full title completed: "All Bark and No Bite: Rogue Dimensions in Transformer Language Models Obscure Representational Quality". EMNLP 2021, pp. 4527–4546. |
| `meanbias2025` | https://arxiv.org/abs/2511.11041 ; https://openreview.net/forum?id=H4IOCKYUoI | **corrected** (identified + venue) | The arXiv id resolves to the expected topic. **Title:** "Correcting Mean Bias in Text Embeddings: A Refined Renormalization with Training-Free Improvements on MMTEB". **Authors:** Xingyu Ren, Youran Sun, Haoyu Liang. Dates: v1 Nov 2025, v2 Jun 2026. Also accepted at the **ICML 2026 Workshop on Combining Theory and Benchmarks (CTB)**. Following your rule (cite the venue version), the entry is `@inproceedings` (year 2026) with the arXiv id kept. If you treat workshops as non-archival, switch it to `@misc` arXiv. |
| `binaryhetero2026` | https://arxiv.org/abs/2605.17524 | verified (identified) | The arXiv id resolves to the expected topic. **Title:** "Covariance Structure and Coordinate Heterogeneity Govern Binary Quantization of Contrastive Embeddings". **Author:** Wenxuan Xiao (sole author). Dates: v1 May 2026, v2 29 May 2026. |

### Embedding compression and recent work

| Key | Primary source(s) | Status | Notes |
|---|---|---|---|
| `kusupati2022matryoshka` | https://proceedings.neurips.cc/paper_files/paper/2022/hash/c32319f4868da7613d78af9993100e42-Abstract.html (official .bib) | verified | NeurIPS 2022, vol. 35, pp. 30233–30249, doi:10.52202/068431-2192. All 11 authors listed. |
| `yamada2021bpr` | https://aclanthology.org/2021.acl-short.123/ | verified | ACL-IJCNLP 2021, **Volume 2: Short Papers**, pp. 979–986. |
| `shakir2024quantization` | https://huggingface.co/blog/embedding-quantization | verified | Exact title matches. Published 22 March 2024. Authors: Aamir Shakir, Tom Aarsen, Sean Lee (HF user "SeanLee97"). |
| `zhou2026bitaware` | https://arxiv.org/abs/2612.05551 | verified | Title matches exactly. Authors: Shu Zhou, Yufei Song, Jinman Leng, Xin Wang, Tao Fan, Hao Wang. Submitted 3 Dec 2026. The arXiv comment reads "AAAI 2027 Received". AAAI 2027 has not happened yet, so the entry stays an arXiv citation. |
| `herman2026closedforms` | https://arxiv.org/abs/2609.00364 | verified | Full title: "Closed Forms and Synthetic Twins: Predicting Approximate Nearest Neighbor Recall from Embedding Statistics". Sole author: Shmuel Herman. |
| `li2026residual` | https://arxiv.org/abs/2610.37707 | verified | Full title: "Relevance-Guided Residual Calibration for Spectral Compression of Dense Retrieval Embeddings". Authors: Yongkang Li, Panagiotis Eustratiadis, Evangelos Kanoulas. The arXiv comment reads "Under Review". |
| `hakari2026` | https://arxiv.org/abs/2606.22778 | verified | Full title: "HAKARI-Bench: A Lightweight Benchmark for Comparing Retrieval Architectures and Efficiency Settings under Unified Conditions". Sole author: Yuichi Tateno. |
| `ptq2026embedders` | https://arxiv.org/abs/2609.16391 | verified | Full title: "Where Post-Training Quantization Breaks Text Embedders: A Measured Map Across Four Embedder Families". Sole author: Hyojung Han. **Scope warning:** this paper quantizes the encoder's *weights* (weight-only PTQ). It does not quantize the output embedding vectors. See section 2. |
| `topk2026limits` | https://arxiv.org/abs/2606.11780 | verified | Full title: "What Limits Does Quantization Place on Dense Top-k Retrieval? A Theoretical Study". Authors: Koki Okajima, Tsukasa Yoshida (NTT). |
| `spendbits2026` | https://arxiv.org/abs/2608.04074 | verified | Full title: "Spend Bits Where Queries Look: KV Cache Vector Quantization with Attention-Preserving Transforms". Authors: Fernández-Menduiña, Ziashahabi, Pavez, Ortega, Avestimehr. |
| `revisiting2026` | https://arxiv.org/abs/2604.19528 ; https://openreview.net/forum?id=7Kdsoa3fTn | **corrected** (venue added) | Title matches exactly. Eight authors: Gao, Gou, Xu, Shi, Yang, Li, Wong, Long. Also accepted at **VecDB 2026, the 2nd Workshop on Vector Databases (VLDB 2026)**. The entry is `@inproceedings` with the arXiv id kept. The same workshop caveat as `meanbias2025` applies. |
| `eden2026turboquant` | https://arxiv.org/abs/2604.18555 | verified | Exact title: "A Note on TurboQuant and the Earlier DRIVE/EDEN Line of Work". Authors: Ben-Basat, Ben-Itzhak, Mendelson, Mitzenmacher, Portnoy, Vargaftik. |
| `hier2026mrlquant` | https://arxiv.org/abs/2611.06859 ; https://doi.org/10.1016/j.ins.2026.124271 | **corrected** | **Published in Information Sciences 763 (2027) 124271** (open access; Crossref issue date Feb 2027). The entry now cites the journal version, year 2027; the key keeps "2026". Title: "Balancing hierarchical representation and quantization: A performance trade-off in text embeddings". Authors: Ponel, Polignano, Purificato, Temizkan, Levantesi, Semeraro, De Luca. |

### Benchmarks, data, metrics, method

| Key | Primary source(s) | Status | Notes |
|---|---|---|---|
| `thakur2021beir` | https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/hash/65b9eea6e1cc6bb9f0cd2a47751a186f-Abstract-round2.html (official .bib) ; https://arxiv.org/abs/2104.08663 | verified | NeurIPS Datasets and Benchmarks Track 2021, vol. 1. The venue title spells "**Heterogeneous**"; arXiv spells "Heterogenous". The .bib uses the venue spelling. |
| `reddy2022esci` | https://arxiv.org/abs/2206.06588 | verified | arXiv only. Nine authors (Reddy, Màrquez, Valero, Rao, Zaragoza, Bandyopadhyay, Biswas, Xing, Subbian). |
| `muennighoff2023mteb` | https://aclanthology.org/2023.eacl-main.148/ | verified | EACL 2023, pp. 2014–2037. |
| `jarvelin2002ndcg` | https://doi.org/10.1145/582415.582418 | verified | ACM TOIS 20(4):422–446, Oct 2002. |
| `efron1993bootstrap` | https://doi.org/10.1007/978-1-4899-4541-9 ; library catalog / Routledge listing for ISBN 0412042312 | verified | Chapman & Hall, New York, 1993. Monographs on Statistics and Applied Probability, vol. 57. |
| `nosek2018prereg` | https://doi.org/10.1073/pnas.1708274114 | verified | PNAS 115(11):2600–2606, 2018. Authors: Nosek, Ebersole, DeHaven, Mellor. |
| `wadden2020scifact` | https://aclanthology.org/2020.emnlp-main.609/ | verified | EMNLP 2020, pp. 7534–7550. |
| `boteva2016nfcorpus` | https://doi.org/10.1007/978-3-319-30671-1_58 | verified | ECIR 2016, *Advances in Information Retrieval*, LNCS vol. 9626, pp. 716–722. The DOI record lacks the volume number; it comes from Springer's chapter citation as returned by search. |
| `wachsmuth2018arguana` | https://aclanthology.org/P18-1023/ | verified | ACL 2018 (long papers), pp. 241–251. Authors: Wachsmuth, Syed, Stein. |
| `cohan2020specter` | https://aclanthology.org/2020.acl-main.207/ | verified | ACL 2020, pp. 2270–2282. |
| `maia2018fiqa` | https://doi.org/10.1145/3184558.3192301 | verified | Companion Proceedings of The Web Conference 2018 (WWW '18, Lyon), pp. 1941–1942. Seven authors. |
| `voorhees2020treccovid` | https://doi.org/10.1145/3451964.3451965 ; https://arxiv.org/abs/2005.04474 | verified | ACM SIGIR Forum 54(1):1–12, June 2020. Nine authors. |

### Models

| Key | Primary source(s) | Status | Notes |
|---|---|---|---|
| `reimers2019sbert` | https://aclanthology.org/D19-1410/ | verified | EMNLP-IJCNLP 2019, pp. 3982–3992. |
| `wang2020minilm` | https://proceedings.neurips.cc/paper/2020/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html (official .bib) | verified | NeurIPS 2020, vol. 33, pp. 5776–5788. |
| `song2020mpnet` | https://proceedings.neurips.cc/paper/2020/hash/c3a690be93aa602ee2dc0ccab5b7b67e-Abstract.html (official .bib) | verified | NeurIPS 2020, vol. 33, pp. 16857–16867. |
| `wang2022e5` | https://arxiv.org/abs/2212.03533 | verified | arXiv only. Eight authors. v2 (2024) fixes the SummEval numbers. |
| `wang2024me5` | https://arxiv.org/abs/2402.05672 | verified | arXiv only. Six authors. |
| `xiao2024cpack` | https://doi.org/10.1145/3626772.3657878 | verified | SIGIR 2024, pp. 641–649. |
| `chen2024bgem3` | https://aclanthology.org/2024.findings-acl.137/ | **corrected** (title) | The venue title is "**M3-Embedding**: Multi-Linguality, Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge Distillation", without the "BGE" prefix. Findings of ACL 2024, pp. 2318–2335. The Anthology spells the first author "Jianlyu Chen"; arXiv spells "Jianlv Chen". |
| `li2023gte` | https://arxiv.org/abs/2308.03281 | verified | arXiv only. Six authors. |
| `warner2024modernbert` | https://aclanthology.org/2025.acl-long.127/ ; https://arxiv.org/abs/2412.13663 | **corrected** | **Published at ACL 2025** (Volume 1: Long Papers), pp. 2526–2547. Title: "Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference". The venue version has **13 authors**: Nathan Cooper, listed on arXiv, is absent, and Griffin Adams appears as "Griffin Thomas Adams". The .bib follows the Anthology. |
| `nussbaum2024nomic` | https://openreview.net/forum?id=IPmzyQSiQE ; https://arxiv.org/abs/2402.01613 | **corrected** | **Published in TMLR (2025)** with a Reproducibility Certification. The TMLR author order is Nussbaum, Morris (John Xavier), **Mulyar, Duderstadt**; arXiv has Duderstadt before Mulyar. The .bib follows TMLR. |
| `mxbai2024` | https://www.mixedbread.com/blog/mxbai-embed-large-v1 (redirected from mixedbread.ai) | **corrected** | The exact title is "Open Source Strikes Bread - New Fluffy **Embedding** Model" (singular, not "Embeddings"). Published 8 March 2024. The page's own citation lists the authors as Sean Lee, Aamir Shakir, Darius Koenig, Julius Lipp. The page introduces mxbai-embed-large-v1. |
| `yu2024arctic2` | https://openreview.net/forum?id=H6so82c2Sw ; https://arxiv.org/abs/2412.04506 | **corrected** | **Published at COLM 2025** (Second Conference on Language Modeling). Authors: Puxuan Yu, Luke Merrick, Gaurav Nuti, Daniel F. Campos. |
| `vera2025embeddinggemma` | https://arxiv.org/abs/2509.20354 ; https://huggingface.co/google/embeddinggemma-300m (authors' own citation) | verified | arXiv only, 87 authors. **Name note:** the authors' own citation writes the first author as "Schechter Vera, Henrique", while arXiv metadata parses it as "Vera, Henrique Schechter". The .bib follows the authors' form, so natbib prints "Schechter Vera et al. (2025)". Change the author field to `Vera, Henrique Schechter` if you want "Vera et al.". |
| `zhang2025qwen3emb` | https://arxiv.org/abs/2506.05176 | verified | arXiv only. All 12 authors listed. |
| `awasthy2025granite` | https://arxiv.org/abs/2502.20204 | verified | arXiv only, 22 authors. The .bib lists the first 10, then "others". |
| `openai2024emb3` | https://openai.com/index/new-embedding-models-and-api-updates/ | verified | "New embedding models and API updates", OpenAI, 25 January 2024. Introduces text-embedding-3-small/-large and the `dimensions` parameter. |
| `lee2025gemini` | https://arxiv.org/abs/2503.07891 | verified | arXiv only, 47 authors. The .bib lists the first 10, then "others". |

**Totals:** 53 verified (including `guo2020scann`), 11 corrected, 0 not found.

**2026 arXiv ids:** every id resolved to a paper on the topic you described. None points to a different paper.

---

## 2. Related-work facts for the 2025–2026 papers

### `zhou2026bitaware`: Bit-Aware Scaling Laws for Memory-Bounded Dense Retrieval (arXiv 2612.05551)

**What it does.** It fits scaling laws that model retrieval loss jointly in embedding dimension, document-side precision, model size, corpus size and index budget. The loss splits into an "effective representation capacity" term and an irreducible low-bit distortion floor ε(b). The laws predict when a high-dimensional, low-precision code beats a low-dimensional, high-precision code at equal bytes.

**Setup.** Six controlled dual encoders plus public checkpoints (e5, bge, gte, contriever, Qwen). Only documents are quantized; queries stay fp16.

**Claims:**
- *Scaling laws for dimension vs precision at fixed memory*: **TRUE.** Abstract: "ask whether a system should spend a fixed memory budget on more dimensions or more precision". The comparisons are memory-matched, e.g. 768-d fp16 vs 3072-d int4 vs 12288-d binary.
- *int8/int4/int2/binary, PCA, PQ/OPQ*: **TRUE, and the paper tests more.** "Quantization and Indexing Protocol" and "Baselines": scalar int8/int4/int2 use symmetric per-vector quantization after L2 normalization, and binary uses the sign. The paper also includes PCA, random rotation, whitening, PQ, OPQ, a JPQ-style learned PQ, Matryoshka truncation and random projection, plus HNSW and IVF-PQ systems.
- *Effective rank correlates with int4 loss (r ≈ 0.71)*: **TRUE.** Diagnostics section: "across datasets, effective rank has Pearson correlation 0.71 with the nDCG@10 drop from fp16 to int4."
- *Does not test TurboQuant or RaBitQ*: **TRUE.** Both are cited only in related work and appear in no experiment. A plain random rotation is tested, but not as TurboQuant or RaBitQ.
- *No centering*: **PARTLY.** There is no stand-alone mean-centering step. However, whitening and PCA are tested and anisotropy is analysed explicitly. On Legal QA, "whitening before int4 reduces anisotropy from 0.34 to 0.27 and improves nDCG@10 from 0.332 to 0.351". Avoid saying "they ignore anisotropy".
- *No per-dimension bit allocation*: **TRUE.** Bits are uniform per coordinate. "Segmented bit allocation" appears only in the related-work survey.
- *No per-query predictor*: **TRUE.** The laws are fitted to configuration-level means. Per-query score margins and top-10 inversion rates are reported only as descriptive diagnostics (Table 5).
- *No two-stage rescoring*: **TRUE.** No rescoring or reranking stage appears anywhere. Note, though, that scoring is asymmetric (fp16 queries).

### `herman2026closedforms`: Closed Forms and Synthetic Twins (arXiv 2609.00364)

**What it does.** It predicts the recall of approximate indexes from label-free statistics of the raw embeddings, using an instrument matched to each index family:
- closed-form moment statistics for the fixed-grid quantizers (PQ, MUVERA FDE);
- simulation on a cluster-matched "synthetic twin" corpus for partition indexes (IVF);
- size-extrapolated, lightly calibrated twins for graph indexes (HNSW).

Predictions land within 0.03 of measured recall on an unseen 1M-document corpus. The paper also gives a fidelity/efficiency calculus for corrective transforms (rotation, OPQ, centering, whitening). It finds that centering *harms* encoders with low mean cosine similarity in the FDE setting.

**Claims:**
- *Predicts HNSW, IVF, PQ and FDE recall from embedding statistics (closed forms + synthetic twins)*: **TRUE.** See the abstract and Sect. 3.6. Faiss OPQ is also measured.
- *17 encoders*: **TRUE.** Sect. 3.6 and App. B: "17 dense and 4 late-interaction encoders". The dense roster is BGE s/b/l, E5 s/b/l, MiniLM L6/L12, MPNet, GTE b/l, GTE-ModernBERT, Nomic v1.5, MXBAI-large, Arctic m/l, UAE-Large, GIST. The corpora are MS MARCO shards plus SciFact, NFCorpus, SciDocs and ArguAna, with a 1M-document HotpotQA scale test.
- *Explicitly excludes scalar and binary quantization (Section 9)*: **TRUE.** Section 9, "Limitations": "Scalar/binary quantization is not analyzed here; its designated statistics (variance balance, kurtosis) are recorded but unused." The statistics table in Sect. 3 also marks "scalar/binary quantization (recorded; not analyzed in this paper)".

### `li2026residual`: Relevance-Guided Residual Calibration (arXiv 2610.37707)

**What it does.** RRC is a closed-form method that refines the per-direction weights of a spectral compressor (PCA, Whitening or SpecTemp) using relevance judgements:
1. It estimates margin-based weights from positive-vs-negative score contributions along each retained direction.
2. It keeps the directions with positive weight.
3. It adds the residual over a fitted power-law trend to the compressor's log-weights.

Experiments use 3 encoders and 9 datasets (a BEIR group plus BRIGHT). SpecTemp + RRC is best at every target dimension, with +2.34 nDCG@10 over SpecTemp on BRIGHT at 768 dimensions. The gains persist under scalar quantization and PQ.

**Claim:**
- *Spectral (dimension-reduction) compression calibrated with relevance judgements*: **TRUE**, with two nuances.
  - It is supervised: it needs qrels.
  - It reweights directions and also selects which ones to keep. It also reports SQ and PQ on top of the projection.

### `hakari2026`: HAKARI-Bench (arXiv 2606.22778)

**What it does.** A lightweight benchmark that rebuilds existing retrieval suites into small "Nano-sets": 35 benchmarks, 551 tasks, 43 languages. It evaluates 55 models across BM25, dense, sparse, late-interaction and reranker families, plus efficiency variants (Matryoshka truncation, int8/binary quantization, float rescoring). Its overall ranking reproduces MTEB retrieval v2, MMTEB v2 and BEIR at Spearman > 0.97.

**Quantizers used.** int8 is per-dimension affine quantization calibrated on corpus-side min/max. Binary is the sign bit. Rescoring re-ranks the quantized top-100 with the float embeddings.

**Claim:**
- *Binary and int8 on 33 models: −6.5 / −1.95 nDCG; with top-100 rescoring −0.93 / −0.09*: **TRUE.** §5.3: "int8, binary, and their rescore variants are complete over 33 dense models × 551 tasks … binary is −6.50 points, int8 −1.95, binary_rescore −0.93, and int8_rescore −0.09". Units are nDCG@10 × 100, averaged over all models, as the delta vs. the float base. The 33 are the dense subset of the 55 models.

### `revisiting2026`: Revisiting RaBitQ and TurboQuant (arXiv 2604.19528; VecDB 2026)

**What it does.** A technical note that compares RaBitQ and TurboQuant under one symmetric, reproducible setup. It covers method, theoretical guarantees (RaBitQ's asymptotically optimal bound vs. TurboQuant's variance-only guarantee) and experiments (inner-product estimation, ANN search, KV cache). It also reports that several runtime and recall numbers in the TurboQuant paper could not be reproduced from the released code.

**Conflict of interest.** The authors are the RaBitQ authors (Gao, Long et al.). Mention this if you rely on the result.

**Claim:**
- *TurboQuant does not consistently improve over RaBitQ*: **TRUE, and the paper says more.** Abstract: "TurboQuant performs worse than RaBitQ in most tested settings". Conclusion: "TurboQuant offers no clear and consistent advantage over RaBitQ … RaBitQ consistently achieves higher recall than both TurboQuant variants across all datasets and bit widths". For KV cache, RaBitQ is better at 2.5 bits and comparable at 3.5 bits.

### `topk2026limits`: What Limits Does Quantization Place on Dense Top-k Retrieval? (arXiv 2606.11780)

**What it does.** A theory paper on when every k-subset of N documents can be returned as the exact top-k of some query. With infinite precision, d = O(k) suffices independently of N. With finite precision the picture changes:
- Theorem 1 (finite alphabet of 2^{Bd} points): perfect top-k retrieval needs Bd = Ω(k ln N).
- Theorem 2 (ℓ2-normalized B-bit uniform scalar quantization): a tighter bound on the necessary dimension; a precision threshold B* = O(ln ln N) below which no dimension suffices; and a ceiling on d above which top-k retrieval becomes impossible again.

**Claim:**
- *Impossibility bounds of the form Bd = Ω(k ln N)*: **TRUE.** See the abstract and Theorem 1 ("Finite-alphabet impossibility"). Nuance: this is a worst-case expressivity condition (*all* k-subsets realizable). It is not a bound on average nDCG.

### `ptq2026embedders`: Where Post-Training Quantization Breaks Text Embedders (arXiv 2609.16391)

**What it does.** It quantizes the *weights* of five embedder checkpoints from four architecture families (weight-only PTQ). The grid covers bit widths and group sizes, and isolates the embedding, attention and feed-forward blocks. The common LLM-PTQ heuristics do not transfer:
- the embedding table is never the dominant protection priority;
- module sensitivity orderings are family-dependent at INT3;
- at INT2, similar reconstruction error comes with 1.3–65.9 % retention.

A distilled 109M INT3 student beats extreme PTQ of its 0.6B teacher, but only on the task it was distilled for.

**Relevance.** This is model compression, not embedding-vector compression. Cite it only as adjacent work. Do not list it as a vector-quantization baseline.

### `spendbits2026`: Spend Bits Where Queries Look (arXiv 2608.04074)

**What it does.** It treats KV-cache quantization in LLMs as transform coding, where distortion is the error in attention products. From calibration statistics it derives closed-form optimal key and value transforms. The key transform is not orthogonal and satisfies a generalized Parseval relation, so MSE-optimal vector quantizers apply in the transform domain. Equal-volume coefficient groupings let fixed-size codebooks reach the variable-rate optimum. The method is called NOVA-KV.

**Relevance.** The paper explicitly argues that random and Hadamard rotations "equalize variances across entries rather than compacting energy". That is the same transform-coding argument as your KLT / reverse water-filling framing, in a different domain (KV cache, not retrieval embeddings).

### `eden2026turboquant`: A Note on TurboQuant and the Earlier DRIVE/EDEN Line of Work (arXiv 2604.18555)

**What it does.** It argues that:
- TurboQuant_mse is a special case of EDEN (NeurIPS 2021 / ICML 2022) with the scale fixed at S = 1, which is generally suboptimal;
- TurboQuant_prod (a biased (b−1)-bit EDEN step plus a 1-bit QJL residual) is dominated by unbiased b-bit EDEN;
- parts of TurboQuant's analysis mirror EDEN's: random rotation, shifted Beta distribution, Lloyd-Max, randomized Hadamard.

In its experiments, EDEN beats TurboQuant in every setup tried, often by more than a bit; for example, 2-bit EDEN beats 3-bit TurboQuant_prod.

**Conflict of interest.** The authors are the DRIVE/EDEN authors.

### `hier2026mrlquant`: Balancing Hierarchical Representation and Quantization (Information Sciences 763, 2027; arXiv 2611.06859)

**What it does.** An empirical benchmark on 38 MTEB tasks with 4 embedding models. It crosses 1D and 2D hierarchical (Matryoshka-style) truncation with fp32, int8 and binary: 168 configurations per task, tested with Friedman/Nemenyi.

**Findings:**
- int8 is statistically indistinguishable from fp32 for pair classification and reranking, and costs at most 1.5 pp overall.
- Binary is significantly worse in every category.
- 8× dimension reduction plus int8 gives 32× smaller storage at 94.4 % of baseline effectiveness.
- Retrieval degrades fastest of all task categories.

### `binaryhetero2026`: Covariance Structure and Coordinate Heterogeneity Govern Binary Quantization of Contrastive Embeddings (arXiv 2605.17524)

**What it does.** It links the Gaussian structure of InfoNCE-trained embeddings to binary-quantization quality:
- The full covariance determines ranking fidelity; off-diagonal terms carry 30–50 % of the signal.
- Coordinate heterogeneity (non-uniform per-coordinate variances) governs two things: how much a second, "magnitude" bit adds, and whether random rotation helps or hurts. Rotation destroys the heterogeneity one paradigm exploits and creates the isotropy the other needs.

It gives approximate fidelity formulas and a phenomenological scaling law, tested on 18 datasets and 9 embedding families.

**Relevance.** This is the closest prior art to "geometry before quantizers" for the binary case. Position your contribution against it explicitly.

### `meanbias2025`: Correcting Mean Bias in Text Embeddings (arXiv 2511.11041; CTB@ICML 2026)

**What it does.** It shows that sentence embeddings decompose as e = ẽ + μ, with a mean μ that is nearly identical across sentences. It compares subtracting μ (R1) with projecting off the mean direction (R2); a first-order error analysis shows R2 cancels the parallel component of the mean-estimation error.

**Findings.** On MMTEB with 38 models, R2 gives consistent classification gains (29 of 38 models with t > 2, zero losses), and ‖μ‖ predicts which models gain most. Mild single-direction removal helps, but full PCA whitening hurts every model tested. R2 and All-but-the-Top at depth 1 agree within 0.18 pp.

**Relevance.** Directly relevant to the mean-vector / anisotropy part of your geometry analysis.

---

## 3. Follow-ups (requested after the first pass)

### 3.1 `guo2020scann` (ScaNN)

Verified on PMLR (https://proceedings.mlr.press/v119/guo20h.html). Status: `verified`; details are in the table in section 1.

### 3.2 TurboQuant: bias of the MSE variant and the constant factor

**Source.** These quotes come from arXiv 2504.19874v1 (https://arxiv.org/pdf/2504.19874v1), the only arXiv version. OpenReview blocks automated access, so I could not read the ICLR 2026 camera-ready (https://openreview.net/forum?id=tO3ASKZlok). If you cite exact wording or numbering from the ICLR version, check it against that PDF.

#### (a) The 2/π multiplicative bias at b = 1: present

The bias is derived in prose in **Section 3.2, "Inner-product Optimal TurboQuant"**. It is not a numbered lemma or theorem; the derivation relies on Lemma 4, the QJL performance guarantee.

> "For important applications like nearest neighbor search, having an unbiased inner product estimator is essential. However, TurboQuant_mse presented in Section 3.1 does not provide unbiased inner product estimates with query vectors. To illustrate this, consider the case with a bit-width of b = 1. In this scenario, the optimal codebooks that solve the optimization problem in Eq. (4), for sufficiently large d, are {±√(2/(πd))}. This implies that the quantization map for TurboQuant_mse is Q_mse(x) = sign(Π·x) for any x ∈ ℝ^d, and the dequantization map is Q_mse^{-1}(z) = √(2/(πd))·Π^⊤·z for any z ∈ {−1,+1}^d. Therefore, for large enough d, according to Lemma 4, we have E[⟨y, Q_mse^{-1}(Q_mse(x))⟩] = (2/π)·⟨y, x⟩, which has a multiplicative bias of 2/π. This bias diminishes with increasing bit-widths b, as we empirically demonstrate in Section 4.1."

The next paragraph motivates TurboQuant_prod: "To address this bias, we propose a solution that combines TurboQuant_mse with an instance of QJL […] Specifically, let Q_mse be the quantization map corresponding to TurboQuant_mse with a bit-width of b − 1."

The same point appears in two other places:
- Section 1.3: "We show that the MSE optimized quantizers are biased for inner product estimation and thus a different VQ scheme is needed to get an unbiased inner product quantizer."
- Section 2.2: "MSE-optimal quantizers do not necessarily provide unbiased inner product estimates, particularly exhibiting significant bias at lower bit-widths."

#### (b) Constant factor relative to the information-theoretic lower bound: present, factor √3·π/2 ≈ 2.7 (≈ 1.45 at b = 1)

The main statement is in **Section 1.3, "Overview of Techniques and Contributions"**, in the "Lower Bound" paragraph that follows the statement of Theorem 3:

> "As demonstrated by our lower bounds, TurboQuant's MSE distortion is provably within a factor of at most √3π/2 ≈ 2.7 of the information-theoretical lower bound. Notably, for smaller bit-widths, this factor significantly decreases. For instance, at a bit-width of b = 1 TurboQuant achieves a distortion that is only a factor of approximately 1.45 away from the optimal which is also confirmed by our experimental results, indicating its efficiency in low-bit-width scenarios."

The abstract says the same: "We also provide a formal proof of the information-theoretic lower bounds on best achievable distortion rate by any vector quantizer, demonstrating that TurboQuant closely matches these bounds, differing only by a small constant (≈2.7) factor."

Where the factor comes from:
- Theorem 1 (performance guarantee: TurboQuant_mse) gives D_mse ≤ (√3·π/2)·4^{−b}.
- Theorem 3, the lower bound built on Shannon's lower bound (Lemmas 2–3) and Yao's minimax principle, gives D_mse(Q) ≥ 4^{−b} for any randomized quantizer.
- Their ratio is √3·π/2 ≈ 2.72; the radical covers only the 3. At b = 1 the refined bound D_mse ≈ 0.36 against the lower bound 1/4 gives the ≈ 1.45 factor.

**Scope caveat for the manuscript.** The bound is worst case over unit-norm inputs, under a *data-oblivious* random rotation. It is not a statement about anisotropic, non-centered embedding distributions.

### 3.3 A verified source for the anisotropy of *sentence* embeddings: `li2020bertflow` says it explicitly, so no `sentaniso` key is needed

`li2020bertflow` (Li et al., EMNLP 2020) states it explicitly in the abstract (https://aclanthology.org/2020.emnlp-main.733/, https://arxiv.org/abs/2011.05864):

> "We find that BERT always induces a non-smooth anisotropic semantic space of sentences, which harms its performance of semantic similarity. To address this issue, we propose to transform the anisotropic sentence embedding distribution to a smooth and isotropic Gaussian distribution through normalizing flows […]"

Two caveats on scope:
- **Model.** "Sentence embeddings" here means *pre-trained, not fine-tuned* BERT. Section 1 defines them as "average of context embeddings from last layers".
- **Evidence.** The supporting analysis in Section 2.2 ("Anisotropic Embedding Space Induces Poor Semantic Similarity") is carried out mainly on word embeddings. The paper hypothesizes that sentence embeddings "may suffer from similar issues".

`su2021whitening` only attributes the finding to earlier work:

> "Previous work has shown that the anisotropy problem is an critical bottleneck for BERT-based sentence representation which hinders the model to fully utilize the underlying semantic features." (abstract)

It is therefore a secondary statement, not original evidence.

**For contrastively trained sentence embedders** (the kind used in this study), the closest primary evidence already in the .bib is `meanbias2025`:

> "We find that current sentence-embedding models produce outputs with a consistent bias: every embedding e decomposes as ẽ + μ, where the mean μ is near-identical across all sentences." (abstract; 38 models on MMTEB)

**Suggestion.** Cite `li2020bertflow` for "sentence embeddings are anisotropic" in general. Add `meanbias2025` when the claim concerns modern trained embedders.
