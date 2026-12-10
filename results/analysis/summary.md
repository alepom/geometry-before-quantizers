# Analisi intermedia

*Generato da `python -m geoq.analysis`. Righe: 5191; dataset: arguana (18 modelli), esci-us (16 modelli), fiqa (18 modelli), nfcorpus (18 modelli), quora (17 modelli), scidocs (18 modelli), scifact (18 modelli), trec-covid (14 modelli).*

## T1. Il modello conta più del compressore

- A parità di bit per dimensione, il **modello** spiega in mediana il **97%** della varianza di nDCG@10, il **metodo** il **1%** (interazione 2%).
- In punti di nDCG@10: a metodo fisso i modelli distano in mediana 0,242, a modello fisso i metodi 0,012.
- Tra i soli metodi che rispettano la geometria (tq-c, klt-doc, rabitq) la quota del metodo ha mediana 0,2% (massimo 5,5%).
- In 130 casi su 137 un altro modello compresso eguaglia il nDCG@10 di un modello in float32; la memoria in meno ha mediana **64×** (massimo 256×).
  - arguana: GTE-ModernBERT `klt_b0.5_weighting-mse` (48 B, nDCG 0,691) ≥ OpenAI-3-large in float32 (12288 B, 0,578).
  - scidocs: MiniLM-L6 `klt_b0.5_weighting-mse` (24 B, nDCG 0,176) ≥ BGE-M3 in float32 (4096 B, 0,164).
  - scidocs: MPNet `opq_b1` (96 B, nDCG 0,233) ≥ OpenAI-3-large in float32 (12288 B, 0,231).

## T2. Le differenze tra quantizzatori dipendono dalla geometria

- TurboQuant a 1 bit: la centratura guadagna in mediana 0,012 di recall@10 (massimo 0,091); correlazione con ‖μ‖: ρ = 0,14.
- TurboQuant a 2 bit: la centratura guadagna in mediana 0,047 di recall@10 (massimo 0,282); correlazione con ‖μ‖: ρ = 0,92.
- TurboQuant a 4 bit: la centratura guadagna in mediana 0,026 di recall@10 (massimo 0,218); correlazione con ‖μ‖: ρ = 0,91.
- 1 bit: escursione mediana di recall@10 tra tutti i metodi 0,206, tra quelli che rispettano la geometria 0,114.
- 2 bit: escursione mediana di recall@10 tra tutti i metodi 0,125, tra quelli che rispettano la geometria 0,086.
- 4 bit: escursione mediana di recall@10 tra tutti i metodi 0,049, tra quelli che rispettano la geometria 0,022.

## T3. La tassa della geometria si calcola in bit

- KLT (doc) contro TurboQuant centrato: risparmio osservato mediano 1,10 bit/dim, previsto 1,63; errore medio assoluto 0,63, correlazione 0,37 (n = 474; 73 casi fuori dall'intervallo misurato).
- KLT (mse) contro TurboQuant centrato: risparmio osservato mediano 0,80 bit/dim, previsto 1,07; errore medio assoluto 0,44, correlazione 0,48 (n = 468; 79 casi fuori dall'intervallo misurato).
- KLT (query) contro TurboQuant centrato: risparmio osservato mediano 1,14 bit/dim, previsto 1,53; errore medio assoluto 0,51, correlazione 0,37 (n = 474; 73 casi fuori dall'intervallo misurato).

## T4. La recall compressa si prevede senza comprimere

| famiglia | n | bias | errore medio ass. | errore max | Pearson | errore medio ass. due stadi (k=100) |
|---|---|---|---|---|---|---|
| sq | 274 | -0,000 | 0,002 | 0,031 | 1,00 | 0,000 |
| tq-c | 819 | -0,001 | 0,004 | 0,063 | 1,00 | 0,000 |
| opq | 408 | 0,003 | 0,005 | 0,034 | 1,00 | 0,000 |
| pq | 409 | 0,004 | 0,006 | 0,075 | 1,00 | 0,001 |
| rabitq | 411 | -0,007 | 0,008 | 0,037 | 1,00 | 0,000 |
| tq | 547 | -0,006 | 0,009 | 0,097 | 1,00 | 0,001 |
| klt-mse | 547 | 0,007 | 0,011 | 0,112 | 0,99 | 0,002 |
| klt-doc | 547 | 0,006 | 0,011 | 0,109 | 0,99 | 0,003 |
| klt-query | 547 | 0,007 | 0,012 | 0,103 | 0,99 | 0,003 |
| bin-asym-c | 136 | -0,003 | 0,013 | 0,112 | 0,99 | 0,003 |
| bin-asym | 136 | -0,010 | 0,025 | 0,185 | 0,98 | 0,017 |
| bin-sym | 136 | -0,061 | 0,061 | 0,212 | 0,98 | 0,020 |
| bin-sym-c | 137 | -0,109 | 0,109 | 0,308 | 0,93 | 0,045 |

## Due stadi: quanti candidati riordinare (recall@10 ≥ 0,99)

| famiglia | 1 bit | 2 bit | 4 bit |
|---|---|---|---|
| bin-asym | 100 | — | — |
| bin-asym-c | 100 | — | — |
| bin-sym | 200 | — | — |
| bin-sym-c | 200 | — | — |
| klt-doc | 50 | 20 | 20 |
| klt-mse | 50 | 20 | 20 |
| klt-query | 50 | 20 | 20 |
| opq | 50 | 20 | 20 |
| pq | 100 | 50 | 20 |
| rabitq | 50 | 20 | 20 |
| sq | — | — | 20 |
| tq | 100 | 50 | 20 |
| tq-c | 100 | 50 | 20 |

Mediana tra modelli e dataset; i valori possibili sono 10, 20, 50, 100, 200, 500, 1000.

## Figure

- [fig_t1_memoria_qualita.png](fig_t1_memoria_qualita.png)
- [fig_t1_varianza.png](fig_t1_varianza.png)
- [fig_t2_centratura.png](fig_t2_centratura.png)
- [fig_t3_tassa.png](fig_t3_tassa.png)
- [fig_t4_predittore.png](fig_t4_predittore.png)
