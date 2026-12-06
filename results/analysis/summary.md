# Analisi intermedia

*Generato da `python -m geoq.analysis`. Righe: 949; dataset: arguana (14 modelli), esci-us (1 modelli), nfcorpus (13 modelli), scifact (14 modelli).*

## T1. Il modello conta più del compressore

- A parità di bit per dimensione, il **modello** spiega in mediana il **97%** della varianza di nDCG@10, il **metodo** il **2%** (interazione 2%).
- In punti di nDCG@10: a metodo fisso i modelli distano in mediana 0,123, a modello fisso i metodi 0,015.
- Tra i soli metodi che rispettano la geometria (tq-c, klt-doc, rabitq) la quota del metodo ha mediana 0,2% (massimo 6,5%).
- In 38 casi su 42 un altro modello compresso eguaglia il nDCG@10 di un modello in float32; la memoria in meno ha mediana **32×** (massimo 64×).
  - arguana: MiniLM-L6 `klt_b1_weighting-mse` (48 B, nDCG 0,472) ≥ MPNet in float32 (3072 B, 0,465).
  - arguana: MiniLM-L6 `klt_b1_weighting-mse` (48 B, nDCG 0,472) ≥ e5-base in float32 (3072 B, 0,446).
  - scifact: GTE-ModernBERT `klt_b1_weighting-query` (96 B, nDCG 0,753) ≥ OpenAI-3-small in float32 (6144 B, 0,732).

## T2. Le differenze tra quantizzatori dipendono dalla geometria

- TurboQuant a 1 bit: la centratura guadagna in mediana 0,027 di recall@10 (massimo 0,091); correlazione con ‖μ‖: ρ = 0,47.
- TurboQuant a 2 bit: la centratura guadagna in mediana 0,054 di recall@10 (massimo 0,243); correlazione con ‖μ‖: ρ = 0,96.
- TurboQuant a 4 bit: la centratura guadagna in mediana 0,028 di recall@10 (massimo 0,173); correlazione con ‖μ‖: ρ = 0,95.
- 1 bit: escursione mediana di recall@10 tra tutti i metodi 0,246, tra quelli che rispettano la geometria 0,134.
- 2 bit: escursione mediana di recall@10 tra tutti i metodi 0,151, tra quelli che rispettano la geometria 0,093.
- 4 bit: escursione mediana di recall@10 tra tutti i metodi 0,054, tra quelli che rispettano la geometria 0,026.

## T3. La tassa della geometria si calcola in bit

- KLT (doc) contro TurboQuant centrato: risparmio osservato mediano 1,38 bit/dim, previsto 1,56; errore medio assoluto 0,27, correlazione 0,73 (n = 76; 47 casi fuori dall'intervallo misurato).
- KLT (mse) contro TurboQuant centrato: risparmio osservato mediano 1,13 bit/dim, previsto 1,18; errore medio assoluto 0,19, correlazione 0,70 (n = 83; 40 casi fuori dall'intervallo misurato).
- KLT (query) contro TurboQuant centrato: risparmio osservato mediano 1,42 bit/dim, previsto 1,48; errore medio assoluto 0,13, correlazione 0,89 (n = 77; 46 casi fuori dall'intervallo misurato).

## T4. La recall compressa si prevede senza comprimere

| famiglia | n | bias | errore medio ass. | errore max | Pearson | errore medio ass. due stadi (k=100) |
|---|---|---|---|---|---|---|
| sq | 82 | -0,001 | 0,002 | 0,010 | 1,00 | 0,000 |
| pq | 41 | 0,003 | 0,004 | 0,017 | 0,99 | 0,000 |
| tq-c | 125 | -0,001 | 0,005 | 0,023 | 1,00 | 0,001 |
| klt-mse | 123 | 0,003 | 0,005 | 0,034 | 0,99 | 0,000 |
| klt-doc | 123 | 0,004 | 0,006 | 0,031 | 0,99 | 0,001 |
| klt-query | 123 | 0,004 | 0,006 | 0,025 | 1,00 | 0,000 |
| rabitq | 123 | -0,004 | 0,006 | 0,027 | 1,00 | 0,001 |
| tq | 125 | -0,007 | 0,008 | 0,048 | 1,00 | 0,001 |
| bin-sym-c | 42 | -0,107 | 0,107 | 0,231 | 0,96 | 0,051 |

## Due stadi: quanti candidati riordinare (recall@10 ≥ 0,99)

| famiglia | 1 bit | 2 bit | 4 bit |
|---|---|---|---|
| bin-sym-c | 200 | — | — |
| klt-doc | 50 | 20 | 20 |
| klt-mse | 50 | 20 | 20 |
| klt-query | 50 | 20 | 20 |
| pq | — | 20 | — |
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
