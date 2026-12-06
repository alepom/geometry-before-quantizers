#!/usr/bin/env bash
# Esecuzione lunga, riprendibile: ogni passo salta ciò che è già fatto.
#
# Tre processi in parallelo:
#   - embedding dei modelli open su GPU, dataset piccoli prima (i guasti dei modelli emergono subito);
#   - embedding dei modelli API (solo se API_MODELS è impostata: è il consenso alla spesa);
#   - griglia su CPU, appena un embedding è pronto.
# Tre passate della griglia, così i risultati utili arrivano presto:
#   quick (tutte le coppie) → completa senza OPQ → solo OPQ (molto lento in FAISS).
#
#   setsid nohup bash scripts/pipeline.sh > logs/pipeline.out 2>&1 < /dev/null &
#   DATASETS="scifact nfcorpus" MODELS="e5-base-v2" bash scripts/pipeline.sh
#   API_MODELS="openai-3-small gemini-embedding-001" API_DATASETS="scifact fiqa" bash scripts/pipeline.sh
# Avanzamento: tail -f logs/pipeline.log · python -m geoq.embed status (non logs/run.log: protocollo v1)
# Stima dei costi API: python -m geoq.embed estimate --models openai-3-large --datasets scifact
#
# Un modello non disponibile (chiave API assente, licenza Hugging Face non accettata, modello di
# partenza mancante) viene saltato senza marker .failed: basta rilanciare quando è disponibile.
# Non modificare questo file mentre la pipeline gira: bash lo legge man mano.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python -I"
DATASETS="${DATASETS:-scifact nfcorpus arguana scidocs fiqa trec-covid esci-us quora}"
# modelli open, inclusi i gated (check_available li salta se l'accesso non è concesso)
MODELS="${MODELS:-$($PY -c "from geoq import config; print(' '.join(k for k, v in config.models().items() if v['provider'] == 'st'))")}"
API_MODELS="${API_MODELS:-}"
API_DATASETS="${API_DATASETS:-$DATASETS}"
mkdir -p logs
echo $$ > logs/pipeline.pid
log() { echo "[$(date '+%F %T')] $*" | tee -a logs/pipeline.log; }

log "avvio: dataset=[$DATASETS] modelli=[$MODELS] api=[$API_MODELS] dataset api=[$API_DATASETS]"
$PY -m geoq.data prepare $DATASETS >> logs/data.log 2>&1 || log "ERRORE preparazione dataset (vedi logs/data.log)"

embed_loop() {  # $1 = flag di fine, $2 = dataset, $3 = modelli, poi argomenti per geoq.embed
  local flag=$1 dsets=$2 models=$3; shift 3
  for d in $dsets; do
    for m in $models; do
      [ -f "cache/emb/$d/$m/corpus.npy" ] && continue
      [ -f "cache/emb/$d/$m/.failed" ] && continue
      log "embedding $m / $d"
      $PY -m geoq.embed run --models "$m" --datasets "$d" "$@" >> logs/embed.log 2>&1
      case $? in
        0) ;;
        3) log "saltato $m / $d: non disponibile ora (vedi logs/embed.log)" ;;
        *) log "ERRORE embedding $m / $d (vedi logs/embed.log)"
           mkdir -p "cache/emb/$d/$m" && touch "cache/emb/$d/$m/.failed" ;;
      esac
    done
  done
  touch "$flag"
  log "embedding completati ($flag)"
}

grid_pass() {  # $1 = nome della passata, poi argomenti per geoq.run
  local name=$1; shift
  log "passata griglia: $name"
  while true; do
    local did=0
    for d in $DATASETS; do
      for m in $MODELS $API_MODELS; do
        [ -f "cache/emb/$d/$m/corpus.npy" ] || continue
        local dir="results/runs/$d/$m"
        [ -f "$dir/.pass_$name" ] || [ -f "$dir/.pass_$name.failed" ] && continue
        mkdir -p "$dir"
        log "griglia [$name] $d × $m"
        if $PY -m geoq.run --datasets "$d" --models "$m" "$@" 2>&1 | grep -v "WARNING clustering" >> logs/run.log; then
          touch "$dir/.pass_$name"
        else
          log "ERRORE griglia [$name] $d × $m (vedi logs/run.log)"
          touch "$dir/.pass_$name.failed"
        fi
        did=1
      done
    done
    if [ $did -eq 0 ]; then
      [ -f logs/.embed_done ] && [ -f logs/.embed_api_done ] && break
      sleep 120
    fi
  done
}

rm -f logs/.embed_done logs/.embed_api_done
embed_loop logs/.embed_done "$DATASETS" "$MODELS" &
EMB_PID=$!
if [ -n "$API_MODELS" ]; then
  embed_loop logs/.embed_api_done "$API_DATASETS" "$API_MODELS" --yes &
  API_PID=$!
else
  touch logs/.embed_api_done
  API_PID=
fi
grid_pass quick --grid quick
grid_pass full --grid methods --skip opq
grid_pass opq --grid methods --only opq
wait $EMB_PID ${API_PID:+$API_PID}
# protocollo v1: nessuna tabella riassuntiva qui; l'analisi confermativa si lancia a parte, una volta sola
log "pipeline completata: python -m geoq.confirm per l'analisi confermativa (protocol-v1.md)"
rm -f logs/pipeline.pid
