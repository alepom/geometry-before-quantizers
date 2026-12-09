#!/usr/bin/env bash
# Passate non confermative mancanti (dopo l'analisi confermativa del 9 dicembre): stessi comandi di
# scripts/pipeline.sh (grid_pass), una coppia per processo, passate della coppia in ordine, 1 thread per processo.
#   bash run_rest.sh 6    # 6 coppie in parallelo
set -uo pipefail
cd /home/alepom/progetti/studio-embeddings
P=${1:-6}
PY=".venv/bin/python -I"
log() { echo "[$(date '+%F %T')] $*" | tee -a logs/pipeline.log; }
export -f log
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

one_pair() {
  local d=$1 m=$2 dir="results/runs/$1/$2"
  mkdir -p "$dir"
  for p in quick full opq; do
    [ -f "$dir/.pass_$p" ] || [ -f "$dir/.pass_$p.failed" ] && continue
    case $p in
      quick) args="--grid quick" ;;
      full)  args="--grid methods --skip opq" ;;
      opq)   args="--grid methods --only opq" ;;
    esac
    local t0=$(date +%s)
    log "griglia [$p] $d × $m (non confermativa, 1 thread)"
    if .venv/bin/python -I -m geoq.run --datasets "$d" --models "$m" $args 2>&1 | grep -v "WARNING clustering" >> logs/run.log; then
      touch "$dir/.pass_$p"
      log "fatto [$p] $d × $m in $(( ($(date +%s) - t0) / 60 )) min (non confermativa)"
    else
      log "ERRORE griglia [$p] $d × $m (non confermativa)"
      touch "$dir/.pass_$p.failed"
    fi
  done
}
export -f one_pair

MODELS="all-minilm-l6-v2 all-mpnet-base-v2 bge-base-en-v1.5 bge-m3 e5-base-v2 embeddinggemma-300m gemini-embedding-001
granite-embedding-278m-multilingual gte-modernbert-base multilingual-e5-base multilingual-e5-large-instruct
mxbai-embed-large-v1 nomic-embed-text-v1.5 openai-3-large openai-3-large-1536 openai-3-small qwen3-embedding-0.6b
snowflake-arctic-embed-m-v2.0"
{
  for d in scifact nfcorpus arguana; do for m in $MODELS; do echo "$d $m"; done; done
  echo "scidocs openai-3-large-1536"
  echo "fiqa openai-3-large-1536"
} | while read d m; do [ -f "cache/emb/$d/$m/corpus.npy" ] && echo "$d $m"; done \
  | xargs -P "$P" -L 1 bash -c 'one_pair "$0" "$1"'
log "passate non confermative completate (scifact, nfcorpus, arguana; scidocs e fiqa × openai-3-large-1536)"
