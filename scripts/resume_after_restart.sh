#!/usr/bin/env bash
# Ripresa dopo un riavvio di WSL (DEVIATIONS.md, nota O1): controlla che il disco esterno ci sia, poi riavvia la coda
# degli embedding (GPU) e la griglia parallela (CPU). Nessuno dei due parte se il codice non è quello congelato.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python -I"
if [ ! -d cache/emb/quora ]; then
  echo "cache/emb non raggiungibile: il disco esterno è collegato e montato in /mnt/d?"; exit 1
fi
$PY scripts/freeze.py protocol-v1 --check || exit 1
pgrep -f "scripts/embed_queue.py" >/dev/null || setsid nohup $PY scripts/embed_queue.py > logs/embed_queue.out 2>&1 < /dev/null &
pgrep -f "scripts/parallel_grid.py" >/dev/null || setsid nohup $PY scripts/parallel_grid.py --workers 21 > logs/grid_parallel.out 2>&1 < /dev/null &
sleep 5
echo "avviati: embedding e griglia"; tail -3 logs/pipeline.log
