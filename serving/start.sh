#!/bin/sh
# docker run -p 127.0.0.1:8000:8000 -v <model folder>:/model:ro ticket-triage
set -eu
if [ -f /model/model-q4_k_m.gguf ]; then
  /app/llama-server -m /model/model-q4_k_m.gguf --host 127.0.0.1 --port 8080 -c 4096 \
    --parallel 1 --cache-ram 0 &
else
  echo "no model in /model: the page will load, triage will be unavailable"
fi
exec /venv/bin/uvicorn ticket_triage.serve:app --host 0.0.0.0 --port 8000
