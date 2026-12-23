#!/usr/bin/env bash
# Convert the merged model to GGUF and quantize it.
#   LLAMA_CPP=<llama.cpp checkout with llama-quantize built> scripts/to_gguf.sh <merged dir> <out dir>
set -euo pipefail

merged=$1
out=$2
: "${LLAMA_CPP:?set LLAMA_CPP to a llama.cpp checkout}"
quantize=${LLAMA_QUANTIZE:-$LLAMA_CPP/build/bin/llama-quantize}

mkdir -p "$out"
"${PYTHON:-python}" "$LLAMA_CPP/convert_hf_to_gguf.py" "$merged" --outtype f16 --outfile "$out/model-f16.gguf"
"$quantize" "$out/model-f16.gguf" "$out/model-q4_k_m.gguf" Q4_K_M
cp "$merged/served_prompt.json" "$out/"
echo "wrote $out/model-q4_k_m.gguf"
