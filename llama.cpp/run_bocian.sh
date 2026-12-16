#!/bin/sh
# Bocian S 1.0 GGUF on llama.cpp built with nvfp4_act_sat.patch (see README).
# usage: ./run_bocian.sh [model.gguf] [ple.gguf]   API: http://127.0.0.1:18080/v1 (OpenAI-compatible)
M=${1:-Bocian-S-1.0-IQ3_S.gguf}
P=${2:-Bocian-S-1.0-ple-Q4_0.gguf}
LLAMA=${LLAMA:-./llama.cpp/build/bin}
exec "$LLAMA/llama-server" -m "$M" --ple "$P" \
    -ngl 99 -fa on -c 8192 --jinja \
    --temp 0.6 --min-p 0.1 --top-k 0 --top-p 1.0 \
    --host 127.0.0.1 --port 18080
