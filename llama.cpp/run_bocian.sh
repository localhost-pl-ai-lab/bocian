#!/bin/sh
# Bocian S 1.02 GGUF on stock llama.cpp (no patch needed; build from c873d17 or newer).
# usage: ./run_bocian.sh [first-part.gguf]   API: http://127.0.0.1:18080/v1 (OpenAI-compatible)
# The model comes in two parts; llama.cpp loads part 2 (per-layer embeddings, PLE) automatically.
# Thinking: on by default (reasoning effort high). Per request: "chat_template_kwargs": {"reasoning_effort": "low"|"high"|"xhigh"|"off"}
# Faster replies: "reasoning_effort": "low" per request, or no thinking by default: BOCIAN_THINK=off ./run_bocian.sh
# Speculative decoding with the built-in MTP head (2 draft tokens): on by default; BOCIAN_SPEC=off ./run_bocian.sh turns it off.
# Memory on 24 GB Macs: prompt cache in RAM capped at 1 GB (default 8 GB pushes the Mac into swap)
# and a single slot (-np 1; the default 4 slots take ~1.4 GB more GPU memory and hit Metal out-of-memory in long runs).
M=${1:-Bocian-S-1.02-IQ3_S-MTP-00001-of-00002.gguf}
LLAMA=${LLAMA:-./llama.cpp/build/bin}
EXTRA=""
[ "${BOCIAN_THINK:-on}" = "off" ] && EXTRA="$EXTRA --reasoning off"
[ "${BOCIAN_SPEC:-on}" = "on" ] && EXTRA="$EXTRA --spec-type draft-mtp --spec-draft-n-max 2"
[ -n "$TEMPLATE" ] && EXTRA="$EXTRA --chat-template-file $TEMPLATE"
exec "$LLAMA/llama-server" -m "$M" \
    -ngl 99 -fa on -c 32768 --jinja $EXTRA \
    --cache-ram 1024 -np 1 --temp 0.6 --min-p 0.1 --top-k 0 --top-p 1.0 \
    --host 127.0.0.1 --port 18080
