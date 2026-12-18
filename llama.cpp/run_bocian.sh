#!/bin/sh
# Bocian S 1.01 GGUF on llama.cpp built with nvfp4_act_sat.patch (see README).
# usage: ./run_bocian.sh [model.gguf] [ple.gguf]   API: http://127.0.0.1:18080/v1 (OpenAI-compatible)
# Thinking: on by default (reasoning effort high). Per request: "chat_template_kwargs": {"reasoning_effort": "low"|"high"|"xhigh"|"off"}
# Faster replies: "reasoning_effort": "low" per request, or no thinking by default: BOCIAN_THINK=off ./run_bocian.sh (per-request reasoning_effort still works)
# Template: the one embedded in the GGUF; TEMPLATE=chat_template.jinja ./run_bocian.sh overrides it.
M=${1:-Bocian-S-1.01-IQ3_S.gguf}
P=${2:-Bocian-S-1.01-ple-Q4_0.gguf}
LLAMA=${LLAMA:-./llama.cpp/build/bin}
EXTRA=""
[ "${BOCIAN_THINK:-on}" = "off" ] && EXTRA="$EXTRA --reasoning off"
[ -n "$TEMPLATE" ] && EXTRA="$EXTRA --chat-template-file $TEMPLATE"
exec "$LLAMA/llama-server" -m "$M" --ple "$P" \
    -ngl 99 -fa on -c 32768 --jinja $EXTRA \
    --temp 0.6 --min-p 0.1 --top-k 0 --top-p 1.0 \
    --host 127.0.0.1 --port 18080
