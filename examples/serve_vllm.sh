#!/usr/bin/env bash
# Launch an OpenAI-compatible server for MentX-MedGround-9B (same settings as the Model Card).
# Usage: bash examples/serve_vllm.sh [MODEL] [PORT] [extra vLLM args...]
set -euo pipefail

MODEL="${1:-MentX-MedAI/MentX-MedGround-9B}"
PORT="${2:-8000}"
shift $(( $# > 2 ? 2 : $# ))

vllm serve "$MODEL" \
  --host 127.0.0.1 --port "$PORT" \
  --served-model-name MentX-MedGround-9B \
  --max-model-len 40960 \
  --dtype bfloat16 \
  --generation-config vllm \
  "$@"
