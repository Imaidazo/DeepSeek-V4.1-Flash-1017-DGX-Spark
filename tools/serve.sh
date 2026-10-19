#!/usr/bin/env bash
# Start ds4-server on the joined base GGUF with the 1017 Engram tables read in place and, unless VISION=off, the
# vision sidecar. MTP picks the embedded three-tower drafter mode. Extra arguments are passed on to ds4-server.
set -euo pipefail

vision=()
[[ ${VISION:-on} != off ]] && vision=(--vision-gguf /models/DeepSeek-V4.1-Flash.vision.gguf)

# The context is the model's own 1,048,576 tokens; the engine refuses --ctx for V4.1, and serves one sequence.
exec /opt/ds4/ds4-server --cuda \
  -m /models/DeepSeek-V4.1-Flash-vq8sh14-q4k-mtpnative.gguf \
  --engram-dir /models/deepseek-engram \
  "${vision[@]}" \
  --mem-budget-mb "${MEM_BUDGET_MB:-110000}" \
  --mtp-mode "${MTP:-auto}" \
  --model-id "${SERVED_NAME:-deepseek-v4.1-flash-1017}" \
  --host "${HOST:-0.0.0.0}" --port "${PORT:-8888}" \
  --no-update-check \
  "$@"
