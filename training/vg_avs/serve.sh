#!/usr/bin/env bash
# Serve the trained VG-AVS LoRA adapter with vLLM as model "vg-avs" on top of
# the frozen Qwen3.8-27B base. The selector reaches it at ESI_VGAVS_BASE_URL.
set -euo pipefail
: "${ESI_VGAVS_SERVE_VENV:?Set ESI_VGAVS_SERVE_VENV to the separate vLLM environment}"
: "${ESI_VGAVS_MODEL_PATH:?Set ESI_VGAVS_MODEL_PATH to the provisioned Qwen weights}"
: "${ESI_VGAVS_ADAPTER:?Set ESI_VGAVS_ADAPTER to best_adapter}"
: "${ESI_VGAVS_PORT:?Set ESI_VGAVS_PORT to the listening port}"
# Tensor parallelism defaults to 1 (ESI_VGAVS_TP). Allocate devices with
# CUDA_VISIBLE_DEVICES.
exec "$ESI_VGAVS_SERVE_VENV/bin/vllm" serve "$ESI_VGAVS_MODEL_PATH" \
    --host "${ESI_VGAVS_BIND:-127.0.0.1}" --port "$ESI_VGAVS_PORT" \
    --served-model-name qwen3.8-27b --dtype bfloat16 \
    --tensor-parallel-size "${ESI_VGAVS_TP:-1}" \
    --gpu-memory-utilization "${ESI_VGAVS_GPU_MEMORY:-0.85}" \
    --max-model-len "${ESI_VGAVS_MAX_MODEL_LEN:-8192}" \
    --max-num-seqs "${ESI_VGAVS_MAX_NUM_SEQS:-16}" \
    --limit-mm-per-prompt '{"image":1,"video":0}' \
    --mm-processor-kwargs '{"max_pixels":524288}' \
    --enable-lora --max-lora-rank "${ESI_VGAVS_LORA_RANK:-32}" \
    --lora-modules "${ESI_VGAVS_MODEL:-vg-avs}=$ESI_VGAVS_ADAPTER" "$@"
