#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$REPO_ROOT"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
BATCH_SIZE="${BATCH_SIZE:-16}"
MODALITIES=(${MODALITIES:-image video visdoc audio text tool gui memory})
DATA_BASEDIR="${DATA_BASEDIR:-data/MMEB-V3}"
OUTPUT_BASEDIR="${OUTPUT_BASEDIR:-exps/vlm2vec}"
JINA_TASK="${JINA_TASK:-retrieval}"
AUDIO_MAX_SECONDS="${AUDIO_MAX_SECONDS:-30}"

MODELS=(${MODELS:-jinaai/jina-embeddings-v5.1-omni-nano jinaai/jina-embeddings-v5.1-omni-small})

for MODEL_NAME in "${MODELS[@]}"; do
  SHORT_NAME="$(basename "$MODEL_NAME")"
  BASE_OUTPUT_PATH="$OUTPUT_BASEDIR/${SHORT_NAME}-${JINA_TASK}"
  mkdir -p "$BASE_OUTPUT_PATH"

  for MODALITY in "${MODALITIES[@]}"; do
    DATA_CONFIG_PATH="experiments/public/eval/$MODALITY.yaml"
    OUTPUT_PATH="$BASE_OUTPUT_PATH/$MODALITY/"
    mkdir -p "$OUTPUT_PATH"

    EXTRA_DATA_ARGS=""
    if [[ "$MODALITY" == "audio" ]]; then
      EXTRA_DATA_ARGS="--audio_max_seconds $AUDIO_MAX_SECONDS"
    fi

    CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" python eval.py \
      --pooling last \
      --normalize true \
      --per_device_eval_batch_size "$BATCH_SIZE" \
      --model_backbone jina_omni \
      --model_name "$MODEL_NAME" \
      --jina_task "$JINA_TASK" \
      $EXTRA_DATA_ARGS \
      --dataset_config "$DATA_CONFIG_PATH" \
      --encode_output_path "$OUTPUT_PATH" \
      --data_basedir "$DATA_BASEDIR"
  done
done
