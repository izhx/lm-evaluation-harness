#!/bin/bash

export MEGATRON_PATH=/workspace/megatron-lm
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/home/ma-user/modelarts/hf_cache
export HF_ALLOW_CODE_EVAL="1"
export HF_HUB_OFFLINE=1

MODEL_ARGS="load=/workspace/output/checkpoints/llama0_6b-seq512_node1_mbs4_gbs8_202604210852"
MODEL_ARGS+=",tokenizer_model=/workspace/data/dsv3-tokenizer"
MODEL_ARGS+=",seq_length=4096"
# tensor_model_parallel_size=1
# pipeline_model_parallel_size=1
# expert_model_parallel_size=1
MODEL_ARGS+=",micro_batch_size=2"
MODEL_ARGS+=",extra_args=''"

torchrun --nproc_per_node=1 -m lm_eval \
    --model megatron_lm_inf --batch_size 8 \
    --model_args "$MODEL_ARGS" \
    --tasks gsm8k --limit 12
