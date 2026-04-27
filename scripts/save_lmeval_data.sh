#!/bin/bash

export HF_ENDPOINT=https://hf-mirror.com
# export HF_HOME=/workspace/data/hf_cache
export HF_HOME=/home/ma-user/modelarts/hf_cache
export HF_ALLOW_CODE_EVAL="1"
export HF_HUB_OFFLINE=1


TASKS="gsm8k"
TASKS+=",gsm8k_cot"
TASKS+=",minerva_math500"
TASKS+=",mbpp"
TASKS+=",humaneval"

lm_eval --model dummy --tasks $TASKS --limit 2 --confirm_run_unsafe_code

zip -r /workspace/data/lmeval_hf_cache.zip $HF_HOME/

