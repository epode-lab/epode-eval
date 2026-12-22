#!/bin/bash
# run_daily.sh MODEL OUT_DIR: the everyday-language units of daily_units.tsv with lm-eval (zero-shot log-likelihood tasks; works for any
# Hugging Face causal LM). Columns of daily_units.tsv: unit, comma-separated lm-eval tasks, few-shot count, batch size, max batch size, -, -, description.
M=$1; O=$2; mkdir -p $O; cd "$(dirname "$0")"
while IFS=$'\t' read -r unit tasks fs bs mbs _ _ desc; do
  echo "== $unit: $desc"
  python -m lm_eval --model hf --model_args pretrained=$M,dtype=bfloat16,trust_remote_code=True --tasks $tasks --num_fewshot $fs \
    --batch_size auto:4 --max_batch_size $mbs --output_path $O/$unit --trust_remote_code > $O/$unit.log 2>&1 || echo "   failed: see $O/$unit.log"
done < daily_units.tsv
