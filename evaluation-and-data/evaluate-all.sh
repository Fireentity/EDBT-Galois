#!/bin/bash
set -e

models=(
  "sql-gpt-4o-2024-08-06-json-mode"
  "sql-gpt-4o-mini-json-mode"
  "sql-gpt-o3-mini-2025-01-31-json-mode"
  "sql-watsonx-llama-3-3-70B-instruct-json-mode"
  "sql-gpt-4o-2024-08-06-structured-output"
  "sql-gpt-4o-mini-structured-output"
  "sql-gpt-o3-mini-2025-01-31-structured-output"
  "sql-watsonx-llama-3-3-70B-instruct-structured-output"
)

for model in "${models[@]}"; do
  python galois_eval.py \
    --ground ./ground/ \
    --submissions "./submissions/$model" \
    --format json | \
    jq --arg model "$model" '{($model): .}'
done | jq -s 'add'
