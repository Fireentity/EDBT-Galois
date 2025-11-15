#!/bin/bash
set -e

models=(
  "sql-gpt-4o-2024-08-06-structured-output"
  "sql-gpt-4o-mini-structured-output"
  "sql-gpt-o3-mini-2025-01-31-structured-output"
  "sql-watsonx-llama-3-3-70B-instruct-structured-output"

  "sql-gpt-4o-2024-08-06-json-mode"
  "sql-gpt-4o-mini-json-mode"
  "sql-gpt-o3-mini-2025-01-31-json-mode"
  "sql-watsonx-llama-3-3-70B-instruct-json-mode"

  #"nl-gpt-4o-mini-json-mode"
  #"nl-gpt-o3-mini-2025-01-31-json-mode"
  #"nl-watsonx-granite-3-3-8B-instruct-json-mode"
  #"nl-watsonx-llama-3-1-8B-instruct-json-mode"
  #"nl-watsonx-llama-3-3-70B-instruct-json-mode"
  #"nl-watsonx-llama-4-maverick-17B-128E-instruct-fp8-json-mode"

  #"sql-watsonx-granite-3-3-8B-instruct-json-mode"
  #"sql-watsonx-granite-3-8B-instruct-json-mode"
  #"sql-watsonx-granite-4-h-small-structured-output"
)

for model in "${models[@]}"; do
  # Cattura l'output grezzo in una variabile
  raw_output=$(python galois_eval.py \
    --ground ./ground/ \
    --submissions "./submissions/$model" \
    --format json)

  python galois_eval.py \
    --ground ./ground/ \
    --submissions "./submissions/$model" >&2

  echo "$raw_output" | \
    jq --arg model "$model" '{($model): .}'
done | jq -s 'add'