#!/bin/bash
set -e

models=(
  "nl-json-mode-watsonx-granite-3-3-8B-instruct"
  "nl-json-mode-watsonx-granite-4-h-small"
  "nl-json-mode-watsonx-llama-3-3-70B-instruct"
  "nl-json-mode-watsonx-llama-4-maverick-17B-128E-instruct-fp8"
  "nl-json-mode-mistral-medium-2505"
  "sql-json-mode-watsonx-granite-3-3-8B-instruct"
  "sql-json-mode-watsonx-granite-4-h-small"
  "sql-json-mode-watsonx-llama-3-3-70B-instruct"
  "sql-json-mode-watsonx-llama-4-maverick-17B-128E-instruct-fp8"
  "sql-json-mode-mistral-medium-2505"
  "sql-structured-output-watsonx-granite-3-3-8B-instruct"
  "sql-structured-output-watsonx-granite-4-h-small"
  "sql-structured-output-watsonx-llama-3-3-70B-instruct"
  "sql-structured-output-watsonx-llama-4-maverick-17B-128E-instruct-fp8"
  "sql-structured-output-mistral-medium-2505"
)

for model in "${models[@]}"; do
  # Cattura l'output grezzo in una variabile
  raw_output=$(python galois_eval.py \
    --ground ./ground/ \
    --submissions "./submissions/$model" \
    --overall \
    --format json)

  echo "Evaluating model (stderr): $model" >&2
  python galois_eval.py \
    --ground ./ground/ \
    --overall \
    --submissions "./submissions/$model" >&2

  echo "$raw_output" | \
    jq --arg model "$model" '{($model): .}'
done | jq -s 'add'