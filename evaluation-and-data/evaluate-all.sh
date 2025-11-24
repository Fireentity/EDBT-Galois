#!/bin/bash
set -e

models=(
  "nl-json-mode-gpt-4o-2024-08-06"
  "nl-json-mode-gpt-4o-mini"
  "nl-json-mode-gpt-o3-mini-2025-01-31"
  "nl-json-mode-watsonx-granite-3-3-8B-instruct"
  "nl-json-mode-watsonx-granite-4-h-small"
  "nl-json-mode-watsonx-llama-3-3-70B-instruct"
  "nl-json-mode-watsonx-llama-4-maverick-17B-128E-instruct-fp8"
  "nl-json-mode-mistral-medium-2505"
  "sql-json-mode-gpt-4o-2024-08-06"
  "sql-json-mode-gpt-4o-mini"
  "sql-json-mode-gpt-o3-mini-2025-01-31"
  "sql-json-mode-watsonx-granite-3-3-8B-instruct"
  "sql-json-mode-watsonx-granite-4-h-small"
  "sql-json-mode-watsonx-llama-3-3-70B-instruct"
  "sql-json-mode-watsonx-llama-4-maverick-17B-128E-instruct-fp8"
  "sql-json-mode-mistral-medium-2505"
  "sql-structured-output-gpt-4o-2024-08-06"
  "sql-structured-output-gpt-4o-mini"
  "sql-structured-output-gpt-o3-mini-2025-01-31"
  "sql-structured-output-watsonx-granite-3-3-8B-instruct"
  "sql-structured-output-watsonx-granite-4-h-small"
  "sql-structured-output-watsonx-llama-3-3-70B-instruct"
  "sql-structured-output-watsonx-llama-4-maverick-17B-128E-instruct-fp8"
  "sql-structured-output-mistral-medium-2505"
  "nl-dice-json-mode-watsonx-granite-3-3-8B-instruct"
  "nl-dice-json-mode-watsonx-granite-4-h-small"
  "nl-dice-json-mode-watsonx-llama-3-3-70B-instruct"
  "nl-dice-json-mode-watsonx-llama-4-maverick-17B-128E-instruct-fp8"
  "nl-dice-json-mode-mistral-medium-2505"
  "nl-dice-json-mode-gpt-o3-mini-2025-01-31"
  "nl-dice-json-mode-gpt-4o-mini"
  "sql-dice-structured-output-watsonx-llama-3-3-70B-instruct"
  "sql-dice-structured-output-watsonx-granite-3-3-8B-instruct"
)

for model in "${models[@]}"; do
  # Cattura l'output grezzo in una variabile
  raw_output=$(python galois_eval.py \
    --ground ./ground/ \
    --submissions "./submissions/$model" \
    --datasets FLIGHT-2 FLIGHT-4 GEO MOVIES PRESIDENTS WORLD \
    --format json)

  echo "Evaluating model (stderr): $model" >&2
  python galois_eval.py \
    --ground ./ground/ \
    --overall \
    --datasets FLIGHT-2 FLIGHT-4 GEO MOVIES PRESIDENTS WORLD \
    --submissions "./submissions/$model" >&2

  echo "$raw_output" | \
    jq --arg model "$model" '{($model): .}'
done | jq -s 'add'

python friedman-eval.py --metrics metrics.json --group0 nl-json-mode --group1 sql-json-mode --group2 sql-structured-output