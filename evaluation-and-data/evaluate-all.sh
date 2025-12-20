#!/bin/bash
set -e

models=(
  "galois-a-granite-3-3-8b-instruct"
  "galois-a-granite-4h-small"
  "galois-a-llama-3-3-70b-instruct"
  "galois-a-llama-4-maverick-17b-128e-instruct-fp8"
  "galois-a-mistral-medium-2505"
  "galois-f-granite-3-3-8b-instruct"
  "galois-f-granite-4h-small"
  "galois-f-llama-3-3-70b-instruct"
  "galois-f-llama-4-maverick-17b-128e-instruct-fp8"
  "galois-f-mistral-medium-2505"
  "galois-s-granite-3-3-8b-instruct"
  "galois-s-granite-4h-small"
  "galois-s-llama-3-3-70b-instruct"
  "galois-s-llama-4-maverick-17b-128e-instruct-fp8"
  "galois-s-mistral-medium-2505"
  "galois-wo-llama-3-3-70b-instruct"
  "galois-wo-llama-4-maverick-17b-128e-instruct-fp8"
  "nl-json-mode-granite-3-3-8b-instruct"
  "nl-json-mode-granite-4h-small"
  "nl-json-mode-llama-3-3-70b-instruct"
  "nl-json-mode-llama-4-maverick-17b-128e-instruct-fp8"
  "nl-json-mode-mistral-medium-2505"
  "nl-json-mode-table-scan-llama-3-3-70b-instruct"
  "nl-json-mode-table-scan-granite-3-3-8b-instruct"
  "nl-json-mode-table-scan-granite-4h-small"
  "nl-json-mode-table-scan-llama-4-maverick-17b-128e-instruct-fp8"
  "nl-json-mode-table-scan-mistral-medium-2505"
  "sql-structured-output-granite-3-3-8b-instruct"
  "sql-structured-output-granite-4h-small"
  "sql-structured-output-llama-3-3-70b-instruct"
  "sql-structured-output-llama-4-maverick-17b-128e-instruct-fp8"
  "sql-structured-output-mistral-medium-2505"
  "sql-structured-output-table-scan-granite-3-3-8b-instruct"
  "sql-structured-output-table-scan-granite-4h-small"
  "sql-structured-output-table-scan-llama-3-3-70b-instruct"
  "sql-structured-output-table-scan-llama-4-maverick-17b-128e-instruct-fp8"
  "sql-structured-output-table-scan-mistral-medium-2505"
)

for model in "${models[@]}"; do
  # Cattura l'output grezzo in una variabile
  raw_output=$(python3 galois_eval.py \
    --ground ./ground/ \
    --submissions "./submissions/$model" \
    --datasets FLIGHT-2 FLIGHT-4 GEO MOVIES PRESIDENTS WORLD \
    --format json)

  echo "Evaluating model (stderr): $model" >&2
  python3 galois_eval.py \
    --ground ./ground/ \
    --overall \
    --datasets FLIGHT-2 FLIGHT-4 GEO MOVIES PRESIDENTS WORLD \
    --submissions "./submissions/$model" >&2

  echo "$raw_output" | \
    jq --arg model "$model" '{($model): .}'
done | jq -s 'add'

python3 friedman-eval.py --metrics metrics.json --group0 nl-json-mode --group1 sql-json-mode --group2 sql-structured-output