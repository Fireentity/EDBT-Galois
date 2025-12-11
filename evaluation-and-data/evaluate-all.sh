#!/bin/bash
set -e

models=(
  "sql-conditional-pushdown-structured-output-watsonx-llama-3-3-70B-instruct",
  "galois-wo"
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