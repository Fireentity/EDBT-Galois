# GD 2025-2026 - GALOIS Project Resources

## Folder layout

Put each dataset’s submissions under:

```
submissions/NAMEOFTHEDATASET/
```

Dataset folders are **uppercased** (e.g., `GEO`, `MOVIES`, `PRESIDENTS`, etc.).

Inside each dataset folder, add one file **per query** named like:

```
query1.json
query2.json
query3.json
...
```

(This is to match the ground-truth filenames; `queryN.json` was the simplest convention.)

---

## Submission JSON formats (per-query)

You can submit **Simple** or **Full** JSON for each query.

### 1) Simple format (just the result rows)

Example (list of objects):

```json
[
  { "originaltitle": "The Adventures of Tom Sawyer" },
  { "originaltitle": "The Last of the Mohicans" },
  { "originaltitle": "The Three Musketeers" },
  { "originaltitle": "The Count of Monte Cristo" },
  { "originaltitle": "The Desert Song" }
]
```


### 2) Full format (rows + metrics)

Wrap the rows under `result_set` and add `time` (seconds) and `tokens`:

```json
{
  "result_set": [
    { "originaltitle": "The Three Musketeers" },
    { "originaltitle": "The Count of Monte Cristo" }
  ],
  "time": 1.84,
  "tokens": 312
}
```

If **any** query in a dataset is missing `time` or `tokens`, the dataset’s `Avg Time (s)` or `#Tokens` cell (or overall's cell, depending on how you will invoke the evaluator) will be left empty in the output table.

---

## Run the evaluator

### Per-dataset table

```bash
python galois_eval.py --ground ground --submissions submissions \
  --datasets GEO MOVIES PRESIDENTS WORLD FLIGHT-2 FLIGHT-4 \
  --cell-metric similarity --tuple-metric constraint
```

### Overall (single ALL row)

```bash
python galois_eval.py --ground ground --submissions submissions \
  --datasets GEO MOVIES PRESIDENTS WORLD FLIGHT-2 FLIGHT-4 \
  --cell-metric similarity --tuple-metric constraint --overall --format table
```

> `--cell-metric` can be `exact` or `similarity`.
> `--tuple-metric` can be `constraint` or `similarity`.

---

## Export formats

Both scripts support:

* `--format table` (default, pretty ASCII table)
* `--format csv`
* `--format json`
* `--format tex` (LaTeX table; `--latex-caption`, `--latex-label`, `--latex-booktabs` optional)

