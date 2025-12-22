import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import List

import pandas as pd

# ===================== CONFIG =====================
SYSTEM_MAPPING = {
    "NL": "nl",
    "SQL": "sql",
    "GALOIS WO": "galois-wo",
    "GALOIS A": "galois-a",
    "GALOIS S": "galois-s",
    "GALOIS F": "galois-f",
}

MODEL_FILTER = "llama-3-3-70b"

GROUPS_TABLE_6 = {
    "Presidents-Usa": [f"query{i}" for i in range(14, 27)],
    "Presidents-Venezuela": [f"query{i}" for i in range(1, 14)],
}

GROUPS_TABLE_7 = {
    "Recent": ["query8", "query10", "query13", "query18", "query21", "query24", "query26"],
    "Past": ["query11", "query12", "query23", "query25"],
    "All-Time": [
        "query1", "query2", "query3", "query4", "query5", "query6", "query7",
        "query9", "query14", "query15", "query16", "query17", "query19", "query20", "query22"
    ]
}

THEIRS_TABLE_6 = {
    "Presidents-Usa": {
        "NL": 0.263, "SQL": 0.546, "GALOIS WO": 0.733, "GALOIS A": 0.782, "GALOIS F": 0.862
    },
    "Presidents-Venezuela": {
        "NL": 0.203, "SQL": 0.285, "GALOIS WO": 0.411, "GALOIS A": 0.425, "GALOIS F": 0.482
    },
}

THEIRS_TABLE_7 = {
    "Recent": {
        "NL": 0.209, "SQL": 0.398, "GALOIS WO": 0.531, "GALOIS A": 0.584, "GALOIS F": 0.623
    },
    "Past": {
        "NL": 0.171, "SQL": 0.305, "GALOIS WO": 0.469, "GALOIS A": 0.518, "GALOIS F": 0.548
    },
    "All-Time": {
        "NL": 0.325, "SQL": 0.562, "GALOIS WO": 0.703, "GALOIS A": 0.722, "GALOIS F": 0.857
    },
}


# ===================== UTIL =====================
def load_table(path: Path) -> List[List[str]]:
    if not path.exists():
        return []
    if path.suffix == ".csv":
        with open(path, encoding="utf-8-sig") as f:
            return list(csv.reader(f))[1:]
    if path.suffix == ".json":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        raw = data.get("result_set", data.get("data", [])) if isinstance(data, dict) else data
        if isinstance(raw, dict):
            raw = raw.get("data", [])
        if raw and isinstance(raw[0], dict):
            keys = sorted(k for k in raw[0] if k not in {"logprob", "confidence"})
            return [[str(r.get(k, "")) for k in keys] for r in raw]
        return raw
    return []


def calculate_avg_score(gt_rows, sub_rows) -> float:
    len_gt, len_sub = len(gt_rows), len(sub_rows)
    if len_gt == 0 and len_sub == 0:
        card = 1.0
    elif len_gt == 0 or len_sub == 0:
        card = 0.0
    else:
        card = min(len_gt, len_sub) / max(len_gt, len_sub)

    if not gt_rows and not sub_rows:
        return 1.0
    if not gt_rows or not sub_rows:
        return card / 3.0

    gt_cells = set(c for r in gt_rows for c in r)
    sub_cells = set(c for r in sub_rows for c in r)
    inter = len(gt_cells & sub_cells)

    prec = inter / len(sub_cells) if sub_cells else 0.0
    rec = inter / len(gt_cells) if gt_cells else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    gt_counts = Counter(tuple(r) for r in gt_rows)
    sub_counts = Counter(tuple(r) for r in sub_rows)
    matches = sum(1 for r, c in gt_counts.items() if sub_counts.get(r, 0) == c)
    tcon = matches / len(gt_counts)

    return (f1 + card + tcon) / 3.0


def get_system_label(folder_name: str):
    if MODEL_FILTER not in folder_name:
        return None
    for label, sub in SYSTEM_MAPPING.items():
        if sub in folder_name:
            return label
    return None


# ===================== LATEX =====================
def cell_2x2(ours, theirs):
    if theirs is None:
        return (
            r"\begin{tabular}{@{}cc@{}}"
            f"{ours:.3f} & N/A \\\\ "
            r"N/A & N/A"
            r"\end{tabular}"
        )

    da = ours - theirs
    dp = (da / theirs * 100) if theirs != 0 else 0.0

    return (
        r"\begin{tabular}{@{}cc@{}}"
        f"{ours:.3f} & {theirs:.3f} \\\\ "
        f"{da:+.3f} & {dp:+.1f}\\% "
        r"\end{tabular}"
    )


def latex_table_2x2(df, theirs_map, caption, label):
    systems = ["NL", "SQL", "GALOIS WO", "GALOIS A", "GALOIS S", "GALOIS F"]

    print(r"\begin{table}[h]")
    print(rf"\caption{{{caption}}}")
    print(rf"\label{{{label}}}")
    print(r"\begin{adjustwidth}{-1.5cm}{-1.5cm}")
    print(r"\centering")
    print(r"\begin{tabular}{|l|" + "c|" * len(systems) + "}")
    print(r"\hline")
    print("Dataset & " + " & ".join(systems) + r" \\")
    print(r"\hline")

    for _, row in df.iterrows():
        cells = []
        for s in systems:
            cells.append(cell_2x2(row.get(s, 0.0), theirs_map.get(row["Dataset"], {}).get(s)))
        print(row["Dataset"] + " & " + " & ".join(cells) + r" \\ \hline")

    print(r"\end{tabular}")
    print(r"\end{adjustwidth}")
    print(r"\end{table}")


# ===================== MAIN =====================
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--submissions", required=True, type=Path)
    p.add_argument("--ground", required=True, type=Path)
    args = p.parse_args()

    gt_path = next(d for d in args.ground.iterdir() if d.is_dir() and "PRESIDENTS" in d.name.upper())

    records = []
    for sys_dir in args.submissions.iterdir():
        if not sys_dir.is_dir():
            continue
        label = get_system_label(sys_dir.name)
        if not label:
            continue
        ds_dir = next(
            (d for d in sys_dir.iterdir() if d.is_dir() and "PRESIDENTS" in d.name.upper()),
            None
        )
        if ds_dir is None:
            continue
        for pred in ds_dir.glob("*.json"):
            gt = gt_path / pred.name
            if not gt.exists():
                gt = gt.with_suffix(".csv")
            if not gt.exists():
                continue
            score = calculate_avg_score(load_table(gt), load_table(pred))
            records.append({"System": label, "Query": pred.stem, "Score": score})

    df = pd.DataFrame(records)

    rows_6, rows_7 = [], []

    for name, qs in GROUPS_TABLE_6.items():
        sub = df[df["Query"].isin(qs)]
        means = sub.groupby("System")["Score"].mean().to_dict()
        rows_6.append({"Dataset": name, **{k: means.get(k, 0.0) for k in SYSTEM_MAPPING}})

    for name in GROUPS_TABLE_7:
        sub = df[df["Query"].isin(GROUPS_TABLE_7[name])]
        means = sub.groupby("System")["Score"].mean().to_dict()
        rows_7.append({"Dataset": name, **{k: means.get(k, 0.0) for k in SYSTEM_MAPPING}})

    latex_table_2x2(
        pd.DataFrame(rows_6),
        THEIRS_TABLE_6,
        "Quality Results (AVG-Score) comparing rarity. Each cell shows a 2×2 sub-table: ours (top-left), theirs (top-right), absolute difference (bottom-left), percentage difference (bottom-right).",
        "tab:rarity"
    )

    latex_table_2x2(
        pd.DataFrame(rows_7),
        THEIRS_TABLE_7,
        "Quality Results (AVG-Score) comparing temporal values. Each cell shows a 2×2 sub-table: ours (top-left), theirs (top-right), absolute difference (bottom-left), percentage difference (bottom-right).",
        "tab:temporal"
    )


if __name__ == "__main__":
    main()
