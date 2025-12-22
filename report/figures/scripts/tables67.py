import argparse
import json
import csv
from pathlib import Path
from collections import Counter
from typing import Any, List, Dict

import pandas as pd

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

SUFFIX_MULTIPLIERS = {
    'k': 1e3, 'thousand': 1e3,
    'm': 1e6, 'million': 1e6,
    'b': 1e9, 'billion': 1e9
}


def normalize_cell(x: Any) -> str:
    s = str(x).strip().lower().replace(",", "")

    for suffix, multiplier in SUFFIX_MULTIPLIERS.items():
        if s.endswith(suffix):
            base = s[:-len(suffix)].strip()
            if base.replace('.', '', 1).isdigit():
                return f"{float(base) * multiplier:.0f}"

    if s.replace('.', '', 1).isdigit() or (s.startswith('-') and s[1:].replace('.', '', 1).isdigit()):
        f = float(s)
        return f"{int(f)}" if f.is_integer() else f"{f:.2f}"

    return s


def load_table(path: Path) -> List[List[str]]:
    if not path.exists():
        return []

    if path.suffix == ".csv":
        with open(path, encoding="utf-8-sig") as f:
            return [[normalize_cell(c) for c in r] for r in list(csv.reader(f))[1:]]

    if path.suffix == ".json":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)

        raw = data.get("result_set", data.get("data", [])) if isinstance(data, dict) else data
        if isinstance(raw, dict):
            raw = raw.get("data", [])
        if not isinstance(raw, list):
            return []

        if raw and isinstance(raw[0], dict):
            keys = sorted(k for k in raw[0] if k not in {"logprob", "confidence"})
            return [[normalize_cell(r.get(k, "")) for k in keys] for r in raw]

        if raw:
            return [[normalize_cell(c) for c in r] for r in raw]

    return []


def calculate_avg_score(gt_rows: List[List[str]], sub_rows: List[List[str]]) -> float:
    len_gt, len_sub = len(gt_rows), len(sub_rows)

    if len_gt == 0 and len_sub == 0:
        card = 1.0
    elif len_gt == 0 or len_sub == 0:
        card = 0.0
    else:
        card = min(len_gt, len_sub) / max(len_gt, len_sub)

    if not gt_rows and not sub_rows:
        return (1.0 + 1.0 + 1.0) / 3.0
    if not gt_rows or not sub_rows:
        return (0.0 + card + 0.0) / 3.0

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


def dataframe_to_latex(df: pd.DataFrame, caption: str, label: str) -> str:
    df_fmt = df.copy().astype(object)
    cols = [c for c in df.columns if c != "Dataset"]

    for idx, row in df.iterrows():
        row_vals = [row[c] for c in cols]
        max_val = max(row_vals)

        for c in cols:
            val = row[c]
            fmt = f"{val:.3f}"
            df_fmt.at[idx, c] = f"\\textbf{{{fmt}}}" if val == max_val and val > 0 else fmt

    latex = df_fmt.to_latex(index=False, escape=False,
                             column_format="l" + "c" * len(cols))

    return f"""
\\begin{{table}}[h]
\\centering
{latex.strip()}
\\caption{{{caption}}}
\\label{{{label}}}
\\end{{table}}
"""


def get_system_label(folder_name: str) -> str:
    if MODEL_FILTER not in folder_name:
        return None
    for label, sub in SYSTEM_MAPPING.items():
        if sub in folder_name:
            return label
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--submissions", required=True, type=Path)
    p.add_argument("--ground", required=True, type=Path)
    args = p.parse_args()

    print(f"[SCAN] submissions root: {args.submissions.resolve()}")
    print(f"[SCAN] ground root:      {args.ground.resolve()}")

    gt_path = next((d for d in args.ground.iterdir()
                    if d.is_dir() and "PRESIDENTS" in d.name.upper()), None)
    if not gt_path:
        print("[ERROR] PRESIDENTS ground truth not found")
        return

    print(f"[GROUND] Using dataset: {gt_path.name}")

    data_records = []

    for sys_dir in sorted(args.submissions.iterdir()):
        if not sys_dir.is_dir():
            continue

        sys_label = get_system_label(sys_dir.name)
        if not sys_label:
            print(f"[SKIP] system folder: {sys_dir.name}")
            continue

        print(f"[SYSTEM] {sys_label}  <- {sys_dir.name}")

        ds_dir = next((d for d in sys_dir.iterdir()
                       if d.is_dir() and "PRESIDENTS" in d.name.upper()), None)
        if not ds_dir:
            print("  [SKIP] PRESIDENTS dataset not found")
            continue

        print("  [DATASET] PRESIDENTS")

        for pred_file in sorted(ds_dir.glob("*.json")):
            qid = pred_file.stem
            gt_file = gt_path / f"{qid}.json"
            if not gt_file.exists():
                gt_file = gt_path / f"{qid}.csv"
            if not gt_file.exists():
                continue

            score = calculate_avg_score(
                load_table(gt_file),
                load_table(pred_file)
            )

            #print(f"    [QUERY] {qid}  score={score:.4f}")

            data_records.append({
                "System": sys_label,
                "Query": qid,
                "Score": score
            })

    df = pd.DataFrame(data_records)
    if df.empty:
        print("[ERROR] No data found.")
        return

    print(f"\n[INFO] Total evaluated queries: {len(df)}")

    # ---------- TABLE 6 ----------
    rows_6 = []
    for group_name, queries in GROUPS_TABLE_6.items():
        sub = df[df["Query"].isin(queries)]
        means = sub.groupby("System")["Score"].mean().to_dict()
        row = {"Dataset": group_name}
        for sys in ["NL", "SQL", "GALOIS WO", "GALOIS A", "GALOIS S", "GALOIS F"]:
            row[sys] = means.get(sys, 0.0)
        rows_6.append(row)

    print("\n[TABLE 6]")
    print(dataframe_to_latex(
        pd.DataFrame(rows_6),
        "Quality Results (AVG-Score) comparing rarity.",
        "tab:rarity"
    ))

    print("\n" + "=" * 60 + "\n")

    # ---------- TABLE 7 ----------
    rows_7 = []
    for group_name in ["Recent", "Past", "All-Time"]:
        sub = df[df["Query"].isin(GROUPS_TABLE_7[group_name])]
        means = sub.groupby("System")["Score"].mean().to_dict()
        row = {"Dataset": group_name}
        for sys in ["NL", "SQL", "GALOIS WO", "GALOIS A", "GALOIS S", "GALOIS F"]:
            row[sys] = means.get(sys, 0.0)
        rows_7.append(row)

    print("[TABLE 7]")
    print(dataframe_to_latex(
        pd.DataFrame(rows_7),
        "Quality Results (AVG-Score) comparing temporal values.",
        "tab:temporal"
    ))


if __name__ == "__main__":
    main()
