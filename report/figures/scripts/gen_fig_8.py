import argparse
import csv
import json
import re
from pathlib import Path
from collections import Counter
from typing import Any, Dict, List, Optional, Union, Tuple

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

SYSTEM_MAPPING = {
    "GALOIS A": ["galois-a-granite"],
    "GALOIS F": ["galois-f-granite"],
    "GALOIS S": ["galois-s-granite"],
    "GALOIS WO": ["galois-wo-llama"],
    "NL": ["nl"],
    "SQL": ["sql"]
}

PALETTE = {
    "NL": "#0099cc", "SQL": "#9966cc", "GALOIS WO": "#d580a8",
    "GALOIS A": "#fdb462", "GALOIS F": "#fb8072", "GALOIS S": "#8dd3c7",
    "Other": "#7f7f7f"
}

COMPLEXITY_ORDER = ["SP2", "SP2>", "DIST", "AGGR", "G/O", "JOIN"]

JOIN_REGEX = re.compile(r'\bJOIN\b|\bFROM\s+\w+\s*,\s*\w+', re.I)
AGGR_REGEX = re.compile(r'\b(COUNT|SUM|AVG|MIN|MAX)\s*\(', re.I)
GROUP_ORDER_REGEX = re.compile(r'\b(GROUP|ORDER)\s+BY\b', re.I)
DISTINCT_REGEX = re.compile(r'\bDISTINCT\b', re.I)
LOGICAL_OPS_REGEX = re.compile(r'\b(AND|OR)\b', re.I)
SPLIT_QUERY_REGEX = re.compile(r'--\s*query', re.I)

SUFFIX_MULTIPLIERS = {
    'k': 1e3, 'thousand': 1e3,
    'm': 1e6, 'million': 1e6,
    'b': 1e9, 'billion': 1e9
}


def get_query_complexity(sql: str) -> str:
    s = re.sub(r'\s+', ' ', sql.upper())

    if JOIN_REGEX.search(s): return "JOIN"
    if GROUP_ORDER_REGEX.search(s): return "G/O"
    if AGGR_REGEX.search(s): return "AGGR"
    if DISTINCT_REGEX.search(s): return "DIST"

    if "WHERE" in s:
        # Extract WHERE clause, stopping at subsequent clauses
        where_part = s.split("WHERE", 1)[1]
        where_part = re.split(r'\b(GROUP BY|ORDER BY|LIMIT|;)\b', where_part)[0]

        # Count logical operators (1 base condition + N operators)
        condition_count = 1 + len(LOGICAL_OPS_REGEX.findall(where_part))
        if condition_count > 2:
            return "SP2>"

    return "SP2"


def parse_sql_file(path: Path) -> Dict[str, str]:
    if not path.exists(): return {}

    content = path.read_text(encoding="utf-8")
    mapping = {}

    parts = SPLIT_QUERY_REGEX.split(content)

    for part in parts:
        clean_part = part.strip()
        if not clean_part: continue

        lines = clean_part.split('\n', 1)
        if len(lines) < 2: continue

        q_num = lines[0].strip()
        sql_text = lines[1].strip()
        mapping[f"query{q_num}"] = get_query_complexity(sql_text)

    return mapping


def build_complexity_map(root: Path) -> Dict[str, Dict[str, str]]:
    print(f"Scanning data root: {root}")
    complexity_map = {}

    for d in root.iterdir():
        if not d.is_dir(): continue

        files = sorted(list(d.glob("queries_*.sql")) + list(d.glob("queries_*.txt")))
        if not files: continue

        complexity_map[d.name.upper()] = parse_sql_file(files[0])

    return complexity_map


def normalize_cell(x: Any) -> Union[str, float]:
    if isinstance(x, (int, float)):
        return round(float(x), 6)

    s = str(x).strip().lower().replace(",", "")

    for suffix, multiplier in SUFFIX_MULTIPLIERS.items():
        if s.endswith(suffix):
            base = s[:-len(suffix)].strip()
            if base.replace('.', '', 1).isdigit():
                return round(float(base) * multiplier, 6)

    if s.replace('.', '', 1).isdigit() or (s.startswith('-') and s[1:].replace('.', '', 1).isdigit()):
        f = float(s)
        return int(f) if f.is_integer() else round(f, 2)

    return s


def normalize_table(table: List[List[Any]]) -> List[Tuple]:
    return [tuple(normalize_cell(c) for c in r) for r in table]


def load_table_from_file(path: Path) -> List[List[Any]]:
    if not path.exists():
        return []

    if path.suffix == ".csv":
        with open(path, encoding="utf-8-sig") as f:
            return list(csv.reader(f))[1:]

    if path.suffix == ".json":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, list):
            return data

        if isinstance(data, dict):
            rows = data.get("result_set", data.get("data", []))

            if isinstance(rows, dict):
                rows = rows.get("data", [])

            if not isinstance(rows, list):
                return []

            if rows and isinstance(rows[0], dict):
                keys = sorted(
                    k for k in rows[0].keys()
                    if k not in {"logprob", "confidence"}
                )
                return [[r.get(k, "") for k in keys] for r in rows]

            return rows

    return []



# ==========================================
# PART 3: METRICS
# ==========================================

def calculate_metrics(gt_rows: List[List[Any]], sub_rows: List[List[Any]]) -> float:
    """Calculates AVG-Score: (F1 + Cardinality + TupleConstraint) / 3"""

    gt_norm = normalize_table(gt_rows)
    sub_norm = normalize_table(sub_rows)

    len_gt = len(gt_norm)
    len_sub = len(sub_norm)

    if len_gt == 0 and len_sub == 0:
        card = 1.0
    elif len_gt == 0 or len_sub == 0:
        card = 0.0
    else:
        card = min(len_gt, len_sub) / max(len_gt, len_sub)

    if not gt_norm and not sub_norm:
        return (1.0 + 1.0 + 1.0) / 3.0
    if not gt_norm:
        return (0.0 + 0.0 + 0.0) / 3.0
    if not sub_norm:
        return (0.0 + 0.0 + 0.0) / 3.0

    gt_counter = Counter(gt_norm)
    sub_counter = Counter(sub_norm)

    matches = sum(min(count, sub_counter[row]) for row, count in gt_counter.items())

    prec = matches / len_sub
    rec = matches / len_gt
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    tcon = matches / len_gt

    return (f1 + card + tcon) / 3.0


def get_system_name(folder_name: str) -> Optional[str]:
    for label, substrings in SYSTEM_MAPPING.items():
        if any(sub in folder_name for sub in substrings):
            return label
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--submissions", required=True, type=Path)
    parser.add_argument("--ground", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", default="fig_8_dynamic.png", type=Path)
    args = parser.parse_args()

    complexity_map = build_complexity_map(args.data)
    records = []

    for sys_dir in args.submissions.iterdir():
        if not sys_dir.is_dir(): continue

        sys_name = get_system_name(sys_dir.name)
        if not sys_name: continue

        for ds_dir in sys_dir.iterdir():
            if not ds_dir.is_dir(): continue

            dname = ds_dir.name.upper()

            gt_ds_path = next((p for p in args.ground.iterdir() if p.name.upper() == dname), None)
            if not gt_ds_path: continue

            ds_complexity = complexity_map.get(dname, {})

            for pred_file in ds_dir.glob("*.json"):
                qid = pred_file.stem

                gt_file = gt_ds_path / f"{qid}.json"
                if not gt_file.exists():
                    gt_file = gt_ds_path / f"{qid}.csv"
                if not gt_file.exists(): continue

                gt_data = load_table_from_file(gt_file)
                sub_data = load_table_from_file(pred_file)
                score = calculate_metrics(gt_data, sub_data)

                records.append({
                    "System": sys_name,
                    "Complexity": ds_complexity.get(qid, "SP2"),
                    "Score": score
                })

    df = pd.DataFrame(records)
    if df.empty:
        print("No data found to plot.")
        return

    df["Complexity"] = pd.Categorical(df["Complexity"], categories=COMPLEXITY_ORDER, ordered=True)

    df_grouped = df.groupby(["System", "Complexity"], observed=True)["Score"].mean().reset_index()

    plt.figure(figsize=(10, 6))
    sns.set_theme(style="whitegrid", font_scale=1.1)

    existing_systems = sorted(df_grouped["System"].unique())
    current_palette = {s: PALETTE.get(s, "#333333") for s in existing_systems}

    sns.lineplot(
        data=df_grouped,
        x="Complexity",
        y="Score",
        hue="System",
        style="System",
        markers=True,
        dashes=False,
        palette=current_palette,
        hue_order=existing_systems,
        linewidth=2.5,
        markersize=9
    )

    y_min = df_grouped["Score"].min()
    y_max = df_grouped["Score"].max()

    plt.ylim(max(0, y_min - 0.1), min(1.05, y_max + 0.1))

    plt.title("Fig 8: Quality (AVG-Score) vs Complexity")
    plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(args.out, dpi=300)
    print(f"Plot saved to {args.out}")


if __name__ == "__main__":
    main()