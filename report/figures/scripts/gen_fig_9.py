import argparse
import json
import re
from pathlib import Path
from typing import Dict, Optional
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

SYSTEM_MAPPING = {
    "GALOIS A": ["galois-a-granite-4h"],
    "GALOIS F": ["galois-f-granite-4h"],
    "GALOIS S": ["galois-s-granite-4h"],
    "GALOIS WO": ["galois-wo-granite-4h"],
    "NL": ["nl"],
    "SQL": ["sql"]
}

PALETTE = {
    "NL": "#0099cc", "SQL": "#9966cc", "GALOIS WO": "#d580a8",
    "GALOIS A": "#fdb462", "GALOIS F": "#fb8072", "GALOIS S": "#8dd3c7"
}

COMPLEXITY_ORDER = ["SP2", "SP2>", "DIST", "AGGR", "G/O", "JOIN"]

JOIN_REGEX = re.compile(r'\bJOIN\b|\bFROM\s+\w+\s*,\s*\w+', re.I)
AGGR_REGEX = re.compile(r'\b(COUNT|SUM|AVG|MIN|MAX)\s*\(', re.I)
GROUP_ORDER_REGEX = re.compile(r'\b(GROUP|ORDER)\s+BY\b', re.I)
DISTINCT_REGEX = re.compile(r'\bDISTINCT\b', re.I)
LOGICAL_OPS_REGEX = re.compile(r'\b(AND|OR)\b', re.I)
SPLIT_QUERY_REGEX = re.compile(r'--\s*query', re.I)


def get_query_complexity(sql: str) -> str:
    s = re.sub(r'\s+', ' ', sql.upper())

    if JOIN_REGEX.search(s): return "JOIN"
    if GROUP_ORDER_REGEX.search(s): return "G/O"
    if AGGR_REGEX.search(s): return "AGGR"
    if DISTINCT_REGEX.search(s): return "DIST"

    if "WHERE" in s:
        where_part = s.split("WHERE", 1)[1]
        where_part = re.split(r'\b(GROUP BY|ORDER BY|LIMIT|;)\b', where_part)[0]
        if 1 + len(LOGICAL_OPS_REGEX.findall(where_part)) > 2:
            return "SP2>"

    return "SP2"


def parse_sql_file(path: Path) -> Dict[str, str]:
    if not path.exists():
        return {}

    content = path.read_text(encoding="utf-8")
    mapping = {}

    for part in SPLIT_QUERY_REGEX.split(content):
        part = part.strip()
        if not part:
            continue
        lines = part.split('\n', 1)
        if len(lines) < 2:
            continue
        mapping[f"query{lines[0].strip()}"] = get_query_complexity(lines[1])

    return mapping


def build_complexity_map(root: Path) -> Dict[str, Dict[str, str]]:
    print(f"[SCAN] SQL data root: {root.resolve()}")
    complexity_map = {}

    for d in sorted(root.iterdir()):
        if not d.is_dir():
            continue
        files = sorted(list(d.glob("queries_*.sql")) + list(d.glob("queries_*.txt")))
        if not files:
            continue
        print(f"  [DATASET] {d.name}")
        complexity_map[d.name.upper()] = parse_sql_file(files[0])

    return complexity_map


def get_token_count(path: Path) -> int:
    if not path.exists():
        return 0
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return int(data.get("tokens", 0)) if isinstance(data, dict) else 0


def get_system_name(folder: str) -> Optional[str]:
    for label, subs in SYSTEM_MAPPING.items():
        if any(s in folder for s in subs):
            return label
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--submissions", required=True, type=Path)
    parser.add_argument("--ground", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", default="fig_9_costs.png", type=Path)
    args = parser.parse_args()

    print(f"[SCAN] submissions root: {args.submissions.resolve()}")
    print(f"[SCAN] ground root:      {args.ground.resolve()}")

    complexity_map = build_complexity_map(args.data)
    records = []

    for sys_dir in sorted(args.submissions.iterdir()):
        if not sys_dir.is_dir():
            continue

        sys_name = get_system_name(sys_dir.name)
        if not sys_name:
            print(f"[SKIP] system folder: {sys_dir.name}")
            continue

        print(f"[SYSTEM] {sys_name}  <- {sys_dir.name}")

        for ds_dir in sorted(sys_dir.iterdir()):
            if not ds_dir.is_dir():
                continue

            dname = ds_dir.name.upper()
            gt_ds = next((p for p in args.ground.iterdir()
                          if p.is_dir() and p.name.upper() == dname), None)
            if not gt_ds:
                continue

            print(f"  [DATASET] {dname}")

            comp_map = complexity_map.get(dname, {})

            for pred in sorted(ds_dir.glob("*.json")):
                qid = pred.stem
                if not ((gt_ds / f"{qid}.json").exists() or
                        (gt_ds / f"{qid}.csv").exists()):
                    continue

                tokens = get_token_count(pred)
                #print(f"    [QUERY] {qid}  tokens={tokens}")

                records.append({
                    "System": sys_name,
                    "Complexity": comp_map.get(qid, "SP2"),
                    "Tokens": tokens
                })

    df = pd.DataFrame(records)
    if df.empty:
        print("[ERROR] No data found to plot.")
        return

    df["Complexity"] = pd.Categorical(df["Complexity"], COMPLEXITY_ORDER, ordered=True)
    df_grouped = df.groupby(["System", "Complexity"], observed=True)["Tokens"].mean().reset_index()

    plt.figure(figsize=(10, 6))
    sns.set_theme(style="whitegrid", font_scale=1.1)

    sns.lineplot(
        data=df_grouped,
        x="Complexity",
        y="Tokens",
        hue="System",
        style="System",
        markers=True,
        dashes=False,
        palette={s: PALETTE[s] for s in df_grouped["System"].unique()},
        linewidth=2.5,
        markersize=9
    )

    y_min = df_grouped["Tokens"].min()
    y_max = df_grouped["Tokens"].max()
    margin = 0.10 * (y_max - y_min)

    plt.ylim(y_min - margin, y_max + margin)
    plt.ylabel("Average Tokens")
    plt.title("Fig 9: Cost (Tokens) vs Query Complexity")
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(args.out, dpi=300)

    print(f"\n[OK] Plot saved to {args.out.resolve()}")


if __name__ == "__main__":
    main()
