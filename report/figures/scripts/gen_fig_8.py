import argparse
import re
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, Optional

# IMPORT CORRETTI
from galois_metrics_optimized import (
    read_table_file,
    read_submission_file,
    f1_cell_similarity,
    cardinality,
    tuple_constraint
)

SYSTEM_MAPPING = {
    "GALOIS A": ["galois-a-llama"], "GALOIS F": ["galois-f-llama"],
    "GALOIS S": ["galois-s-llama"], "GALOIS WO": ["galois-wo-llama"],
    "NL": ["nl"], "SQL": ["sql"]
}
PALETTE = {
    "NL": "#0099cc", "SQL": "#9966cc", "GALOIS WO": "#d580a8",
    "GALOIS A": "#fdb462", "GALOIS F": "#fb8072", "GALOIS S": "#8dd3c7"
}
COMPLEXITY_ORDER = ["SP2", "SP2>", "DIST", "AGGR", "G/O", "JOIN"]

# Parsing SQL (Ommesso regex standard per brevità, è uguale a prima)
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
        wp = s.split("WHERE", 1)[1]
        wp = re.split(r'\b(GROUP BY|ORDER BY|LIMIT|;)\b', wp)[0]
        if 1 + len(LOGICAL_OPS_REGEX.findall(wp)) > 2: return "SP2>"
    return "SP2"


def parse_sql_file(path: Path) -> Dict[str, str]:
    if not path.exists(): return {}
    content = path.read_text(encoding="utf-8")
    mapping = {}
    for part in SPLIT_QUERY_REGEX.split(content):
        part = part.strip()
        if not part: continue
        lines = part.split('\n', 1)
        if len(lines) < 2: continue
        mapping[f"query{lines[0].strip()}"] = get_query_complexity(lines[1])
    return mapping


def build_complexity_map(root: Path) -> Dict[str, Dict[str, str]]:
    cm = {}
    for d in sorted(root.iterdir()):
        if not d.is_dir(): continue
        fs = sorted(list(d.glob("queries_*.sql")) + list(d.glob("queries_*.txt")))
        if fs: cm[d.name.upper()] = parse_sql_file(fs[0])
    return cm


def get_system_name(folder: str) -> Optional[str]:
    for label, subs in SYSTEM_MAPPING.items():
        if any(s in folder for s in subs): return label
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submissions", required=True, type=Path)
    ap.add_argument("--ground", required=True, type=Path)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", default="fig_8_dynamic.png", type=Path)
    args = ap.parse_args()

    cmap = build_complexity_map(args.data)
    records = []

    for sys_dir in sorted(args.submissions.iterdir()):
        if not sys_dir.is_dir(): continue
        sys_name = get_system_name(sys_dir.name)
        if not sys_name: continue

        for ds_dir in sorted(sys_dir.iterdir()):
            if not ds_dir.is_dir(): continue
            dname = ds_dir.name.upper()
            gt_root = next((p for p in args.ground.iterdir() if p.is_dir() and p.name.upper() == dname), None)
            if not gt_root: continue

            ds_comp = cmap.get(dname, {})

            for pred in sorted(ds_dir.glob("*.json")):
                qid = pred.stem
                gt = gt_root / f"{qid}.json"
                if not gt.exists(): gt = gt_root / f"{qid}.csv"
                if not gt.exists(): continue

                # --- USO FUNZIONI CORRETTE ---
                gt_c, gt_r = read_table_file(gt)
                pr_c, pr_r, _, _ = read_submission_file(pred)

                f1 = f1_cell_similarity(gt_c, gt_r, pr_c, pr_r)
                card = cardinality(gt_r, pr_r)
                tcon = tuple_constraint(gt_r, pr_r)
                score = (f1 + card + tcon) / 3.0

                records.append({"System": sys_name, "Complexity": ds_comp.get(qid, "SP2"), "Score": score})

    if not records: return print("No data.")
    df = pd.DataFrame(records)
    df["Complexity"] = pd.Categorical(df["Complexity"], categories=COMPLEXITY_ORDER, ordered=True)
    dfg = df.groupby(["System", "Complexity"], observed=True)["Score"].mean().reset_index()

    plt.figure(figsize=(10, 6))
    sns.set_theme(style="whitegrid", font_scale=1.1)
    pal = {s: PALETTE.get(s, "#333") for s in dfg["System"].unique()}
    sns.lineplot(data=dfg, x="Complexity", y="Score", hue="System", style="System", markers=True, dashes=False,
                 palette=pal, linewidth=2.5, markersize=9)
    plt.ylim(max(0, dfg["Score"].min() - 0.1), min(1.05, dfg["Score"].max() + 0.1))
    plt.tight_layout()
    plt.savefig(args.out, dpi=300)


if __name__ == "__main__":
    main()