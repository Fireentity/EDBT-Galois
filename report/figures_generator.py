import argparse
import csv
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# ==========================================
# CONFIGURATION SECTION
# ==========================================

# 1. SYSTEM MAPPING (Priority Order)
# Format: ( "Folder Substring", "Label in Graph" )
DEFAULT_MAPPING = [
    # --- GALOIS VARIANTS ---
    ("galois-wo",                       "GALOIS WO"),
    ("galois-all-pushdown",             "GALOIS A"),
    ("sql-physical-router",             "GALOIS F"),
    ("sql-all-pushdown",                "GALOIS A"),

    # --- BASELINES ---
    ("nl-json",                         "NL"),
    ("nl-dice",                         "NL"),
    ("sql-json",                        "SQL"),
    ("sql-structured",                  "SQL"),
    ("sql-dice",                        "SQL"),

    # --- OTHERS ---
    ("palimpzest",                      "PZ"),
]

# 2. COLOR PALETTE
PALETTE = {
    "NL":        "#0099cc", # Blue
    "SQL":       "#9966cc", # Purple
    "GALOIS WO": "#d580a8", # Pink
    "GALOIS A":  "#fdb462", # Orange/Yellow
    "GALOIS F":  "#fb8072", # Salmon/Red
    "PZ":        "#8dd3c7", # Teal
    "Other":     "#7f7f7f"  # Grey
}

# 3. DATASET TO COMPLEXITY MAPPING
COMPLEXITY_MAP = {
    "FLIGHT-2":   "SP2",
    "FLIGHT-4":   "SP2>",
    "PRESIDENTS": "DIST",
    "MOVIES":     "AGGR",
    "GEO":        "G/O",
    "WORLD":      "JOIN",
    "FORTUNE":    "RAG",
    "PREMIER":    "RAG"
}

# ==========================================
# PART 1: METRIC CALCULATION LOGIC
# ==========================================

_million = re.compile(r'(\d+(?:\.\d+)?)\s*(million|m)\b', re.I)
_billion = re.compile(r'(\d+(?:\.\d+)?)\s*(billion|b)\b', re.I)
_thousand = re.compile(r'(\d+(?:\.\d+)?)\s*(thousand|k)\b', re.I)
_numeric = re.compile(r'^-?\d+(\.\d+)?$')

def norm(cell_as_string: Any) -> str:
    s = str(cell_as_string).lower().strip()
    s2 = s.replace(",", "")
    m = _million.search(s2)
    if m: return f"{float(m.group(1))*1_000_000:.0f}"
    m = _billion.search(s2)
    if m: return f"{float(m.group(1))*1_000_000_000:.0f}"
    m = _thousand.search(s2)
    if m: return f"{float(m.group(1))*1_000:.0f}"
    if _numeric.match(s2):
        v = float(s2)
        return f"{int(v)}" if v.is_integer() else f"{v:.2f}"
    return s.replace("\n", " ").strip()

def _parse_table(obj: Any) -> Tuple[List[str], List[List[Any]], List[float]]:
    """Returns cols, rows, AND row_confidences if present."""
    row_confidences = []

    if isinstance(obj, dict):
        if "result_set" in obj:
            return _parse_table(obj["result_set"])

        if "data" in obj and isinstance(obj["data"], list):
            rows = []
            cols = []
            if obj["data"]:
                if isinstance(obj["data"][0], dict):
                    cols = sorted(obj["data"][0].keys())
                    cols = [c for c in cols if c != "logprob"]

                for item in obj["data"]:
                    conf = item.get("logprob", item.get("confidence", 0.0))
                    row_confidences.append(float(conf))

                    if isinstance(item, dict):
                        rows.append([item.get(c, "") for c in cols])
                    elif isinstance(item, list):
                        rows.append(item)
            return cols, rows, row_confidences

    if isinstance(obj, list):
        if not obj: return [], [], []

        if isinstance(obj[0], dict):
            cols = sorted([k for k in obj[0].keys() if k not in ["logprob", "confidence"]])
            rows = []
            for item in obj:
                conf = item.get("logprob", item.get("confidence", 0.0))
                row_confidences.append(float(conf))
                rows.append([item.get(c, "") for c in cols])
            return cols, rows, row_confidences

        if isinstance(obj[0], list):
            cols = [f"col_{i}" for i in range(len(obj[0]))]
            return cols, obj, [0.0]*len(obj)

    return [], [], []

def load_file(path: Path) -> Tuple[List[List[Any]], Optional[float], List[float]]:
    if not path.exists(): return [], None, []
    try:
        if path.suffix == ".csv":
            with open(path, "r", encoding="utf-8-sig") as f:
                reader = csv.reader(f)
                rows = list(reader)
                data_rows = rows[1:] if len(rows) > 1 else []
                return data_rows, None, [0.0]*len(data_rows)

        if path.suffix == ".json":
            with open(path, "r", encoding="utf-8") as f: data = json.load(f)
            _, rows, confs = _parse_table(data)
            tokens = data.get("tokens") if isinstance(data, dict) else None
            if len(confs) != len(rows): confs = [0.0] * len(rows)
            return rows, tokens, confs
    except: pass
    return [], None, []

def calculate_metrics(gt_rows: List[List[Any]], sub_rows: List[List[Any]]) -> Dict[str, float]:
    gt_norm = [tuple(norm(c) for c in r) for r in gt_rows]
    sub_norm = [tuple(norm(c) for c in r) for r in sub_rows]

    # Initialize matches to 0 to prevent UnboundLocalError
    matches = 0

    if not gt_norm and not sub_norm:
        prec, rec = 1.0, 1.0
    elif not gt_norm:
        prec, rec = 0.0, 1.0
    elif not sub_norm:
        prec, rec = 1.0, 0.0
    else:
        gt_c, sub_c = Counter(gt_norm), Counter(sub_norm)
        matches = sum(min(c, sub_c[row]) for row, c in gt_c.items())
        prec = matches / len(sub_norm)
        rec = matches / len(gt_norm)

    f1_score = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

    # Calculate Tuple Constraint (matches / len(gt))
    # If gt is empty, check if sub is empty (1.0) else 0.0
    if gt_norm:
        tcon = matches / len(gt_norm)
    else:
        tcon = 1.0 if not sub_norm else 0.0

    # Calculate Cardinality
    len_gt = len(gt_rows)
    len_sub = len(sub_rows)
    if len_gt == 0 and len_sub == 0:
        card = 1.0
    elif len_gt == 0 or len_sub == 0:
        card = 0.0
    else:
        card = min(len_gt, len_sub) / max(len_gt, len_sub)

    avg_score = (f1_score + card + tcon) / 3.0

    return {
        "AVG-Score": avg_score,
        "Precision": prec,
        "Recall": rec
    }

# ==========================================
# PART 2: MAIN LOADING LOGIC
# ==========================================

def load_all_data(ground_root: Path, sub_root: Path, model_filter: str, mapping: List[Tuple[str, str]]) -> pd.DataFrame:
    records = []
    print(f"Scanning: {sub_root}")

    for system_dir in sub_root.iterdir():
        if not system_dir.is_dir(): continue
        if model_filter and model_filter not in system_dir.name: continue

        sys_label = "Other"
        for substring, label in mapping:
            if substring in system_dir.name:
                sys_label = label
                break

        tau_val = None
        match = re.search(r"tau[-_]?(\d+\.?\d*)", system_dir.name)
        if match:
            try: tau_val = float(match.group(1))
            except: pass

        for dataset_dir in system_dir.iterdir():
            if not dataset_dir.is_dir(): continue

            dname = dataset_dir.name
            gt_dir = None
            for g in ground_root.iterdir():
                if g.name.upper() == dname.upper():
                    gt_dir = g; break

            if not gt_dir: continue
            complexity = COMPLEXITY_MAP.get(dname.upper(), "Other")

            for sub_file in dataset_dir.glob("*.json"):
                qid = sub_file.stem
                gt_file = gt_dir / f"{qid}.json"
                if not gt_file.exists(): gt_file = gt_dir / f"{qid}.csv"
                if not gt_file.exists(): gt_file = gt_dir / f"{qid.upper()}.json"
                if not gt_file.exists(): continue

                sub_rows, tokens, row_logprobs = load_file(sub_file)
                gt_rows, _, _ = load_file(gt_file)

                metrics = calculate_metrics(gt_rows, sub_rows)

                records.append({
                    "System": sys_label,
                    "Dataset": dname,
                    "Complexity": complexity,
                    "Query": qid,
                    "AVG-Score": metrics["AVG-Score"],
                    "Tokens (M)": (tokens / 1_000_000.0) if tokens else 0.0,
                    "Tau": tau_val,
                    "Row_Logprobs": row_logprobs,
                    "Row_Data": sub_rows,
                    "GT_Data": gt_rows
                })
    return pd.DataFrame(records)

# ==========================================
# PART 3: PLOTTING
# ==========================================

def plot_figures(df: pd.DataFrame):
    if df.empty: return
    sns.set_theme(style="whitegrid", font_scale=1.1)
    plt.rcParams["font.family"] = "sans-serif"

    present_systems = sorted(df["System"].unique())
    current_palette = {s: PALETTE.get(s, "#7f7f7f") for s in present_systems}

    # --- Fig 8: Quality ---
    print("Generating Fig 8 (Quality)...")
    plt.figure(figsize=(10, 6))
    order = ["SP2", "SP2>", "DIST", "AGGR", "G/O", "JOIN"]
    order = [c for c in order if c in df["Complexity"].unique()]
    if not order: order = sorted(df["Complexity"].unique())

    sns.lineplot(data=df, x="Complexity", y="AVG-Score", hue="System", style="System",
                 markers=True, dashes=False, palette=current_palette, hue_order=present_systems,
                 linewidth=2.5, markersize=9, err_style=None)
    plt.ylim(0, 1.05); plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
    plt.title("Fig 8: Quality vs Complexity"); plt.tight_layout()
    plt.savefig("fig_8_quality.png", dpi=300)

    # --- Fig 9: Cost ---
    print("Generating Fig 9 (Cost)...")
    plt.figure(figsize=(10, 6))
    df_cost = df[df["System"] != "GALOIS WO"]
    cost_systems = sorted(df_cost["System"].unique())
    cost_palette = {s: current_palette.get(s, "#7f7f7f") for s in cost_systems}

    sns.lineplot(data=df_cost, x="Complexity", y="Tokens (M)", hue="System", style="System",
                 markers=True, dashes=False, palette=cost_palette, hue_order=cost_systems,
                 linewidth=2.5, markersize=9, err_style=None)
    plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
    plt.title("Fig 9: Cost vs Complexity"); plt.tight_layout()
    plt.savefig("fig_9_costs.png", dpi=300)

    # --- Fig 11: Datasets ---
    print("Generating Fig 11 (Datasets)...")
    plt.figure(figsize=(12, 6))
    df_bar = pd.concat([
        df.groupby(["System", "Dataset"])["AVG-Score"].mean().reset_index(),
        df.groupby(["System"])["AVG-Score"].mean().reset_index().assign(Dataset="All")
    ], ignore_index=True)

    std_order = ["GALOIS A", "GALOIS F", "NL", "SQL", "GALOIS WO", "Other"]
    hue_order = [s for s in std_order if s in present_systems] + [s for s in present_systems if s not in std_order]

    sns.barplot(data=df_bar, x="Dataset", y="AVG-Score", hue="System",
                palette=current_palette, hue_order=hue_order, edgecolor="black", linewidth=0.8)
    plt.ylim(0, 1.0); plt.legend(ncol=len(hue_order), loc='upper center', bbox_to_anchor=(0.5, -0.15))
    plt.title("Fig 11: Score per Dataset"); plt.tight_layout()
    plt.savefig("fig_11_datasets.png", dpi=300)

    # --- Fig 10: Tau (Conditional) ---
    if df["Tau"].notnull().any():
        print("Generating Fig 10 (Tau Selection)...")
        plt.figure(figsize=(8, 5))
        df_tau = df[df["Tau"].notnull()]
        df_tau_agg = df_tau.groupby(["System", "Tau"])["AVG-Score"].mean().reset_index()
        sns.lineplot(data=df_tau_agg, x="Tau", y="AVG-Score", hue="System",
                     palette=current_palette, marker="X", markersize=10, linewidth=2.5)
        plt.title("Fig. 10: Tau Selection"); plt.xlim(1.0, 0.0)
        plt.tight_layout(); plt.savefig("fig_10_tau.png", dpi=300)
    else:
        print("Skipping Fig 10 (No 'tau' data found).")

    # --- Fig 7: Precision/Recall (Conditional) ---
    has_logprobs = df["Row_Logprobs"].apply(lambda x: any(v != 0 for v in x)).any()
    if has_logprobs:
        print("Generating Fig 7 (Confidence Filtering)...")
        pr_curve_data = []
        target_systems = [s for s in present_systems if "GALOIS" in s] or present_systems

        for sys_name in target_systems:
            df_sys = df[df["System"] == sys_name]
            for t in [0.6, 0.7, 0.8, 0.9, 0.99]:
                sys_precs, sys_recs = [], []
                for _, row in df_sys.iterrows():
                    filtered_rows = [
                        r for r, p in zip(row["Row_Data"], row["Row_Logprobs"])
                        if (math.exp(p) if p < 0 else p) >= t
                    ]
                    m = calculate_metrics(row["GT_Data"], filtered_rows)
                    sys_precs.append(m["Precision"])
                    sys_recs.append(m["Recall"])

                if sys_precs:
                    pr_curve_data.append({
                        "System": sys_name, "Threshold": t,
                        "Precision": sum(sys_precs)/len(sys_precs),
                        "Recall": sum(sys_recs)/len(sys_recs)
                    })

        if pr_curve_data:
            df_pr = pd.DataFrame(pr_curve_data)
            plt.figure(figsize=(8, 4))
            df_melt = df_pr.melt(id_vars=["System", "Threshold"], value_vars=["Precision", "Recall"], var_name="Metric", value_name="Score")
            sns.lineplot(data=df_melt, x="Threshold", y="Score", hue="Metric", style="System", markers=True, linewidth=2.5)
            plt.title("Fig. 7: P/R vs Threshold"); plt.tight_layout()
            plt.savefig("fig_7_precision_recall.png", dpi=300)
    else:
        print("Skipping Fig 7 (No logprobs data found).")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ground", required=True)
    parser.add_argument("--submissions", required=True)
    parser.add_argument("--model-filter", default="", help="Substring filter for model name")
    parser.add_argument("--mapping", nargs="*", help="Override mapping: key=value key2=value2")
    args = parser.parse_args()

    active_mapping = DEFAULT_MAPPING
    if args.mapping:
        active_mapping = []
        for item in args.mapping:
            if "=" in item:
                k, v = item.split("=", 1)
                active_mapping.append((k, v))
        print(f"Using CLI Mapping: {active_mapping}")

    df = load_all_data(Path(args.ground), Path(args.submissions), args.model_filter, active_mapping)
    if not df.empty:
        plot_figures(df)
        print("Done. Figures saved.")
    else:
        print("No data found.")