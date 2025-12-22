import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Any, Set, Tuple, List

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# =========================
# CONFIG
# =========================

FOLDER_PATTERN = re.compile(r"galois-f-logprob-([0-9\.]+)-")
TARGET_DATASETS = {"FLIGHT-2", "FLIGHT-4", "GEO", "MOVIES", "PRESIDENTS", "WORLD"}

SUFFIX_MULTIPLIERS = {
    'k': 1e3, 'thousand': 1e3,
    'm': 1e6, 'million': 1e6,
    'b': 1e9, 'billion': 1e9
}


def normalize_cell(x: Any) -> str:
    s = str(x).replace(",", "").strip().lower()

    for suffix, mult in SUFFIX_MULTIPLIERS.items():
        if s.endswith(suffix):
            base = s[:-len(suffix)].strip()
            try:
                return f"{float(base) * mult:.0f}"
            except Exception:
                pass

    try:
        f = float(s)
        return f"{f:.2f}" if "." in s else f"{f:.0f}"
    except Exception:
        return s


# =========================
# LOAD CELLS
# =========================

def load_cells(path: Path) -> Set[str]:
    if not path.exists():
        return set()

    rows: List[List[Any]] = []

    if path.suffix == ".csv":
        with open(path, encoding="utf-8-sig") as f:
            reader = csv.reader(f)
            data = list(reader)
            rows = data[1:] if len(data) > 1 else []

    elif path.suffix == ".json":
        with open(path, encoding="utf-8") as f:
            obj = json.load(f)

        raw = obj.get("result_set", obj) if isinstance(obj, dict) else obj
        raw = raw.get("data", raw) if isinstance(raw, dict) else raw

        if isinstance(raw, list) and raw:
            if isinstance(raw[0], dict):
                keys = sorted(k for k in raw[0] if k not in {"logprob", "confidence"})
                rows = [[r.get(k, "") for k in keys] for r in raw]
            else:
                rows = raw

    return {normalize_cell(c) for r in rows for c in r}


# =========================
# GALOIS CELL SIMILARITY
# =========================

def cells_similar(a: str, b: str) -> bool:
    try:
        av = float(a)
        bv = float(b)
        if av == 0.0:
            return abs(bv) <= 0.1
        return abs((av - bv) / av) <= 0.1
    except Exception:
        pass

    k = int(math.floor(len(a) * 0.1))
    if abs(len(a) - len(b)) > k:
        return False

    # edit distance
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev = dp[0]
        dp[0] = i
        for j, cb in enumerate(b, 1):
            cur = dp[j]
            if ca == cb:
                dp[j] = prev
            else:
                dp[j] = 1 + min(prev, dp[j - 1], dp[j])
            prev = cur
    return dp[-1] <= k


# =========================
# PRECISION / RECALL (FIG.7)
# =========================

def precision_recall_galois(gt: Set[str], pr: Set[str]) -> Tuple[float, float]:
    if not gt and not pr:
        return 1.0, 1.0
    if not pr:
        return 1.0, 0.0
    if not gt:
        return 0.0, 1.0

    p_count = sum(1 for pc in pr if any(cells_similar(gc, pc) for gc in gt))
    r_count = sum(1 for gc in gt if any(cells_similar(gc, pc) for pc in pr))

    return p_count / len(pr), r_count / len(gt)


# =========================
# MAIN
# =========================

def get_threshold(name: str) -> float:
    m = FOLDER_PATTERN.search(name)
    return float(m.group(1)) if m else -1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submissions", required=True, type=Path)
    ap.add_argument("--ground", required=True, type=Path)
    ap.add_argument("--out", default="fig_7_pr.png", type=Path)
    args = ap.parse_args()

    records = []

    print(f"[SCAN] submissions root: {args.submissions.resolve()}")
    print(f"[SCAN] ground root:      {args.ground.resolve()}")

    for sys_dir in sorted(args.submissions.iterdir()):
        if not sys_dir.is_dir():
            continue

        threshold = get_threshold(sys_dir.name)
        if threshold < 0:
            continue

        print(f"[THRESHOLD] {threshold:.3f}  <- {sys_dir.name}")

        for ds_dir in sorted(sys_dir.iterdir()):
            if not ds_dir.is_dir():
                continue

            dname = ds_dir.name.upper()
            if dname not in TARGET_DATASETS:
                continue

            gt_dir = next((d for d in args.ground.iterdir()
                           if d.is_dir() and d.name.upper() == dname), None)
            if not gt_dir:
                continue

            print(f"  [DATASET] {dname}")

            for pred_file in sorted(ds_dir.glob("*.json")):
                qid = pred_file.stem
                gt_file = gt_dir / f"{qid}.json"
                if not gt_file.exists():
                    gt_file = gt_dir / f"{qid}.csv"
                if not gt_file.exists():
                    continue

                gt_cells = load_cells(gt_file)
                pr_cells = load_cells(pred_file)

                prec, rec = precision_recall_galois(gt_cells, pr_cells)

                records.append({
                    "Threshold": threshold,
                    "Precision": prec,
                    "Recall": rec
                })

    df = pd.DataFrame(records)
    if df.empty:
        print("[ERROR] Nessun dato raccolto")
        return

    df_agg = df.groupby("Threshold")[["Precision", "Recall"]].mean().reset_index()
    print("\n[AGGREGATED]")
    print(df_agg.to_string(index=False))

    df_melt = df_agg.melt(id_vars="Threshold", var_name="Metric", value_name="Score")

    sns.set_theme(style="whitegrid", font_scale=1.1)
    plt.figure(figsize=(8, 5))

    sns.lineplot(
        data=df_melt,
        x="Threshold",
        y="Score",
        hue="Metric",
        style="Metric",
        markers=True,
        dashes=False,
        linewidth=2.5
    )

    plt.ylim(0.0, 1.05)
    plt.xlabel("$p$ threshold")
    plt.ylabel("Score")
    plt.title("Fig. 7: Precision and Recall vs Logprob Threshold ($p$)")
    plt.tight_layout()
    plt.savefig(args.out, dpi=300)

    print(f"\n[OK] Plot saved to {args.out.resolve()}")


if __name__ == "__main__":
    main()
