import argparse
import re
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path

# IMPORT FUNZIONI DI BASSO LIVELLO PER P/R MANUALE
from galois_metrics_optimized import (
    read_table_file,
    read_submission_file,
    cells_set,
    _cells_similar_default
)

FOLDER_PATTERN = re.compile(r"galois-f-logprob-([0-9\.]+)-")
TARGET_DATASETS = {"FLIGHT-2", "FLIGHT-4", "GEO", "MOVIES", "PRESIDENTS", "WORLD"}


def get_threshold(name: str):
    m = FOLDER_PATTERN.search(name)
    return float(m.group(1)) if m else -1.0


def calculate_pr(gt_cols, gt_rows, pr_cols, pr_rows):
    # Usa cells_set (normalizzazione e flattening)
    gt = list(cells_set(gt_cols, gt_rows))
    pr = list(cells_set(pr_cols, pr_rows))

    if not gt and not pr: return 1.0, 1.0
    if not pr: return 1.0, 0.0  # Standard paper interpretation: if prediction empty, Prec=1 (no false positives), Recall=0
    if not gt: return 0.0, 1.0

    # Precision: quante celle PR matchano almeno una cella GT
    p_count = 0
    for rc in pr:
        if any(_cells_similar_default(ec, rc) for ec in gt):
            p_count += 1
    precision = p_count / len(pr)

    # Recall: quante celle GT matchano almeno una cella PR
    r_count = 0
    for ec in gt:
        if any(_cells_similar_default(ec, rc) for rc in pr):
            r_count += 1
    recall = r_count / len(gt)

    return precision, recall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submissions", required=True, type=Path)
    ap.add_argument("--ground", required=True, type=Path)
    ap.add_argument("--out", default="fig_7_pr.png", type=Path)
    args = ap.parse_args()

    records = []
    for sys_dir in sorted(args.submissions.iterdir()):
        if not sys_dir.is_dir(): continue
        threshold = get_threshold(sys_dir.name)
        if threshold < 0: continue

        for ds_dir in sorted(sys_dir.iterdir()):
            if not ds_dir.is_dir() or ds_dir.name.upper() not in TARGET_DATASETS: continue

            gt_dir = next((d for d in args.ground.iterdir() if d.name.upper() == ds_dir.name.upper()), None)
            if not gt_dir: continue

            for pred in sorted(ds_dir.glob("*.json")):
                gt = gt_dir / f"{pred.stem}.json"
                if not gt.exists(): gt = gt_dir / f"{pred.stem}.csv"
                if not gt.exists(): continue

                # --- USO FUNZIONI CORRETTE ---
                gt_c, gt_r = read_table_file(gt)
                pr_c, pr_r, _, _ = read_submission_file(pred)

                p, r = calculate_pr(gt_c, gt_r, pr_c, pr_r)
                records.append({"Threshold": threshold, "Precision": p, "Recall": r})

    if not records: return print("No data.")
    df = pd.DataFrame(records).groupby("Threshold")[["Precision", "Recall"]].mean().reset_index()
    dfm = df.melt(id_vars="Threshold", var_name="Metric", value_name="Score")

    sns.set_theme(style="whitegrid", font_scale=1.1)
    plt.figure(figsize=(8, 5))
    sns.lineplot(data=dfm, x="Threshold", y="Score", hue="Metric", style="Metric", markers=True, dashes=False,
                 linewidth=2.5)
    plt.ylim(0.0, 1.05)
    plt.tight_layout()
    plt.savefig(args.out, dpi=300)


if __name__ == "__main__":
    main()