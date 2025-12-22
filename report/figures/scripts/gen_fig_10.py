import argparse
import re
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path

# IMPORT CORRETTI DA SCRIPT OTTIMIZZATO
from galois_metrics_optimized import (
    read_table_file,
    read_submission_file,
    f1_cell_similarity,
    cardinality,
    tuple_constraint
)

FOLDER_PATTERN = re.compile(r"galois-f-(.+)-tau-(\d+)$")
TARGET_DATASET = "GEO"


def parse_folder(name: str):
    m = FOLDER_PATTERN.search(name)
    if not m: return None, None
    mod, t = m.groups()
    tau = 0.99 if int(t) == 99 else int(t) / 10.0
    mod = mod.replace("-instruct", "").replace("-fp8", "").upper()
    if "LLAMA-3-3-70B" in mod:
        mod = "LLAMA 70B"
    elif "GRANITE-3-3-8B" in mod:
        mod = "GRANITE 8B"
    elif "MISTRAL" in mod:
        mod = "MISTRAL"
    return mod, tau


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submissions", required=True, type=Path)
    ap.add_argument("--ground", required=True, type=Path)
    ap.add_argument("--out", type=Path, default="fig_10_tau.png")
    args = ap.parse_args()

    gt_root = next((d for d in args.ground.iterdir() if d.is_dir() and d.name.upper() == TARGET_DATASET), None)
    if not gt_root: return print(f"GT for {TARGET_DATASET} not found")

    rows = []

    for sys_dir in sorted(args.submissions.iterdir()):
        if not sys_dir.is_dir(): continue
        model, tau = parse_folder(sys_dir.name)
        if not model: continue

        ds_dir = next((d for d in sys_dir.iterdir() if d.is_dir() and d.name.upper() == TARGET_DATASET), None)
        if not ds_dir: continue

        for pred in sorted(ds_dir.glob("*.json")):
            gt = gt_root / f"{pred.stem}.json"
            if not gt.exists(): gt = gt_root / f"{pred.stem}.csv"
            if not gt.exists(): continue

            # --- USO FUNZIONI CORRETTE ---
            gt_c, gt_r = read_table_file(gt)
            pr_c, pr_r, _, _ = read_submission_file(pred)

            f1 = f1_cell_similarity(gt_c, gt_r, pr_c, pr_r)
            card = cardinality(gt_r, pr_r)
            tcon = tuple_constraint(gt_r, pr_r)

            score = (f1 + card + tcon) / 3.0

            rows.append({"Model": model, "Tau": tau, "Score": score})

    if not rows: return
    df = pd.DataFrame(rows).groupby(["Model", "Tau"], as_index=False)["Score"].mean()

    sns.set_theme(style="whitegrid", font_scale=1.1)
    plt.figure(figsize=(10, 5))
    sns.lineplot(data=df, x="Tau", y="Score", hue="Model", style="Model", markers=True, dashes=False, linewidth=2.5)
    plt.title(f"Fig 10. $\\tau$ ({TARGET_DATASET})")
    plt.xlabel("$\\tau$")
    plt.ylabel("AVG-Score")
    plt.xlim(-0.05, 1.05)
    plt.ylim(max(0, df["Score"].min() - 0.1), min(1.05, df["Score"].max() + 0.1))
    plt.gca().invert_xaxis()
    plt.tight_layout()
    plt.savefig(args.out, dpi=300)


if __name__ == "__main__":
    main()