import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, List, Tuple

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

FOLDER_PATTERN = re.compile(r"galois-f-(.+)-tau-(\d+)$")
TARGET_DATASET = "GEO"

SUFFIX_MULTIPLIERS = {
    "k": 1e3, "thousand": 1e3,
    "m": 1e6, "million": 1e6,
    "b": 1e9, "billion": 1e9,
}


def normalize_cell(x: Any) -> str:
    s = str(x).strip().lower().replace(",", "")
    for suf, mul in SUFFIX_MULTIPLIERS.items():
        if s.endswith(suf):
            base = s[:-len(suf)].strip()
            if base.replace(".", "", 1).isdigit():
                try:
                    return f"{float(base) * mul:.0f}"
                except ValueError:
                    pass
    if s.replace(".", "", 1).isdigit() or (s.startswith("-") and s[1:].replace(".", "", 1).isdigit()):
        try:
            f = float(s)
            return f"{int(f)}" if f.is_integer() else f"{f:.2f}"
        except ValueError:
            pass
    return s


def load_table(path: Path) -> List[List[str]]:
    if not path.exists():
        return []

    rows = []
    if path.suffix == ".csv":
        with open(path, encoding="utf-8-sig") as f:
            rows = list(csv.reader(f))[1:]
    elif path.suffix == ".json":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        raw = data.get("result_set", data.get("data", [])) if isinstance(data, dict) else data
        if isinstance(raw, dict):
            raw = raw.get("data", [])
        if not isinstance(raw, list) or not raw:
            return []
        if isinstance(raw[0], dict):
            keys = sorted(k for k in raw[0] if k not in {"logprob", "confidence"})
            rows = [[str(r.get(k, "")) for k in keys] for r in raw]
        else:
            rows = [[str(c) for c in r] for r in raw]

    return [[normalize_cell(c) for c in r] for r in rows]


def calculate_avg_score(gt: List[List[str]], sub: List[List[str]]) -> float:
    if not gt and not sub:
        return 1.0
    if not gt or not sub:
        card = 0.0 if gt or sub else 1.0
        return card / 3.0

    card = min(len(gt), len(sub)) / max(len(gt), len(sub))

    gt_cells = {c for r in gt for c in r}
    sub_cells = {c for r in sub for c in r}

    inter = len(gt_cells & sub_cells)
    p = inter / len(sub_cells) if sub_cells else 0.0
    r = inter / len(gt_cells) if gt_cells else 0.0
    f1 = (2 * p * r / (p + r)) if (p + r) else 0.0

    gt_cnt = Counter(map(tuple, gt))
    sub_cnt = Counter(map(tuple, sub))
    tcon = sum(1 for k, v in gt_cnt.items() if sub_cnt.get(k) == v) / len(gt_cnt)

    return (f1 + card + tcon) / 3.0


def parse_folder(name: str) -> Tuple[str, float] | Tuple[None, None]:
    m = FOLDER_PATTERN.search(name)
    if not m:
        return None, None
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

    print(f"[SCAN] submissions root: {args.submissions.resolve()}")
    print(f"[SCAN] ground root:      {args.ground.resolve()}")

    gt_root = next((d for d in args.ground.iterdir()
                    if d.is_dir() and d.name.upper() == TARGET_DATASET), None)
    if not gt_root:
        print(f"[ERROR] Ground dataset {TARGET_DATASET} not found")
        return

    print(f"[GROUND] Using dataset: {gt_root.name}")

    rows = []

    for sys_dir in sorted(args.submissions.iterdir()):
        if not sys_dir.is_dir():
            continue

        model, tau = parse_folder(sys_dir.name)
        if not model:
            print(f"[SKIP] folder (no match): {sys_dir.name}")
            continue

        print(f"[MODEL] {model}  tau={tau:.2f}  <- {sys_dir.name}")

        ds_dir = next((d for d in sys_dir.iterdir()
                       if d.is_dir() and d.name.upper() == TARGET_DATASET), None)
        if not ds_dir:
            print(f"  [SKIP] dataset {TARGET_DATASET} not found")
            continue

        print(f"  [DATASET] {TARGET_DATASET}")

        for pred in sorted(ds_dir.glob("*.json")):
            gt = gt_root / f"{pred.stem}.json"
            if not gt.exists():
                gt = gt_root / f"{pred.stem}.csv"
            if not gt.exists():
                continue

            score = calculate_avg_score(load_table(gt), load_table(pred))
            # print(f"    [QUERY] {pred.stem}  score={score:.4f}")

            rows.append({
                "Model": model,
                "Tau": tau,
                "Score": score
            })

    if not rows:
        print("[ERROR] No data collected")
        return

    df = pd.DataFrame(rows).groupby(["Model", "Tau"], as_index=False)["Score"].mean()
    best = df.loc[df.groupby("Model")["Score"].idxmax()]

    sns.set_theme(style="whitegrid", font_scale=1.1)
    plt.figure(figsize=(10, 5))

    sns.lineplot(
        data=df, x="Tau", y="Score",
        hue="Model", style="Model",
        markers=True, dashes=False, linewidth=2.5
    )
    sns.scatterplot(
        data=best, x="Tau", y="Score",
        color="black", marker="X", s=100, zorder=10
    )

    plt.title(f"Fig 10. $\\tau$ ({TARGET_DATASET})")
    plt.xlabel("$\\tau$")
    plt.ylabel("AVG-Score")
    plt.xlim(-0.05, 1.05)

    y_min = df["Score"].min()
    y_max = df["Score"].max()
    plt.ylim(max(0, y_min - 0.1), min(1.05, y_max + 0.1))
    plt.gca().invert_xaxis()

    h, l = plt.gca().get_legend_handles_labels()
    uniq = dict(zip(l, h))
    plt.legend(uniq.values(), uniq.keys(),
               bbox_to_anchor=(1.02, 1), loc="upper left")

    plt.tight_layout()
    plt.savefig(args.out, dpi=300)
    print(f"\n[OK] Plot saved to {args.out.resolve()}")


if __name__ == "__main__":
    main()
