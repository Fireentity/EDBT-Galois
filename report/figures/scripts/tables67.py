import argparse
import pandas as pd
from pathlib import Path
from galois_metrics_optimized import (
    read_table_file, read_submission_file,
    f1_cell_similarity, cardinality, tuple_constraint
)

SYSTEM_MAPPING = {"NL": "nl", "SQL": "sql", "GALOIS WO": "galois-wo", "GALOIS A": "galois-a", "GALOIS S": "galois-s",
                  "GALOIS F": "galois-f"}
SYSTEMS_ORDER = ["NL", "SQL", "GALOIS WO", "GALOIS A", "GALOIS S", "GALOIS F"]
MODEL_FILTER = "llama-3-3-70b"

GROUPS_TABLE_6 = {"Presidents-Usa": [f"query{i}" for i in range(14, 27)],
                  "Presidents-Venezuela": [f"query{i}" for i in range(1, 14)]}
GROUPS_TABLE_7 = {
    "Recent": ["query8", "query10", "query13", "query18", "query21", "query24", "query26"],
    "Past": ["query11", "query12", "query23", "query25"],
    "All-Time": ["query1", "query2", "query3", "query4", "query5", "query6", "query7", "query9", "query14", "query15",
                 "query16", "query17", "query19", "query20", "query22"]
}

THEIRS_TABLE_6 = {
    "Presidents-Usa": {"NL": 0.263, "SQL": 0.546, "GALOIS WO": 0.733, "GALOIS A": 0.782, "GALOIS F": 0.862},
    "Presidents-Venezuela": {"NL": 0.203, "SQL": 0.285, "GALOIS WO": 0.411, "GALOIS A": 0.425, "GALOIS F": 0.482},
}
THEIRS_TABLE_7 = {
    "Recent": {"NL": 0.209, "SQL": 0.398, "GALOIS WO": 0.531, "GALOIS A": 0.584, "GALOIS F": 0.623},
    "Past": {"NL": 0.171, "SQL": 0.305, "GALOIS WO": 0.469, "GALOIS A": 0.518, "GALOIS F": 0.548},
    "All-Time": {"NL": 0.325, "SQL": 0.562, "GALOIS WO": 0.703, "GALOIS A": 0.722, "GALOIS F": 0.857},
}


def cell_2x2(ours, theirs):
    if theirs is None: return r"\begin{tabular}{@{}cc@{}} %.3f & N/A \\ N/A & N/A \end{tabular}" % ours
    da, dp = ours - theirs, ((ours - theirs) / theirs * 100) if theirs != 0 else 0.0
    return r"\begin{tabular}{@{}cc@{}} %.3f & %.3f \\ %+.3f & %+.1f\%% \end{tabular}" % (ours, theirs, da, dp)


def print_table(df, theirs_map, caption, label):
    print(r"\begin{table}[h]")
    print(rf"\caption{{{caption}}}")
    print(rf"\label{{{label}}}")
    print(r"\begin{adjustwidth}{-1.5cm}{-1.5cm}")
    print(r"\centering")
    print(r"\begin{tabular}{|l|" + "c|" * len(SYSTEMS_ORDER) + "}")
    print(r"\hline Dataset & " + " & ".join(SYSTEMS_ORDER) + r" \\ \hline")
    for row_name in theirs_map.keys():
        cells = [cell_2x2(df.get(row_name, {}).get(s, 0.0), theirs_map[row_name].get(s)) for s in SYSTEMS_ORDER]
        print(f"{row_name} & " + " & ".join(cells) + r" \\ \hline")
    print(r"\end{tabular}")
    print(r"\end{adjustwidth}")
    print(r"\end{table}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submissions", required=True, type=Path)
    ap.add_argument("--ground", required=True, type=Path)
    args = ap.parse_args()

    gt_root = next((d for d in args.ground.iterdir() if d.is_dir() and "PRESIDENTS" in d.name.upper()), None)
    if not gt_root: return print("GT Presidents not found")

    records = []
    for sys_dir in args.submissions.iterdir():
        lbl = None
        if "llama-3-3-70b" in sys_dir.name:
            for k, v in SYSTEM_MAPPING.items():
                if v in sys_dir.name: lbl = k
        if not lbl: continue

        ds_dir = next((d for d in sys_dir.iterdir() if d.is_dir() and "PRESIDENTS" in d.name.upper()), None)
        if not ds_dir: continue

        for pred in ds_dir.glob("*.json"):
            gt = gt_root / pred.name
            if not gt.exists(): gt = gt.with_suffix(".csv")
            if not gt.exists(): continue

            gt_c, gt_r = read_table_file(gt)
            pr_c, pr_r, _, _ = read_submission_file(pred)
            sc = (f1_cell_similarity(gt_c, gt_r, pr_c, pr_r) + cardinality(gt_r, pr_r) + tuple_constraint(gt_r,
                                                                                                          pr_r)) / 3.0
            records.append({"System": lbl, "Query": pred.stem, "Score": sc})

    df = pd.DataFrame(records)

    m6 = {grp: df[df["Query"].isin(qs)].groupby("System")["Score"].mean().to_dict() for grp, qs in
          GROUPS_TABLE_6.items()}
    print_table(m6, THEIRS_TABLE_6, "Quality Results (Rarity).", "tab:rarity")

    m7 = {grp: df[df["Query"].isin(qs)].groupby("System")["Score"].mean().to_dict() for grp, qs in
          GROUPS_TABLE_7.items()}
    print_table(m7, THEIRS_TABLE_7, "Quality Results (Temporal).", "tab:temporal")


if __name__ == "__main__":
    main()