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

SCENARIOS = [
    ("1 textual", lambda t, n: t == 1 and n == 0),
    (">1 textual", lambda t, n: t > 1 and n == 0),
    (">1 text., 1 numer.", lambda t, n: t > 1 and n == 1),
    (">1 text., >1 numer.", lambda t, n: t > 1 and n > 1),
    ("1 numerical", lambda t, n: t == 0 and n == 1),
    (">1 numerical", lambda t, n: t == 0 and n > 1),
]

THEIRS_TABLE_8 = {
    "1 textual": {"NL": 0.319, "SQL": 0.600, "GALOIS WO": 0.566, "GALOIS A": 0.674, "GALOIS F": 0.699},
    ">1 textual": {"NL": 0.283, "SQL": 0.565, "GALOIS WO": 0.577, "GALOIS A": 0.647, "GALOIS F": 0.695},
    ">1 text., 1 numer.": {"NL": 0.264, "SQL": 0.527, "GALOIS WO": 0.528, "GALOIS A": 0.619, "GALOIS F": 0.633},
    ">1 text., >1 numer.": {"NL": 0.222, "SQL": 0.384, "GALOIS WO": 0.479, "GALOIS A": 0.530, "GALOIS F": 0.539},
    "1 numerical": {"NL": 0.260, "SQL": 0.545, "GALOIS WO": 0.486, "GALOIS A": 0.500, "GALOIS F": 0.517},
    ">1 numerical": {"NL": 0.223, "SQL": 0.455, "GALOIS WO": 0.532, "GALOIS A": 0.459, "GALOIS F": 0.512},
}


def get_system_label(folder):
    if MODEL_FILTER not in folder: return None
    for k, v in SYSTEM_MAPPING.items():
        if v in folder: return k
    return None


def cell_2x2(ours, theirs):
    if theirs is None: return r"\begin{tabular}{@{}cc@{}} %.3f & N/A \\ N/A & N/A \end{tabular}" % ours
    da, dp = ours - theirs, ((ours - theirs) / theirs * 100) if theirs != 0 else 0.0
    return r"\begin{tabular}{@{}cc@{}} %.3f & %.3f \\ %+.3f & %+.1f\%% \end{tabular}" % (ours, theirs, da, dp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submissions", required=True, type=Path)
    ap.add_argument("--ground", required=True, type=Path)
    ap.add_argument("--conditions_csv", required=True, type=Path)
    args = ap.parse_args()

    cond_df = pd.read_csv(args.conditions_csv)
    cond_df['dataset'] = cond_df['dataset'].str.lower()

    gt_roots = {d.name.lower(): d for d in args.ground.iterdir() if d.is_dir()}
    all_runs = []

    for sys_dir in args.submissions.iterdir():
        label = get_system_label(sys_dir.name)
        if not label: continue

        for ds_dir in sys_dir.iterdir():
            if not ds_dir.is_dir(): continue
            dname = ds_dir.name.lower()
            gt_root = gt_roots.get(dname)
            if not gt_root: continue

            for pred in ds_dir.glob("*.json"):
                gt = gt_root / pred.name
                if not gt.exists(): gt = gt.with_suffix(".csv")
                if not gt.exists(): continue

                gt_c, gt_r = read_table_file(gt)
                pr_c, pr_r, _, _ = read_submission_file(pred)

                score = (f1_cell_similarity(gt_c, gt_r, pr_c, pr_r) + cardinality(gt_r, pr_r) + tuple_constraint(gt_r,
                                                                                                                 pr_r)) / 3.0
                all_runs.append({"System": label, "Dataset": dname, "Query": pred.stem, "Score": score})

    if not all_runs: return print("No data.")

    df = pd.DataFrame(all_runs).groupby(["System", "Dataset", "Query"])["Score"].mean().reset_index()
    merged = df.merge(cond_df, left_on=["Dataset", "Query"], right_on=["dataset", "query_id"])

    print("\n" + r"\begin{table}[h]")
    print(r"\caption{Quality results regarding Table 8 categories.}")
    print(r"\label{tab:where}")
    print(r"\begin{adjustwidth}{-1.5cm}{-1.5cm}")
    print(r"\centering")
    print(r"\begin{tabular}{|l|" + "c|" * len(SYSTEMS_ORDER) + "}")
    print(r"\hline Condition(s) & " + " & ".join(SYSTEMS_ORDER) + r" \\ \hline")

    for name, rule in SCENARIOS:
        sub = merged[merged.apply(lambda r: rule(r.textual_conditions, r.numerical_conditions), axis=1)]
        means = sub.groupby("System")["Score"].mean().to_dict()
        cells = [cell_2x2(means.get(s, 0.0), THEIRS_TABLE_8.get(name, {}).get(s)) for s in SYSTEMS_ORDER]
        print(name + " & " + " & ".join(cells) + r" \\ \hline")

    print(r"\end{tabular}")
    print(r"\end{adjustwidth}")
    print(r"\end{table}")


if __name__ == "__main__":
    main()