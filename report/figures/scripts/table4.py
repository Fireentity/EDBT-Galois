import argparse
import pandas as pd
from pathlib import Path

# IMPORTIAMO LE FUNZIONI DAL TUO SCRIPT OTTIMIZZATO (NOMI CORRETTI)
from galois_metrics_optimized import (
    read_table_file,
    read_submission_file,
    f1_cell_similarity,
    cardinality,
    tuple_constraint
)

# --- CONFIGURAZIONE ---
SYSTEM_MAPPING = {"NO-PUSH": "galois-wo", "Galois A": "galois-a", "Galois F": "galois-f"}
SYSTEMS_ORDER = ["NO-PUSH", "Galois A", "Galois F"]
MODEL_FILTER = "llama-3-3-70b"

THEIRS_TABLE_4 = {
    "AVG-Score": {"NO-PUSH": 0.637, "Galois A": 0.598, "Galois F": 0.708},
    "# TOKENS in M": {"NO-PUSH": 0.175, "Galois A": 0.097, "Galois F": 0.092}
}


def get_system_label(folder_name):
    if MODEL_FILTER not in folder_name: return None
    for k, v in SYSTEM_MAPPING.items():
        if v in folder_name: return k
    return None


def cell_2x2(ours, theirs):
    if theirs is None:
        return r"\begin{tabular}{@{}cc@{}} %.3f & N/A \\ N/A & N/A \end{tabular}" % ours
    diff = ours - theirs
    pct = (diff / theirs * 100) if theirs != 0 else 0.0
    return r"\begin{tabular}{@{}cc@{}} %.3f & %.3f \\ %+.3f & %+.1f\%% \end{tabular}" % (ours, theirs, diff, pct)


def calculate_score_and_tokens(gt_path, pred_path):
    # 1. Caricamento usando le funzioni dell'ottimizzato
    gt_cols, gt_rows = read_table_file(gt_path)
    # read_submission_file restituisce (cols, rows, tokens, time)
    pr_cols, pr_rows, tokens, _ = read_submission_file(pred_path)

    # 2. Calcolo Metriche (Paper Faithful usando le funzioni importate)
    f1 = f1_cell_similarity(gt_cols, gt_rows, pr_cols, pr_rows)
    card = cardinality(gt_rows, pr_rows)
    # Usiamo tuple_constraint (exact match sulle righe normalizzate) come da "strict metric"
    tcon = tuple_constraint(gt_rows, pr_rows)

    avg_score = (f1 + card + tcon) / 3.0
    return avg_score, (tokens if tokens is not None else 0)


def load_valid_queries(csv_path: Path) -> set:
    valid = set()
    try:
        df = pd.read_csv(csv_path)
        df['total_cond'] = df['textual_conditions'] + df['numerical_conditions']
        # Filtro: Solo GEO e Condizioni >= 2
        filtered = df[(df['dataset'].str.lower() == 'geo') & (df['total_cond'] >= 2)]
        for _, row in filtered.iterrows():
            valid.add(row['query_id'])
    except Exception as e:
        print(f"Errore CSV: {e}")
    return valid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submissions", required=True, type=Path)
    ap.add_argument("--ground", required=True, type=Path)
    ap.add_argument("--conditions_csv", required=True, type=Path)
    args = ap.parse_args()

    valid_queries = load_valid_queries(args.conditions_csv)
    print(f"Selected {len(valid_queries)} queries (GEO >= 2 conditions).")

    gt_roots = {d.name.lower(): d for d in args.ground.iterdir() if d.is_dir()}
    all_runs = []

    for sys_dir in args.submissions.iterdir():
        label = get_system_label(sys_dir.name)
        if not label: continue

        run_scores, run_tokens = [], 0
        ds_dir = next((d for d in sys_dir.iterdir() if d.name.lower() == 'geo'), None)
        if not ds_dir: continue
        gt_root = gt_roots.get('geo')
        if not gt_root: continue

        for pred in ds_dir.glob("*.json"):
            if pred.stem not in valid_queries: continue
            gt = gt_root / pred.name
            if not gt.exists(): gt = gt.with_suffix(".csv")
            if not gt.exists(): continue

            score, tks = calculate_score_and_tokens(gt, pred)
            run_scores.append(score)
            run_tokens += tks

        if run_scores:
            all_runs.append({
                "System": label,
                "folder": sys_dir.name,
                "score": sum(run_scores) / len(run_scores),
                "tokens": run_tokens
            })

    if not all_runs: return print("No valid data.")

    df = pd.DataFrame(all_runs)
    grouped = df.groupby("System")[["score", "tokens"]].mean()

    final_data = {}
    for sys in SYSTEMS_ORDER:
        if sys in grouped.index:
            final_data[sys] = {"score": grouped.loc[sys, "score"], "tokens": grouped.loc[sys, "tokens"] / 1e6}
        else:
            final_data[sys] = {"score": 0.0, "tokens": 0.0}

    print("\n" + r"\begin{table}[h]")
    print(
        r"\caption{Impact of the Logical Optimization. Each cell reports a 2$\times$2 sub-table: ours (top-left), theirs (top-right), absolute difference (bottom-left), and percentage difference (bottom-right).}")
    print(r"\label{tab:optimization}")
    print(r"\begin{adjustwidth}{-1.5cm}{-1.5cm}")
    print(r"\centering")
    print(r"\begin{tabular}{|l|" + "c|" * len(SYSTEMS_ORDER) + "}")
    print(r"\hline Metric & " + " & ".join(SYSTEMS_ORDER) + r" \\ \hline")

    row_avg = [cell_2x2(final_data[s]["score"], THEIRS_TABLE_4["AVG-Score"][s]) for s in SYSTEMS_ORDER]
    print("AVG-Score & " + " & ".join(row_avg) + r" \\ \hline")

    row_tok = [cell_2x2(final_data[s]["tokens"], THEIRS_TABLE_4["# TOKENS in M"][s]) for s in SYSTEMS_ORDER]
    print(r"\# TOKENS in M & " + " & ".join(row_tok) + r" \\ \hline")

    print(r"\end{tabular}")
    print(r"\end{adjustwidth}")
    print(r"\end{table}")


if __name__ == "__main__":
    main()