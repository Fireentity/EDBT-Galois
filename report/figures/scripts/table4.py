import argparse
import pandas as pd
from pathlib import Path
# IMPORTIAMO LE FUNZIONI DALLO SCRIPT OTTIMIZZATO
from galois_eval import (
    read_table_file,
    read_submission_file,
    f1_cell_similarity,
    cardinality,
    tuple_constraint
)

# --- CONFIGURAZIONE ---
SYSTEM_MAPPING = {
    "NO-PUSH": "galois-wo",
    "Galois A": "galois-a",
    "Galois F": "galois-f",
}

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

    # Formattazione: Score 3 decimali, Diff con segno
    return r"\begin{tabular}{@{}cc@{}} %.3f & %.3f \\ %+.3f & %+.1f\%% \end{tabular}" % (ours, theirs, diff, pct)


def calculate_single_score(gt_path, pred_path):
    """
    Usa le funzioni dello script ottimizzato per calcolare le metriche.
    Restituisce (avg_score, tokens)
    """
    # 1. Caricamento ottimizzato
    gt_cols, gt_rows = read_table_file(gt_path)
    pr_cols, pr_rows, tokens, _ = read_submission_file(pred_path)

    # 2. Calcolo Metriche (Java-Faithful)
    # F1 Cell con Similarity (+/- 10%, Edit Distance)
    f1 = f1_cell_similarity(gt_cols, gt_rows, pr_cols, pr_rows)

    # Cardinality
    card = cardinality(gt_rows, pr_rows)

    # Tuple Constraint (Exact match su righe normalizzate, come da 'strict' definition)
    tcon = tuple_constraint(gt_rows, pr_rows)

    # Avg Score
    avg_score = (f1 + card + tcon) / 3.0

    return avg_score, (tokens if tokens is not None else 0)


def load_valid_queries(csv_path: Path) -> set:
    """Carica dal CSV solo le query GEO con >= 2 condizioni."""
    valid = set()
    try:
        df = pd.read_csv(csv_path)
        # Calcola numero totale condizioni
        df['total_cond'] = df['textual_conditions'] + df['numerical_conditions']
        # Filtro Paper: Solo GEO e Solo Condizioni >= 2
        filtered = df[
            (df['dataset'].str.lower() == 'geo') &
            (df['total_cond'] >= 2)
            ]
        for _, row in filtered.iterrows():
            valid.add(row['query_id'])
    except Exception as e:
        print(f"Errore caricamento CSV condizioni: {e}")
    return valid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submissions", required=True, type=Path)
    ap.add_argument("--ground", required=True, type=Path)
    ap.add_argument("--conditions_csv", required=True, type=Path)
    args = ap.parse_args()

    # 1. Carica filtro query
    valid_queries = load_valid_queries(args.conditions_csv)
    print(f"[INFO] Selected {len(valid_queries)} queries for Table 4 (GEO dataset, >= 2 conditions).")

    gt_roots = {d.name.lower(): d for d in args.ground.iterdir() if d.is_dir()}
    all_runs = []

    print("[INFO] Processing submissions with Optimized Evaluator...")

    for sys_dir in args.submissions.iterdir():
        label = get_system_label(sys_dir.name)
        if not label: continue

        run_scores = []
        run_tokens = 0

        # Cerca solo la cartella GEO
        ds_dir = next((d for d in sys_dir.iterdir() if d.name.lower() == 'geo'), None)
        if not ds_dir: continue

        gt_root = gt_roots.get('geo')
        if not gt_root: continue

        for pred in ds_dir.glob("*.json"):
            # Applica filtro query
            if pred.stem not in valid_queries:
                continue

            gt = gt_root / pred.name
            if not gt.exists(): gt = gt.with_suffix(".csv")
            if not gt.exists(): continue

            # Calcolo usando il motore ottimizzato
            score, tks = calculate_single_score(gt, pred)

            run_scores.append(score)
            run_tokens += tks

        # Se questa run ha prodotto risultati per le query filtrate
        if run_scores:
            avg_run_score = sum(run_scores) / len(run_scores)
            all_runs.append({
                "System": label,
                "folder": sys_dir.name,
                "score": avg_run_score,
                "tokens": run_tokens
            })

    if not all_runs:
        print("[WARN] No valid data found matching the criteria.")
        return

    # --- AGGREGAZIONE ---
    # Media tra le diverse run dello stesso sistema
    df = pd.DataFrame(all_runs)
    grouped = df.groupby("System")[["score", "tokens"]].mean()

    final_data = {}
    for sys in SYSTEMS_ORDER:
        if sys in grouped.index:
            final_data[sys] = {
                "score": grouped.loc[sys, "score"],
                "tokens": grouped.loc[sys, "tokens"] / 1_000_000.0  # Converti in Milioni
            }
        else:
            final_data[sys] = {"score": 0.0, "tokens": 0.0}

    # --- STAMPA TABELLA LATEX ---
    print("\n" + r"\begin{table}[h]")
    print(
        r"\caption{Impact of the Logical Optimization. Each cell reports a 2$\times$2 sub-table: ours (top-left), theirs (top-right), absolute difference (bottom-left), and percentage difference (bottom-right).}")
    print(r"\label{tab:optimization}")
    print(r"\begin{adjustwidth}{-1.5cm}{-1.5cm}")
    print(r"\centering")
    print(r"\begin{tabular}{|l|" + "c|" * len(SYSTEMS_ORDER) + "}")
    print(r"\hline")
    print("Metric & " + " & ".join(SYSTEMS_ORDER) + r" \\")
    print(r"\hline")

    # RIGA 1: AVG-Score
    cells = []
    for sys in SYSTEMS_ORDER:
        ours = final_data[sys]["score"]
        theirs = THEIRS_TABLE_4["AVG-Score"].get(sys)
        cells.append(cell_2x2(ours, theirs))
    print("AVG-Score & " + " & ".join(cells) + r" \\ \hline")

    # RIGA 2: TOKENS
    cells = []
    for sys in SYSTEMS_ORDER:
        ours = final_data[sys]["tokens"]
        theirs = THEIRS_TABLE_4["# TOKENS in M"].get(sys)
        cells.append(cell_2x2(ours, theirs))
    print(r"\# TOKENS in M & " + " & ".join(cells) + r" \\ \hline")

    print(r"\end{tabular}")
    print(r"\end{adjustwidth}")
    print(r"\end{table}")


if __name__ == "__main__":
    main()