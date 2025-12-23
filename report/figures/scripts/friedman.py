import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import friedmanchisquare
import scikit_posthocs as sp

from galois_metrics_optimized import (
    read_table_file,
    read_submission_file,
    f1_cell_similarity,
    cardinality,
    tuple_constraint
)

# --- CONFIGURAZIONE ---
# Escludiamo WO per bilanciamento
SYSTEM_MAPPING = {
    "nl-json": "NL",
    "sql-structured": "SQL",
    "galois-a": "GALOIS A",
    "galois-s": "GALOIS S",
    "galois-f": "GALOIS F"
}

MODEL_MAPPING = {
    "llama-4-maverick": "LLaMa 4",
    "llama-3-3-70b": "LLaMa 70B",
    "granite-3-3-8b": "Granite 8B",
    "granite-4h": "Granite 4H",
    "mistral-medium": "Mistral",
}


def identify_metadata(folder_name):
    name = folder_name.lower()
    system_label = None
    for key in sorted(SYSTEM_MAPPING.keys(), key=len, reverse=True):
        if key in name:
            system_label = SYSTEM_MAPPING[key]
            break
    model_label = None
    for key, val in MODEL_MAPPING.items():
        if key in name:
            model_label = val
            break
    if system_label and model_label:
        return model_label, system_label
    return None, None


def print_latex_friedman_nemenyi(df_raw):
    # Aggregazione per Soggetto (Model - Dataset)
    df_agg = df_raw.groupby(['Model', 'Dataset', 'System'], as_index=False).mean(numeric_only=True)
    df_agg['Subject'] = df_agg['Model'] + " - " + df_agg['Dataset']

    # Bilanciamento: Rimuovi soggetti incompleti
    df_pivot_check = df_agg.pivot(index='Subject', columns='System', values='AVG-Score')
    valid_subjects = df_pivot_check.dropna().index
    df_clean = df_agg[df_agg['Subject'].isin(valid_subjects)].copy()

    metrics_map = {
        "Avg Time (s)": "Time",
        "Tokens": "Tokens",
        "F1-Cell": "F1-Cell",
        "Cardinality": "Cardinality",
        "Tuple Constr.": "Tuple Constr.",
        "AVG-Score": "AVG-Score"
    }

    friedman_results = []
    significant_metrics = []

    # --- 1. CALCOLO FRIEDMAN ---
    for label, col in metrics_map.items():
        df_piv = df_clean.pivot(index='Subject', columns='System', values=col)
        data_matrix = df_piv.values

        stat, pval = friedmanchisquare(*[data_matrix[:, i] for i in range(data_matrix.shape[1])])
        friedman_results.append((label, stat, pval))

        if pval < 0.05:
            significant_metrics.append((label, df_piv))

    # --- STAMPA TABELLA 1: FRIEDMAN ---
    print("\n% --- TABLE: FRIEDMAN TEST RESULTS ---")
    print(r"\begin{table}[h]")
    print(r"\centering")
    print(r"\caption{Friedman Test Results (df=4, N=" + str(len(valid_subjects)) + r").}")
    print(r"\label{tab:friedman_results}")
    print(r"\begin{tabular}{lrr}")
    print(r"\toprule")
    print(r"\textbf{Metric} & \textbf{Chi-Square ($\chi^2$)} & \textbf{p-value} \\")
    print(r"\midrule")

    for label, stat, pval in friedman_results:
        p_str = "< 0.001" if pval < 0.001 else f"{pval:.4f}"
        p_tex = rf"\textbf{{{p_str}}}" if pval < 0.05 else f"{p_str}"
        print(rf"{label} & {stat:.4f} & {p_tex} \\")

    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\end{table}")

    # --- STAMPA TABELLA 2: NEMENYI (Solo se significativi) ---
    if significant_metrics:
        print("\n% --- TABLE: NEMENYI POST-HOC ---")
        print(r"\begin{table}[h]")
        print(r"\centering")
        print(
            r"\caption{Nemenyi Post-Hoc Test p-values for significant efficiency metrics. Significant comparisons ($p < 0.05$) are highlighted in bold.}")
        print(r"\label{tab:nemenyi_results}")
        # Ridimensiona tabella per farla stare nella pagina
        print(r"\resizebox{\textwidth}{!}{%")

        # Colonne dinamiche in base ai sistemi presenti
        systems = sorted(list(SYSTEM_MAPPING.values()))  # O l'ordine che preferisci
        # Assicuriamoci che l'ordine sia coerente
        sample_df = significant_metrics[0][1]
        cols = list(sample_df.columns)

        header = "c" * (len(cols) + 1)
        print(rf"\begin{{tabular}}{{{header}}}")
        print(r"\toprule")
        # Intestazione Colonne
        print(r"\textbf{Comparison} & " + " & ".join([rf"\textbf{{{c}}}" for c in cols]) + r" \\")

        for label, df_piv in significant_metrics:
            print(r"\midrule")
            print(rf"\multicolumn{{{len(cols) + 1}}}{{l}}{{\textit{{Metric: {label}}}}} \\")

            # Calcolo Nemenyi
            nemenyi = sp.posthoc_nemenyi_friedman(df_piv)

            # Stampa matrice triangolare o completa
            for row_idx, row_name in enumerate(cols):
                vals = []
                for col_name in cols:
                    if row_name == col_name:
                        vals.append("-")
                    else:
                        p = nemenyi.loc[row_name, col_name]
                        p_str = "< 0.001" if p < 0.001 else f"{p:.4f}"
                        if p < 0.05:
                            vals.append(rf"\textbf{{{p_str}}}")
                        else:
                            vals.append(f"{p_str}")

                print(rf"{row_name} & " + " & ".join(vals) + r" \\")

        print(r"\bottomrule")
        print(r"\end{tabular}%")
        print(r"}")
        print(r"\end{table}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submissions", type=Path, default="evaluation-and-data/submissions")
    ap.add_argument("--ground", type=Path, default="evaluation-and-data/ground_truth")
    args = ap.parse_args()

    # --- 1. CARICAMENTO DATI ---
    gt_roots = {d.name.lower(): d for d in args.ground.iterdir() if d.is_dir()}
    data_rows = []

    if not args.submissions.exists(): return

    for sys_dir in args.submissions.iterdir():
        if not sys_dir.is_dir(): continue
        model, system = identify_metadata(sys_dir.name)
        if not model: continue

        for ds_dir in sys_dir.iterdir():
            if not ds_dir.is_dir(): continue
            ds_name = ds_dir.name.upper()
            gt_root = gt_roots.get(ds_dir.name.lower())
            if not gt_root: continue

            for pred_path in ds_dir.glob("*.json"):
                gt_path = gt_root / pred_path.name
                if not gt_path.exists(): gt_path = gt_path.with_suffix(".csv")
                if not gt_path.exists(): continue

                try:
                    gt_c, gt_r = read_table_file(gt_path)
                    pr_c, pr_r, tokens, time_sec = read_submission_file(pred_path)

                    f1 = f1_cell_similarity(gt_c, gt_r, pr_c, pr_r)
                    card = cardinality(gt_r, pr_r)
                    tcon = tuple_constraint(gt_r, pr_r)
                    score = (f1 + card + tcon) / 3.0

                    data_rows.append({
                        "Model": model,
                        "System": system,
                        "Dataset": ds_name,
                        "F1-Cell": f1,
                        "Cardinality": card,
                        "Tuple Constr.": tcon,
                        "AVG-Score": score,
                        "Tokens": tokens if tokens else 0,
                        "Time": time_sec if time_sec else 0
                    })
                except:
                    pass

    df_raw = pd.DataFrame(data_rows)
    if df_raw.empty: return

    print_latex_friedman_nemenyi(df_raw)


if __name__ == "__main__":
    main()