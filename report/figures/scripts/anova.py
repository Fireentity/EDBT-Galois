import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import rankdata
from statsmodels.stats.anova import AnovaRM
from statsmodels.stats.multicomp import pairwise_tukeyhsd

# Importa le metriche dal tuo script
from galois_metrics_optimized import (
    read_table_file,
    read_submission_file,
    f1_cell_similarity,
    cardinality,
    tuple_constraint
)

# --- CONFIGURAZIONE ---
# Escludiamo "galois-wo" per avere un design bilanciato
SYSTEM_MAPPING = {
    "nl-json": "NL",
    "sql-structured": "SQL",
    "galois-a": "GALOIS A",
    "galois-s": "GALOIS S",
    "galois-f": "GALOIS F"
}

# Ordine colonne per la Tabella 1
SYSTEM_ORDER = ["NL", "SQL", "GALOIS A", "GALOIS S", "GALOIS F"]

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


def print_latex_descriptive(df_raw):
    """Genera la Tabella 1 con stile accademico (booktabs)"""
    print("\n% --- TABLE 1: DESCRIPTIVE STATISTICS ---")

    metrics = {
        "Avg Time (s)": "Time",
        "Tokens": "Tokens",
        "F1-Cell": "F1-Cell",
        "Cardinality": "Cardinality",
        "Tuple Constr.": "Tuple Constr.",
        "AVG-Score": "AVG-Score"
    }

    stats = df_raw.groupby("System")[list(metrics.values())].mean()

    # Number of Queries (media per dataset)
    q_counts = df_raw.groupby(["System", "Dataset"]).size().reset_index(name="count")
    avg_queries = q_counts.groupby("System")["count"].mean()

    print(r"\begin{table*}[t]")
    print(r"\centering")
    print(r"\caption{Average performance metrics by System.}")
    print(r"\label{tab:system_metrics}")

    # Nessuna linea verticale (|) tra le colonne
    cols = "l" + "c" * len(SYSTEM_ORDER)
    print(rf"\begin{{tabular}}{{{cols}}}")
    print(r"\toprule")  # Linea spessa superiore
    print(r"\textbf{Metric} & " + " & ".join([rf"\textbf{{{s}}}" for s in SYSTEM_ORDER]) + r" \\")
    print(r"\midrule")  # Linea media separatrice

    # 1. Avg Time
    row_vals = [f"{stats.loc[sys, 'Time']:.4f}" for sys in SYSTEM_ORDER]
    print(r"Avg Time (s) & " + " & ".join(row_vals) + r" \\")

    # 2. Tokens
    row_vals = [f"{stats.loc[sys, 'Tokens']:.2f}" for sys in SYSTEM_ORDER]
    print(r"Tokens & " + " & ".join(row_vals) + r" \\")

    # 3. Number of Queries
    row_vals = [f"{avg_queries.loc[sys]:.2f}" for sys in SYSTEM_ORDER]
    print(r"Number of Queries & " + " & ".join(row_vals) + r" \\")

    # 4. F1-Cell
    row_vals = [f"{stats.loc[sys, 'F1-Cell']:.4f}" for sys in SYSTEM_ORDER]
    print(r"F1-Cell & " + " & ".join(row_vals) + r" \\")

    # 5. Cardinality
    row_vals = [f"{stats.loc[sys, 'Cardinality']:.4f}" for sys in SYSTEM_ORDER]
    print(r"Cardinality & " + " & ".join(row_vals) + r" \\")

    # 6. Tuple Constr.
    row_vals = [f"{stats.loc[sys, 'Tuple Constr.']:.4f}" for sys in SYSTEM_ORDER]
    print(r"Tuple Constr. & " + " & ".join(row_vals) + r" \\")

    # 7. AVG-Score
    row_vals = [f"{stats.loc[sys, 'AVG-Score']:.4f}" for sys in SYSTEM_ORDER]
    print(r"AVG-Score & " + " & ".join(row_vals) + r" \\")

    print(r"\bottomrule")  # Linea spessa inferiore
    print(r"\end{tabular}")
    print(r"\end{table*}")


def print_latex_anova_tukey(df_raw):
    """Genera Tabella 2 e 3 con stile accademico (booktabs)"""

    # Aggregazione
    df_agg = df_raw.groupby(['Model', 'Dataset', 'System'], as_index=False).mean(numeric_only=True)
    df_agg['Subject'] = df_agg['Model'] + " - " + df_agg['Dataset']

    # Bilanciamento
    counts = df_agg.groupby('Subject')['System'].count()
    valid_subjects = counts[counts == df_agg['System'].nunique()].index
    df_clean = df_agg[df_agg['Subject'].isin(valid_subjects)].copy()

    metrics_to_test = ["Avg Time (s)", "Tokens", "F1-Cell", "Cardinality", "Tuple Constr.", "AVG-Score"]
    map_metric = {
        "Avg Time (s)": "Time",
        "Tokens": "Tokens",
        "F1-Cell": "F1-Cell",
        "Cardinality": "Cardinality",
        "Tuple Constr.": "Tuple Constr.",
        "AVG-Score": "AVG-Score"
    }

    # --- TABLE 2: ANOVA ---
    print("\n% --- TABLE 2: RANK-TRANSFORMED ANOVA ---")
    print(r"\begin{table}[h]")
    print(r"\centering")
    print(r"\caption{Rank-Transformed Repeated Measures ANOVA results.}")
    print(r"\label{tab:anova_results}")
    # Stile esatto della foto: Metric | Statistic | p-value (nessuna barra verticale)
    print(r"\begin{tabular}{lcc}")
    print(r"\toprule")
    print(r"\textbf{Metric} & \textbf{Statistic} & \textbf{p-value} \\")
    print(r"\midrule")

    significant_metrics = []

    for label in metrics_to_test:
        col = map_metric[label]
        df_clean[f'rank_{col}'] = rankdata(df_clean[col])

        try:
            aov = AnovaRM(df_clean, depvar=f'rank_{col}', subject='Subject', within=['System'])
            res = aov.fit()
            f_val = res.anova_table['F Value'].iloc[0]
            p_val = res.anova_table['Pr > F'].iloc[0]

            p_str = "< 0.001" if p_val < 0.001 else f"{p_val:.4f}"
            bold_p = rf"\textbf{{{p_str}}}" if p_val < 0.05 else f"{p_val:.4f}"

            print(rf"{label} & {f_val:.4f} & {bold_p} \\")

            if p_val < 0.05:
                significant_metrics.append((label, col))

        except Exception:
            print(rf"{label} & N/A & N/A \\")

    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\end{table}")

    # --- TABLE 3: TUKEY ---
    if significant_metrics:
        print("\n% --- TABLE 3: POST-HOC TUKEY ---")
        print(r"\begin{table}[h]")
        print(r"\centering")
        print(r"\caption{Tukey HSD Post-Hoc tests for significant metrics (on ranks).}")
        print(r"\label{tab:tukey_results}")
        # Stile pulito
        print(r"\begin{tabular}{llcl}")
        print(r"\toprule")
        print(r"\textbf{Metric} & \textbf{Comparison} & \textbf{p-adj} & \textbf{Result} \\")
        print(r"\midrule")

        for label, col in significant_metrics:
            tukey = pairwise_tukeyhsd(endog=df_clean[f'rank_{col}'], groups=df_clean['System'], alpha=0.05)
            df_tukey = pd.DataFrame(data=tukey._results_table.data[1:], columns=tukey._results_table.data[0])
            sig_pairs = df_tukey[df_tukey['reject'] == True]

            if not sig_pairs.empty:
                first = True
                for _, row in sig_pairs.iterrows():
                    g1, g2 = row['group1'], row['group2']
                    pval = row['p-adj']
                    p_str = "< 0.001" if pval < 0.001 else f"{pval:.4f}"

                    mean1 = df_clean[df_clean['System'] == g1][f'rank_{col}'].mean()
                    mean2 = df_clean[df_clean['System'] == g2][f'rank_{col}'].mean()

                    better = "?"
                    if col in ["Time", "Tokens"]:
                        better = g1 if mean1 < mean2 else g2
                    else:
                        better = g1 if mean1 > mean2 else g2

                    metric_cell = rf"\multirow{{{len(sig_pairs)}}}{{*}}{{{label}}}" if first else ""
                    print(rf"{metric_cell} & {g1} vs {g2} & {p_str} & {better} best \\")
                    first = False
                print(r"\midrule")
            else:
                print(rf"{label} & \multicolumn{{3}}{{c}}{{No specific pair significant}} \\")
                print(r"\midrule")

        print(r"\bottomrule")
        print(r"\end{tabular}")
        print(r"\end{table}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submissions", type=Path, default="evaluation-and-data/submissions")
    ap.add_argument("--ground", type=Path, default="evaluation-and-data/ground_truth")
    args = ap.parse_args()

    gt_roots = {d.name.lower(): d for d in args.ground.iterdir() if d.is_dir()}
    data_rows = []

    if not args.submissions.exists():
        print("Cartella submissions non trovata.")
        return

    for sys_dir in args.submissions.iterdir():
        if not sys_dir.is_dir(): continue
        model, system = identify_metadata(sys_dir.name)
        if not model: continue

        for ds_dir in sys_dir.iterdir():
            if not ds_dir.is_dir(): continue
            dataset = ds_dir.name.upper()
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
                        "Dataset": dataset,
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
    if df_raw.empty:
        print("Nessun dato trovato.")
        return

    print_latex_descriptive(df_raw)
    print_latex_anova_tukey(df_raw)


if __name__ == "__main__":
    main()