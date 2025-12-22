import argparse
import pandas as pd
from pathlib import Path
from galois_metrics_optimized import (
    read_table_file,
    read_submission_file,
    f1_cell_similarity,
    cardinality,
    tuple_constraint
)

# --- CONFIGURAZIONE SISTEMI (Colonne Tabella) ---
SYSTEMS_ORDER = ["NL", "SQL", "GALOIS WO", "GALOIS A", "GALOIS F"]

# --- CONFIGURAZIONE MODELLI (Righe Tabella) ---
# Mappa: sottostringa nel nome cartella -> Nome visualizzato nella tabella
# Ordine: dal più specifico al più generico per evitare match parziali errati
MODEL_MAPPING = {
    "llama-4-maverick": "LLaMa 4 Maverick",
    "llama-3-3-70b": "LLaMa 3.3 70B",
    "granite-3-3-8b": "Granite 3.3 8B",
    "granite-4h": "Granite 4H",
    "mistral-medium": "Mistral Medium",
    # Aggiungi qui altri modelli se compaiono in futuro
}

def identify_metadata(folder_name):
    """Estrae (Nome Modello, Nome Sistema) dal nome della cartella."""
    name = folder_name.lower()

    # 1. Identifica Modello
    model_label = None
    for k, v in MODEL_MAPPING.items():
        if k in name:
            model_label = v
            break
    if not model_label: return None, None # Ignora cartelle di modelli sconosciuti

    # 2. Identifica Sistema
    # Ordine importante: controlla prima le varianti più lunghe
    if "galois-f" in name: sys_label = "GALOIS F"
    elif "galois-a" in name: sys_label = "GALOIS A"
    elif "galois-wo" in name: sys_label = "GALOIS WO"
    elif "sql-structured" in name: sys_label = "SQL"
    elif "nl-json" in name: sys_label = "NL"
    else: return None, None # Ignora sistemi non pertinenti (es. galois-s se non richiesto)

    return model_label, sys_label

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submissions", required=True, type=Path)
    ap.add_argument("--ground", required=True, type=Path)
    args = ap.parse_args()

    # Mappa veloce per i Ground Truth
    gt_roots = {d.name.lower(): d for d in args.ground.iterdir() if d.is_dir()}

    records = []
    print("[INFO] Processing submissions for Table 5...")

    # Itera su tutte le cartelle delle submission
    for sys_dir in args.submissions.iterdir():
        if not sys_dir.is_dir(): continue

        # Identifica cosa stiamo processando
        model, system = identify_metadata(sys_dir.name)
        if not model or not system: continue

        # Itera sui dataset all'interno della cartella (Flight, Geo, ecc.)
        for ds_dir in sys_dir.iterdir():
            if not ds_dir.is_dir(): continue
            dname = ds_dir.name.lower()

            gt_root = gt_roots.get(dname)
            if not gt_root: continue

            for pred in ds_dir.glob("*.json"):
                gt = gt_root / pred.name
                if not gt.exists(): gt = gt.with_suffix(".csv")
                if not gt.exists(): continue

                # --- CALCOLO METRICA RIGOROSA ---
                gt_c, gt_r = read_table_file(gt)
                pr_c, pr_r, _, _ = read_submission_file(pred)

                # Formula AVG-Score standard
                f1 = f1_cell_similarity(gt_c, gt_r, pr_c, pr_r)
                card = cardinality(gt_r, pr_r)
                tcon = tuple_constraint(gt_r, pr_r)
                score = (f1 + card + tcon) / 3.0

                records.append({
                    "Model": model,
                    "System": system,
                    "Score": score
                })

    if not records:
        print("[ERROR] No valid data found.")
        return

    # --- AGGREGAZIONE ---
    df = pd.DataFrame(records)
    # Calcola la media per (Modello, Sistema).
    # Questo gestisce automaticamente le multiple run (es. diversi tau per Galois F) facendone la media.
    pivot = df.groupby(["Model", "System"])["Score"].mean().unstack()

    # --- STAMPA TABELLA LATEX ---
    print("\n" + r"\begin{table}[h]")
    print(r"\caption{AVG-Score of different LLMs. In bold the best results.}")
    print(r"\label{tab:llms}")
    print(r"\begin{adjustwidth}{-1.5cm}{-1.5cm}")
    print(r"\centering")

    # Header
    col_def = "|l|" + "c|" * len(SYSTEMS_ORDER)
    print(rf"\begin{{tabular}}{{{col_def}}}")
    print(r"\hline")
    print("LLM & " + " & ".join(SYSTEMS_ORDER) + r" \\")
    print(r"\hline")

    # Righe
    for model in pivot.index:
        row_values = []
        # Estrai valori per trovare il massimo (per il grassetto)
        numeric_values = []
        for sys in SYSTEMS_ORDER:
            val = pivot.loc[model].get(sys)
            if pd.notna(val): numeric_values.append(val)

        max_val = max(numeric_values) if numeric_values else -1.0

        for sys in SYSTEMS_ORDER:
            val = pivot.loc[model].get(sys)
            if pd.isna(val):
                row_values.append("N/A")
            else:
                s_val = f"{val:.3f}"
                # Applica grassetto se è il migliore (con tolleranza float)
                if abs(val - max_val) < 1e-9:
                    s_val = rf"\textbf{{{s_val}}}"
                row_values.append(s_val)

        print(f"{model} & " + " & ".join(row_values) + r" \\ \hline")

    print(r"\end{tabular}")
    print(r"\end{adjustwidth}")
    print(r"\end{table}")

if __name__ == "__main__":
    main()