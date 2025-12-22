import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

# --- CONFIGURAZIONE SISTEMI ---
SYSTEM_MAPPING = {
    "NL": "nl",
    "SQL": "sql",
    "GALOIS WO": "galois-wo-llama",
    "GALOIS A": "galois-a-llama",
    "GALOIS S": "galois-s-llama",
    "GALOIS F": "galois-f-llama",
}

SYSTEMS_ORDER = ["NL", "SQL", "GALOIS WO", "GALOIS A", "GALOIS S", "GALOIS F"]
MODEL_FILTER = "llama-3-3-70b"

# --- CATEGORIE TABELLA 8 ---
SCENARIOS = [
    ("1 textual", lambda t, n: t == 1 and n == 0),
    (">1 textual", lambda t, n: t > 1 and n == 0),
    (">1 txt., 1 nr.", lambda t, n: t > 1 and n == 1),
    (">1 txt., >1 nr.", lambda t, n: t > 1 and n > 1),
    ("1 numerical", lambda t, n: t == 0 and n == 1),
    (">1 numerical", lambda t, n: t == 0 and n > 1),
]

# --- DATI DI RIFERIMENTO (HARDCODED PER CONFRONTO) ---
THEIRS_TABLE_8 = {
    "1 textual": {"NL": 0.319, "SQL": 0.600, "GALOIS WO": 0.566, "GALOIS A": 0.674, "GALOIS F": 0.699},
    ">1 textual": {"NL": 0.283, "SQL": 0.565, "GALOIS WO": 0.577, "GALOIS A": 0.647, "GALOIS F": 0.695},
    ">1 txt., 1 nr.": {"NL": 0.264, "SQL": 0.527, "GALOIS WO": 0.528, "GALOIS A": 0.619, "GALOIS F": 0.633},
    ">1 txt., >1 nr.": {"NL": 0.222, "SQL": 0.384, "GALOIS WO": 0.479, "GALOIS A": 0.530, "GALOIS F": 0.539},
    "1 numerical": {"NL": 0.260, "SQL": 0.545, "GALOIS WO": 0.486, "GALOIS A": 0.500, "GALOIS F": 0.517},
    ">1 numerical": {"NL": 0.223, "SQL": 0.455, "GALOIS WO": 0.532, "GALOIS A": 0.459, "GALOIS F": 0.512},
}

# --- NORMALIZZAZIONE (AGGIUNTA PER COERENZA) ---
SUFFIX_MULTIPLIERS = {
    "k": 1e3, "thousand": 1e3,
    "m": 1e6, "million": 1e6,
    "b": 1e9, "billion": 1e9,
}


def normalize_cell(x: Any) -> str:
    s = str(x).strip().lower().replace(",", "")

    # Gestione suffissi (1k -> 1000)
    for suf, mul in SUFFIX_MULTIPLIERS.items():
        if s.endswith(suf):
            base = s[:-len(suf)].strip()
            if base.replace(".", "", 1).isdigit():
                try:
                    return f"{float(base) * mul:.0f}"
                except ValueError:
                    pass

    # Gestione numeri (1000.00 -> 1000)
    # Controlla se è un numero (gestisce anche negativi)
    if s.replace(".", "", 1).isdigit() or (s.startswith("-") and s[1:].replace(".", "", 1).isdigit()):
        try:
            f = float(s)
            return f"{int(f)}" if f.is_integer() else f"{f:.2f}"
        except ValueError:
            pass

    return s


def load_table(path: Path):
    if not path.exists():
        return []

    rows = []
    if path.suffix == ".csv":
        with open(path, encoding="utf-8-sig") as f:
            rows = list(csv.reader(f))[1:]
    else:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        raw = data.get("result_set", data.get("data", [])) if isinstance(data, dict) else data
        if isinstance(raw, dict):
            raw = raw.get("data", [])

        if raw and isinstance(raw[0], dict):
            keys = sorted(k for k in raw[0] if k not in {"logprob", "confidence"})
            rows = [[str(r.get(k, "")) for k in keys] for r in raw]
        else:
            rows = raw if isinstance(raw, list) else []

    # Applica normalizzazione a tutte le celle caricate
    return [[normalize_cell(c) for c in r] for r in rows]


# --- CALCOLO SCORE (Logica Cell-Level: Coerente con Fig 10) ---
def calculate_avg_score(gt, sub):
    if not gt and not sub:
        return 1.0
    if not gt or not sub:
        return 0.0

    # 1. Cardinality Score
    card = min(len(gt), len(sub)) / max(len(gt), len(sub))

    # 2. F1 Score (Cell Level)
    gt_cells = {c for r in gt for c in r}
    sub_cells = {c for r in sub for c in r}
    inter = len(gt_cells & sub_cells)

    p = inter / len(sub_cells) if sub_cells else 0.0
    r = inter / len(gt_cells) if gt_cells else 0.0
    f1 = (2 * p * r / (p + r)) if (p + r) else 0.0

    # 3. Tuple Constraint (Exact count match)
    gt_cnt = Counter(map(tuple, gt))
    sub_cnt = Counter(map(tuple, sub))
    tcon = sum(1 for k, v in gt_cnt.items() if sub_cnt.get(k) == v) / len(gt_cnt)

    return (f1 + card + tcon) / 3.0


def get_system_label(folder):
    if MODEL_FILTER not in folder:
        return None
    for k, v in SYSTEM_MAPPING.items():
        if v in folder:
            return k
    return None


def cell_2x2(ours, theirs):
    if theirs is None:
        return (
            r"\begin{tabular}{@{}cc@{}}"
            f"{ours:.3f} & N/A \\\\ "
            r"N/A & N/A"
            r"\end{tabular}"
        )

    da = ours - theirs
    dp = (da / theirs * 100) if theirs != 0 else 0.0

    # Formattazione condizionale per evidenziare differenze
    return (
        r"\begin{tabular}{@{}cc@{}}"
        f"{ours:.3f} & {theirs:.3f} \\\\ "
        f"{da:+.3f} & {dp:+.1f}\\% "
        r"\end{tabular}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submissions", required=True, type=Path)
    ap.add_argument("--ground", required=True, type=Path)
    ap.add_argument("--conditions_csv", required=True, type=Path)
    args = ap.parse_args()

    # Carica le condizioni generate dallo script precedente
    cond_df = pd.read_csv(args.conditions_csv)

    # Mappa per trovare velocemente le cartelle GT
    gt_roots = {d.name.lower(): d for d in args.ground.iterdir() if d.is_dir()}

    rows = []

    for sys_dir in args.submissions.iterdir():
        label = get_system_label(sys_dir.name)
        if not label:
            continue

        print(f"Processing {label}...")

        for ds_dir in sys_dir.iterdir():
            if not ds_dir.is_dir():
                continue

            gt_root = gt_roots.get(ds_dir.name.lower())
            if not gt_root:
                continue

            for pred in ds_dir.glob("*.json"):
                gt = gt_root / pred.name
                if not gt.exists():
                    gt = gt.with_suffix(".csv")
                if not gt.exists():
                    continue

                # Calcola score
                score = calculate_avg_score(load_table(gt), load_table(pred))

                rows.append({
                    "System": label,
                    "Dataset": ds_dir.name.lower(),
                    "Query": pred.stem,  # ID query senza estensione
                    "Score": score
                })

    if not rows:
        print("Nessun dato trovato!")
        return

    # Unisce i risultati con le condizioni (JOIN su dataset e query_id)
    df = pd.DataFrame(rows)
    df = df.merge(cond_df, left_on=["Dataset", "Query"], right_on=["dataset", "query_id"])

    # --- STAMPA LATEX ---
    print("\n" + r"\begin{table}[h]")
    print(r"\begin{adjustwidth}{-2cm}{-2cm}")
    print(r"\centering")
    print(
        r"\caption{Quality results in terms of AVG-Score with different selection conditions in the WHERE clause. Each cell reports a 2$\times$2 sub-table: ours (top-left), theirs (top-right), absolute difference (bottom-left), and percentage difference (bottom-right).}")
    print(r"\label{tab:where}")
    print(r"\begin{tabular}{|l|" + "c|" * len(SYSTEMS_ORDER) + "}")
    print(r"\hline")
    print("Condition(s) & " + " & ".join(SYSTEMS_ORDER) + r" \\")
    print(r"\hline")

    for name, rule in SCENARIOS:
        # Filtra il DataFrame usando la regola lambda
        sub = df[df.apply(lambda r: rule(r.textual_conditions, r.numerical_conditions), axis=1)]

        if sub.empty:
            print(f"{name} & " + " & ".join(["N/A"] * len(SYSTEMS_ORDER)) + r" \\ \hline")
            continue

        means = sub.groupby("System")["Score"].mean().to_dict()

        cells = []
        for s in SYSTEMS_ORDER:
            theirs = THEIRS_TABLE_8.get(name, {}).get(s)
            cells.append(cell_2x2(means.get(s, 0.0), theirs))

        print(name + " & " + " & ".join(cells) + r" \\ \hline")

    print(r"\end{tabular}")
    print(r"\end{adjustwidth}")
    print(r"\end{table}")


if __name__ == "__main__":
    main()
