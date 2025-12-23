import argparse
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import json
from pathlib import Path

# --- CONFIGURAZIONE ---
SYSTEM_MAPPING = {
    "nl-json": "NL",
    "sql-structured": "SQL",
    "galois-a": "GALOIS A",
    "galois-s": "GALOIS S",
    "galois-f": "GALOIS F"
}

ORDER = ["NL", "SQL", "GALOIS A", "GALOIS S", "GALOIS F"]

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


def load_data(submissions_path):
    rows = []
    submissions_path = Path(submissions_path)
    if not submissions_path.exists():
        print(f"[ERROR] Path {submissions_path} not found.")
        return pd.DataFrame()

    print("[INFO] Loading data...")
    for sys_dir in submissions_path.iterdir():
        if not sys_dir.is_dir(): continue
        model, system = identify_metadata(sys_dir.name)
        if not model: continue

        for ds_dir in sys_dir.iterdir():
            if not ds_dir.is_dir(): continue
            for pred_path in ds_dir.glob("*.json"):
                try:
                    with open(pred_path, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    tokens = data.get("tokens", 0)
                    time_s = data.get("time", 0)
                    if tokens is None: tokens = 0
                    if time_s is None: time_s = 0

                    rows.append({
                        "System": system,
                        "Tokens": float(tokens),
                        "Time (s)": float(time_s)
                    })
                except Exception:
                    pass
    return pd.DataFrame(rows)


def plot_boxplot_palette(df, palette_name, palette_obj, filename_suffix):
    """Genera e salva il Box Plot con una specifica palette."""
    out_file = f"efficiency_boxplot_{filename_suffix}.png"
    print(f"[INFO] Generating {out_file} ({palette_name})...")

    sns.set_theme(style="whitegrid", context="paper", font_scale=1.4)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    metrics = [("Time (s)", "Execution Time (s)"), ("Tokens", "Total Tokens")]

    for ax, (col, title) in zip(axes, metrics):
        sns.boxplot(
            data=df,
            x="System",
            y=col,
            order=ORDER,
            palette=palette_obj,
            hue="System", legend=False,
            ax=ax,
            showfliers=False,  # Nasconde gli outlier estremi per pulizia (opzionale: metti True se vuoi vederli)
            linewidth=1.5
        )

        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("")
        ax.tick_params(axis='x', rotation=45)
        ax.yaxis.grid(True, linestyle='--', alpha=0.7)
        ax.xaxis.grid(False)

    plt.tight_layout()
    plt.savefig(out_file, dpi=300, bbox_inches='tight')
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submissions", type=Path, default="evaluation-and-data/submissions")
    args = ap.parse_args()

    df = load_data(args.submissions)
    if df.empty:
        print("No data found or empty dataframe.")
        return

    # --- DEFINIZIONE PALETTE (Stesse del Barplot) ---
    palettes = [
        # 1. Blu (Sequenziale)
        ("Blues", sns.color_palette("Blues", n_colors=5), "blue"),

        # 2. Verde-Viola (Divergente)
        ("PRGn", sns.color_palette("PRGn", n_colors=5), "green_purple"),

        # 3. Scala di Grigi (Sequenziale)
        ("Greys", sns.color_palette("Greys", n_colors=5), "grey"),

        # 4. Toni Caldi (Giallo-Arancio-Marrone)
        ("YlOrBr", sns.color_palette("YlOrBr", n_colors=5), "warm"),

        # 5. Colori Pastello Distinti (Categorico)
        ("Set2", sns.color_palette("Set2", n_colors=5), "pastel")
    ]

    for name, obj, suffix in palettes:
        plot_boxplot_palette(df, name, obj, suffix)


if __name__ == "__main__":
    main()