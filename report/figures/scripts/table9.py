# ===================== CONFIGURAZIONE =====================
ours = {
    "Avg # Input Tokens All Iters": {
        "Galois ∅": 65377,
        "Galois A": 4908,
        "Galois F": 3102,
    },
    "Avg # Iters per Query": {
        "Galois ∅": 7.13,
        "Galois A": 4.01,
        "Galois F": 3.95,
    },
    "# Queries with 10+ Iters": {
        "Galois ∅": 36,
        "Galois A": 2,
        "Galois F": 3,
    },
}

theirs = {
    "Avg # Input Tokens All Iters": {
        "Galois ∅": 63405,
        "Galois A": 5137,
        "Galois F": 2930,
    },
    "Avg # Iters per Query": {
        "Galois ∅": 6.82,
        "Galois A": 4.22,
        "Galois F": 3.92,
    },
    "# Queries with 10+ Iters": {
        "Galois ∅": 37,
        "Galois A": 1,
        "Galois F": 4,
    },
}


# ===================== COMPUTE =====================
def diff_abs(o, t):
    return o - t


def diff_pct(o, t):
    return (o - t) / t * 100 if t != 0 else 0.0


def cell(o, t):
    da = o - t
    dp = (o - t) / t * 100 if t != 0 else 0.0
    return (
        r"\begin{tabular}{@{}cc@{}}"
        f"{o} & {t} \\\\ "
        f"{da:.2f} & {dp:.2f}\\% "
        r"\end{tabular}"
    )


# ===================== OUTPUT (LaTeX) =====================
print(r"\begin{table}[h]")
print(r"\centering")
print(r"\setlength{\extrarowheight}{8pt}")  # spazio verticale celle grandi
print(
    r"\caption{Prompt size without push-down (Galois $\emptyset$) and with Galois’s optimizations. Each cell reports a 2$\times$2 sub-table: our results (top-left), Galois results (top-right), absolute difference (bottom-left), and percentage difference (bottom-right).}")
print(r"\begin{tabular}{|l|c|c|c|}")  # linee tabella esterna
print(r"\hline")
print(r" & \textsc{Galois $\emptyset$} & \textsc{Galois A} & \textsc{Galois F} \\")
print(r"\hline")

for metric in ours:
    c0 = cell(ours[metric]["Galois ∅"], theirs[metric]["Galois ∅"])
    cA = cell(ours[metric]["Galois A"], theirs[metric]["Galois A"])
    cF = cell(ours[metric]["Galois F"], theirs[metric]["Galois F"])
    print(f"{metric} & {c0} & {cA} & {cF} \\\\ \\hline")

print(r"\end{tabular}")
print(r"\end{table}")
