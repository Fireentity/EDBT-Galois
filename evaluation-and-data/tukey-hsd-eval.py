import argparse
import re
import pandas as pd
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from pydantic import BaseModel, Field, RootModel


class DatasetMetrics(BaseModel):
    f1_cell: float = Field(alias="F1-Cell")
    cardinality: float = Field(alias="Cardinality")
    tuple_constraint: float = Field(alias="Tuple-Constraint")
    avg_score: float = Field(alias="AVG-Score")
    n_queries: int = Field(alias="#Queries")
    n_tokens: int = Field(alias="#Tokens")
    avg_time: float = Field(alias="Avg-Time")


AllResults = RootModel[dict[str, dict[str, DatasetMetrics]]]

parser = argparse.ArgumentParser()
parser.add_argument("--metrics")
parser.add_argument("--patterns", nargs="+", required=True, help="List of patterns to compare (2 or more)")
parser.add_argument("--model_pattern", default=r"(.+?)(?:_json|_structured)?$")
parser.add_argument("--alpha", type=float, default=0.05, help="Significance level")
args = parser.parse_args()

data = AllResults.model_validate_json(open(args.metrics).read())
rows = []
for k1, v1 in data.root.items():
    for k2, v2 in v1.items():
        name = f"{k1}_{k2}"
        model_match = re.match(args.model_pattern, name)
        model_base = model_match.group(1) if model_match else name
        rows.append({"name": name, "model_base": model_base, **v2.model_dump()})

df = pd.DataFrame(rows)

# Filter and label all groups
all_data = []
for i, pattern in enumerate(args.patterns):
    group = df[df["name"].str.match(pattern)].copy()
    group["group"] = f"group_{i}"
    group["pattern"] = pattern
    all_data.append(group)

combined_df = pd.concat(all_data, ignore_index=True)

# Perform Tukey HSD for each metric
metrics = ["avg_time", "n_tokens", "n_queries", "f1_cell", "cardinality", "tuple_constraint", "avg_score"]

for metric in metrics:
    print(f"\n{'=' * 80}")
    print(f"Metric: {metric.upper()}")
    print('=' * 80)

    # Check if variance is zero
    if combined_df[metric].var() == 0:
        print(f"Skipped: All values are identical (no variance)")
        continue

    try:
        # Perform Tukey HSD
        tukey = pairwise_tukeyhsd(
            endog=combined_df[metric],
            groups=combined_df["group"],
            alpha=args.alpha
        )

        print(tukey)

        # Extract and display summary
        results_df = pd.DataFrame(data=tukey.summary().data[1:], columns=tukey.summary().data[0])
        print(f"\nSignificant differences (reject=True):")
        sig_results = results_df[results_df["reject"] == True]
        if len(sig_results) > 0:
            for _, row in sig_results.iterrows():
                g1_idx = int(row["group1"].split("_")[1])
                g2_idx = int(row["group2"].split("_")[1])
                print(f"  {args.patterns[g1_idx]} vs {args.patterns[g2_idx]}: "
                      f"mean diff = {row['meandiff']}, p-adj = {row['p-adj']}")
        else:
            print("  None")

    except Exception as e:
        print(f"Error processing {metric}: {e}")

print(f"\n{'=' * 80}")
