import argparse
import re
import pandas as pd
import numpy as np
from scipy.stats import friedmanchisquare
from pydantic import BaseModel, Field, RootModel
import scikit_posthocs as sp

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
parser.add_argument("--group0", required=True)
parser.add_argument("--group1", required=True)
parser.add_argument("--group2", required=True)
args = parser.parse_args()

data = AllResults.model_validate_json(open(args.metrics).read())
rows = []
for k1, v1 in data.root.items():
    for k2, v2 in v1.items():
        rows.append({"name": f"{k1}_{k2}", **v2.model_dump()})

pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)
df = pd.DataFrame(rows)
group0 = df[df["name"].str.match(args.group0)]
group1 = df[df["name"].str.match(args.group1)]
group2 = df[df["name"].str.match(args.group2)]

metrics = ["avg_time", "n_tokens", "n_queries", "f1_cell", "cardinality", "tuple_constraint", "avg_score"]
results = []
for metric in metrics:
    stat, pval = friedmanchisquare(group0[metric].values, group1[metric].values, group2[metric].values)
    results.append({"metric": metric, "statistic": stat, "pvalue": pval})


print("--- Full DataFrame ---")
print(df)
print("\n" + "="*80 + "\n")

print("--- Friedman Test Results ---")
print(pd.DataFrame(results).to_string(index=False))
print("\n" + "="*80 + "\n")

print("--- Nemenyi Post-Hoc Test Results ---")
for metric in metrics:
    # Only run Nemenyi if the metric has variance
    if not results[metrics.index(metric)]['pvalue'] is np.nan:
        print(f"\n{metric}:")
        data_matrix = np.array([group0[metric].values, group1[metric].values, group2[metric].values])
        nemenyi_result = sp.posthoc_nemenyi_friedman(data_matrix.T)
        print(nemenyi_result.to_string())
    else:
        print(f"\n{metric}: Skipped (no variance)")

print("\n" + "="*80 + "\n")

# --- NEW SECTION: GROUP MEANS ---
print("--- Group Means ---")
print(f"Group 0 Regex: {args.group0}")
print(f"Group 1 Regex: {args.group1}")
print(f"Group 2 Regex: {args.group2}")
print("\n")

def tokens_per_query(g):
    return g["n_tokens"].sum() / g["n_queries"].sum()

def weighted_mean(g, metric):
    return (g[metric] * g["n_queries"]).sum() / g["n_queries"].sum()

mean_results = []
for metric in metrics:
    if metric == "n_tokens":
        mean_results.append({
            "Metric": metric,
            "Group 0 Mean": tokens_per_query(group0),
            "Group 1 Mean": tokens_per_query(group1),
            "Group 2 Mean": tokens_per_query(group2)
        })
    else:
        mean_results.append({
            "Metric": metric,
            "Group 0 Mean": weighted_mean(group0, metric),
            "Group 1 Mean": weighted_mean(group1, metric),
            "Group 2 Mean": weighted_mean(group2, metric)
        })

print(pd.DataFrame(mean_results).to_string(index=False))
print("\n" + "="*80 + "\n")


