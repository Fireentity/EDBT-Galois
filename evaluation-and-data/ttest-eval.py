import argparse
import re
import pandas as pd
from statsmodels.stats.anova import AnovaRM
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
parser.add_argument("--patterns", nargs="+", required=True, help="List of patterns to compare (3 or more)")
parser.add_argument("--model_pattern", default=r"(.+?)(?:_json|_structured)?$")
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

# Filter and combine all groups
groups = []
for pattern in args.patterns:
    group = df[df["name"].str.match(pattern)].sort_values("model_base").copy()
    groups.append(group)

# Ensure all groups have the same model_base entries (paired design)
common_models = set(groups[0]["model_base"])
for group in groups[1:]:
    common_models &= set(group["model_base"])

if len(common_models) == 0:
    print("Error: No common model_base found across all groups")
    exit(1)

# Prepare data for repeated measures ANOVA
metrics = ["avg_time", "n_tokens", "n_queries", "f1_cell", "cardinality", "tuple_constraint", "avg_score"]
results = []

for metric in metrics:
    # Create long format dataframe for this metric
    long_df_list = []
    for i, (pattern, group) in enumerate(zip(args.patterns, groups)):
        group_filtered = group[group["model_base"].isin(common_models)].sort_values("model_base")
        temp_df = pd.DataFrame({
            "subject": group_filtered["model_base"].values,
            "group": f"group_{i}",
            "value": group_filtered[metric].values
        })
        long_df_list.append(temp_df)

    long_df = pd.concat(long_df_list, ignore_index=True)

    # Perform repeated measures ANOVA
    try:
        aovrm = AnovaRM(long_df, depvar="value", subject="subject", within=["group"])
        res = aovrm.fit()

        # Extract F-statistic and p-value
        f_stat = res.anova_table["F Value"]["group"]
        p_val = res.anova_table["Pr > F"]["group"]

        results.append({
            "metric": metric,
            "F_statistic": f_stat,
            "pvalue": p_val,
            "num_df": res.anova_table["Num DF"]["group"],
            "den_df": res.anova_table["Den DF"]["group"]
        })
    except Exception as e:
        print(f"Error processing {metric}: {e}")
        results.append({
            "metric": metric,
            "F_statistic": None,
            "pvalue": None,
            "num_df": None,
            "den_df": None
        })

print(pd.DataFrame(results).to_string(index=False))
