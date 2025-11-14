import argparse
import pandas as pd
from pydantic import RootModel, Field, BaseModel
from statsmodels.stats.anova import AnovaRM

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
parser.add_argument("--metrics", required=True)
args = parser.parse_args()

parsed = AllResults.model_validate_json(open(args.metrics).read())
data = parsed.root

def group_key(modelkey):
    if "json-mode" in modelkey:
        return "json"
    if "structured-output" in modelkey:
        return "structured"
    return None

# Find all dataset names present in both groups
all_datasets = set()
for model in data.values():
    all_datasets |= set(model)

rows = []
for d in sorted(all_datasets):
    for mode in ["json", "structured"]:
        avgs = []
        queries = []
        for k, results in data.items():
            if group_key(k) != mode:
                continue
            dm = results.get(d)
            if dm:
                avgs.append(dm.avg_score * dm.n_queries)
                queries.append(dm.n_queries)
        total_q = sum(queries)
        weighted_avg = sum(avgs)/total_q if total_q > 0 else 0
        rows.append({"dataset": d, "mode": mode, "weighted_avg": weighted_avg})

df = pd.DataFrame(rows)
df = df.pivot(index="dataset", columns="mode", values="weighted_avg").dropna()
# Back to long form for ANOVA
long_df = df.reset_index().melt(id_vars="dataset", value_name="weighted_avg", var_name="mode")

anova = AnovaRM(long_df, depvar="weighted_avg", subject="dataset", within=["mode"]).fit()
print(anova.summary())
p_value = float(anova.anova_table["Pr > F"]["mode"])
print(f"p-value: {p_value:.6f}")
if p_value < 0.05:
    print("Difference is statistically significant at alpha = 0.05.")
else:
    print("No statistically significant difference at alpha = 0.05.")
