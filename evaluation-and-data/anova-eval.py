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

print("Weighted AVG-Score per model (weighted by #Queries across all its datasets):")
for model_name, model_results in data.items():
    num = sum(m.avg_score * m.n_queries for m in model_results.values())
    den = sum(m.n_queries for m in model_results.values())
    w_avg = num / den if den > 0 else 0.0
    print(f"{model_name}: {w_avg:.6f}")

all_datasets = set()
for model in data.values():
    all_datasets |= set(model)

rows = []
for d in sorted(all_datasets):
    for mode in ["json", "structured"]:
        num = 0.0
        den = 0
        for k, results in data.items():
            if group_key(k) != mode:
                continue
            m = results.get(d)
            if m:
                num += m.avg_score * m.n_queries
                den += m.n_queries
        w_avg = num / den if den > 0 else 0.0
        rows.append({"dataset": d, "mode": mode, "weighted_avg": w_avg})

df = pd.DataFrame(rows)
df = df.pivot(index="dataset", columns="mode", values="weighted_avg").dropna()
long_df = df.reset_index().melt(id_vars="dataset", value_name="weighted_avg", var_name="mode")

anova = AnovaRM(long_df, depvar="weighted_avg", subject="dataset", within=["mode"]).fit()
print(anova.summary())
p_value = float(anova.anova_table["Pr > F"]["mode"])
print(f"p-value: {p_value:.6f}")
if p_value < 0.05:
    print("Difference is statistically significant at alpha = 0.05.")
else:
    print("No statistically significant difference at alpha = 0 = 0.05.")
