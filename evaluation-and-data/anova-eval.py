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
parser.add_argument("--pattern1", required=True)
parser.add_argument("--pattern2", required=True)
parser.add_argument("--pattern3", required=True)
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
group1 = df[df["name"].str.match(args.pattern1)].sort_values("model_base")
group2 = df[df["name"].str.match(args.pattern2)].sort_values("model_base")
group3 = df[df["name"].str.match(args.pattern3)].sort_values("model_base")

metrics = ["avg_time", "n_tokens", "n_queries", "f1_cell", "cardinality", "tuple_constraint", "avg_score"]
results = []

for metric in metrics:
    # Reshape to long format for AnovaRM
    long_data = []
    for i in range(len(group1)):
        long_data.append({"subject": i, "group": "pattern1", "value": group1[metric].iloc[i]})
        long_data.append({"subject": i, "group": "pattern2", "value": group2[metric].iloc[i]})
        long_data.append({"subject": i, "group": "pattern3", "value": group3[metric].iloc[i]})

    df_long = pd.DataFrame(long_data)

    # Perform repeated measures ANOVA
    aovrm = AnovaRM(df_long, 'value', 'subject', within=['group'])
    res = aovrm.fit()

    # Extract F-statistic and p-value
    f_stat = res.anova_table['F Value']['group']
    pval = res.anova_table['Pr > F']['group']

    results.append({"metric": metric, "F_statistic": f_stat, "pvalue": pval})

print(pd.DataFrame(results).to_string(index=False))
