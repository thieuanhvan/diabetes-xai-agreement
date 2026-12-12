"""Distribution of each of the 17 common features in BRFSS 2015, 2021, 2023 (sample, unweighted).
Reports min/max code, mean per year and the standardized mean difference (SMD) of 2021 and 2023 vs 2015.
|SMD| >= 0.1 is flagged as a shift worth checking for a wording or coding change."""
import os
import numpy as np
import pandas as pd
ROOT = os.getcwd()
Y = [2015, 2021, 2023]
d = {y: pd.read_csv(f"data/cdc_brfss_diabetes_{y}.csv") for y in Y}
feats = [c for c in d[2023].columns if c != "Diabetes_binary"]
rows = []
for f in feats:
    r = dict(feature=f)
    for y in Y:
        x = d[y][f]
        r[f"min_{y}"], r[f"max_{y}"], r[f"mean_{y}"] = x.min(), x.max(), x.mean()
    for y in [2021, 2023]:
        a, b = d[2015][f], d[y][f]
        sd = np.sqrt((a.var() + b.var()) / 2)
        r[f"smd_{y}"] = (b.mean() - a.mean()) / sd if sd > 0 else 0.0
    r["flag"] = int(max(abs(r["smd_2021"]), abs(r["smd_2023"])) >= 0.1 or len({(r[f'min_{y}'], r[f'max_{y}']) for y in Y}) > 1)
    rows.append(r)
df = pd.DataFrame(rows)
df.to_csv("thesis_revision/out/exp_d_distribution_by_year.csv", index=False)
pd.set_option("display.width", 250)
print(df[["feature", "min_2015", "max_2015", "max_2021", "max_2023", "mean_2015", "mean_2021", "mean_2023", "smd_2021", "smd_2023", "flag"]].round(3).to_string(index=False))
print({y: round(d[y]["Diabetes_binary"].mean(), 4) for y in Y})
