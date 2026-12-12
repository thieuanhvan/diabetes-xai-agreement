"""Core Group A per model (6 vectors each: 3 years x SHAP/PI) under two A|B rules:
BreakEven (used in the thesis; equals the above-mean set) and published cABC (min of Pareto, BreakEven)."""
import os, sys
import pandas as pd
sys.path.insert(0, os.getcwd())
from src.evaluation.agreement_metrics import cabc_group_a_standard
rows = []
models = {"xgboost": "XGB", "random_forest": "RF", "logistic_regression": "LR"}
sets = {}
for y in [2015, 2021, 2023]:
    for m in models:
        for meth, path in [("PI", f"outputs/cdc_brfss_diabetes_{y}/fi/{m}_feature_importance.csv"),
                           ("SHAP", f"outputs/cdc_brfss_diabetes_{y}/shap/{m}_shap_feature_importance.csv")]:
            s = pd.read_csv(path).set_index("feature")["importance"].abs()
            be = set(s[s > s.mean()].index)
            st = set(cabc_group_a_standard(s))
            sets[(y, m, meth)] = (be, st)
            rows.append(dict(year=y, model=models[m], method=meth, breakeven="|".join(sorted(be)), standard="|".join(sorted(st))))
pd.DataFrame(rows).to_csv("thesis_revision/out/exp_c_group_a_vectors.csv", index=False)
out = []
for m, lab in list(models.items()) + [("all", "Tất cả")]:
    keys = [k for k in sets if m == "all" or k[1] == m]
    for i, rule in enumerate(["BreakEven", "cABC"]):
        core = set.intersection(*[sets[k][i] for k in keys])
        out.append(dict(model=lab, rule=rule, n_vectors=len(keys), core="|".join(sorted(core))))
df = pd.DataFrame(out); df.to_csv("thesis_revision/out/exp_c_core_by_model.csv", index=False); print(df.to_string(index=False))
