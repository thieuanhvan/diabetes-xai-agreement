"""Sensitivity of the cross-year transfer (experiment A) to Income coding.
BRFSS codes household income in 8 (2015), 11 (2021) and 7 (2023) brackets, so the raw code
means a different amount in each year. Here Income is pooled into 5 brackets common to all
three releases (<15K, 15-25K, 25-35K, 35-50K, >=50K) before training and testing; models and
split are as in experiment A (seed 42). Also reports the transfer with Income dropped.
Output: thesis_revision/out/exp_e_income_transfer.csv"""
import os, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss
sys.path.insert(0, os.path.join(os.getcwd(), "thesis_revision"))
import exp_a_b_transfer_calibration_faithfulness as A

MAP = {2015: {1: 1, 2: 1, 3: 2, 4: 2, 5: 3, 6: 4, 7: 5, 8: 5},
       2021: {1: 1, 2: 1, 3: 2, 4: 2, 5: 3, 6: 4, 7: 5, 8: 5, 9: 5, 10: 5, 11: 5},
       2023: {1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 5, 7: 5}}
feats = A.common_features()
rows = []
for variant in ["raw", "harmonised", "dropped"]:
    data = {}
    for y in A.YEARS:
        df = A.load(y).copy()
        if variant == "harmonised":
            df["Income"] = df["Income"].round().astype(int).map(MAP[y])
            assert df["Income"].notna().all()
        data[y] = df
    fs = [f for f in feats if not (variant == "dropped" and f == "Income")]
    for ytr in A.YEARS:
        Xtr, Xte, ytr_, yte = A.split(data[ytr], fs, 42)
        for name in ["XGB", "LR"]:
            m = A.make_models(42)[name].fit(Xtr, ytr_)
            for yts in [y for y in A.YEARS if y >= ytr]:
                _, X2, _, y2 = A.split(data[yts], fs, 42)
                p = m.predict_proba(X2)[:, 1]
                rows.append(dict(variant=variant, model=name, train=ytr, test=yts, auc=roc_auc_score(y2, p),
                                 brier=brier_score_loss(y2, p), mean_pred=p.mean(), observed=y2.mean()))
                print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv("thesis_revision/out/exp_e_income_transfer.csv", index=False)
