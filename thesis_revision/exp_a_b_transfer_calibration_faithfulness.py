"""Thesis revision (Dec 2026), answers to department comment 4 and the audit faithfulness check.

A. Cross-year transfer and calibration on the 17 common features:
   train on year Y (80 % stratified split, seed 42), evaluate on the 20 % test split of
   year Y and of every later year. Metrics: AUC, Brier, ECE (10 equal-width bins),
   calibration-in-the-large (mean predicted vs observed prevalence), calibration slope and
   intercept, per-decile table. 95 % CIs: bootstrap over test rows (1,000 resamples).
   Seed spread: within-year AUC for seeds {42, 7, 123, 2024, 31337}.
B. Faithfulness of the audit core: joint permutation of Core Group A
   {Age, BMI, GenHlth, HighBP, HighChol} on the test split versus joint permutation of
   5 features drawn at random from the other 12 (200 draws); and Spearman correlation
   between permutation-importance ranks and univariate |AUC - 0.5| ranks.

Usage: python -I thesis_revision/exp_a_b_transfer_calibration_faithfulness.py  (from repo root)
Outputs: thesis_revision/out/exp_a_*.csv, exp_b_*.csv, exp_ab_meta.json
"""
import json
import os
import platform
import sys
import time

import numpy as np
import pandas as pd
import sklearn
import xgboost
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "thesis_revision", "out")
os.makedirs(OUT, exist_ok=True)
YEARS = [2015, 2021, 2023]
TARGET = "Diabetes_binary"
CORE = ["Age", "BMI", "GenHlth", "HighBP", "HighChol"]
SEEDS = [42, 7, 123, 2024, 31337]
N_BOOT = 1000


def load(year):
    df = pd.read_csv(os.path.join(ROOT, "data", f"cdc_brfss_diabetes_{year}.csv"))
    return df


def common_features():
    cols = None
    for y in YEARS:
        c = set(load(y).columns) - {TARGET}
        cols = c if cols is None else cols & c
    order = [c for c in load(2023).columns if c in cols]
    return order


def make_models(seed):
    return {
        "LR": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")),
        "RF": RandomForestClassifier(n_estimators=200, random_state=seed, class_weight="balanced", n_jobs=-1),
        "XGB": XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8,
                             colsample_bytree=0.8, eval_metric="logloss", random_state=seed, n_jobs=-1),
    }


def split(df, feats, seed):
    X, y = df[feats], df[TARGET].astype(int)
    return train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)


def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return e


def cal_slope_intercept(y, p):
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(lp.reshape(-1, 1), y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def boot_ci(y, p, rng):
    n = len(y)
    aucs, briers = [], []
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        aucs.append(roc_auc_score(y[i], p[i]))
        briers.append(np.mean((p[i] - y[i]) ** 2))
    q = lambda a: (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))
    return q(aucs), q(briers)


def main():
    t0 = time.time()
    feats = common_features()
    assert len(feats) == 17, feats
    data = {y: split(load(y), feats, 42) for y in YEARS}
    rng = np.random.default_rng(20261212)
    rows, deciles = [], []
    fitted = {}
    for ty in YEARS:
        Xtr, _, ytr, _ = data[ty]
        for name, m in make_models(42).items():
            m.fit(Xtr, ytr)
            fitted[(ty, name)] = m
            for ey in [y for y in YEARS if y >= ty]:
                _, Xte, _, yte = data[ey]
                yv = yte.to_numpy()
                p = m.predict_proba(Xte)[:, 1]
                (alo, ahi), (blo, bhi) = boot_ci(yv, p, rng)
                slope, inter = cal_slope_intercept(yv, p)
                rows.append(dict(train=ty, test=ey, model=name, n_test=len(yv),
                                 auc=roc_auc_score(yv, p), auc_lo=alo, auc_hi=ahi,
                                 brier=brier_score_loss(yv, p), brier_lo=blo, brier_hi=bhi,
                                 ece=ece(yv, p), mean_pred=float(p.mean()), observed=float(yv.mean()),
                                 cal_slope=slope, cal_intercept=inter))
                q = pd.qcut(p, 10, labels=False, duplicates="drop")
                for d in sorted(set(q)):
                    mk = q == d
                    deciles.append(dict(train=ty, test=ey, model=name, decile=int(d) + 1,
                                        n=int(mk.sum()), mean_pred=float(p[mk].mean()),
                                        observed=float(yv[mk].mean())))
                print(ty, ey, name, round(rows[-1]["auc"], 4), round(rows[-1]["brier"], 4),
                      f"{time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "exp_a_transfer_calibration.csv"), index=False)
    pd.DataFrame(deciles).to_csv(os.path.join(OUT, "exp_a_calibration_deciles.csv"), index=False)

    # seed spread, within-year
    srows = []
    for y in YEARS:
        df = load(y)
        for s in SEEDS:
            Xtr, Xte, ytr, yte = split(df, feats, s)
            for name, m in make_models(s).items():
                m.fit(Xtr, ytr)
                p = m.predict_proba(Xte)[:, 1]
                srows.append(dict(year=y, seed=s, model=name, auc=roc_auc_score(yte, p),
                                  brier=brier_score_loss(yte, p)))
        print("seeds", y, f"{time.time() - t0:.0f}s", flush=True)
    sd = pd.DataFrame(srows)
    sd.to_csv(os.path.join(OUT, "exp_a_seed_spread.csv"), index=False)

    # B. faithfulness and univariate comparison (within-year, seed 42 models)
    frows, rrows = [], []
    others = [f for f in feats if f not in CORE]
    for y in YEARS:
        _, Xte, _, yte = data[y]
        yv = yte.to_numpy()
        uni = {f: abs(roc_auc_score(yv, Xte[f].to_numpy()) - 0.5) for f in feats}
        for name in ["LR", "RF", "XGB"]:
            m = fitted[(y, name)]
            base = roc_auc_score(yv, m.predict_proba(Xte)[:, 1])
            prng = np.random.default_rng(42)

            def drop(cols):
                Xp = Xte.copy()
                perm = prng.permutation(len(Xp))
                for c in cols:  # joint permutation keeps the selected columns' rows together
                    Xp[c] = Xte[c].to_numpy()[perm]
                return base - roc_auc_score(yv, m.predict_proba(Xp)[:, 1])

            core_drops = [drop(CORE) for _ in range(5)]
            rand_drops = [drop(list(prng.choice(others, 5, replace=False))) for _ in range(200)]
            frows.append(dict(year=y, model=name, base_auc=base, core_drop=float(np.mean(core_drops)),
                              random5_drop_mean=float(np.mean(rand_drops)),
                              random5_drop_max=float(np.max(rand_drops)),
                              share_random_ge_core=float(np.mean(np.array(rand_drops) >= np.mean(core_drops)))))
            single = {f: float(np.mean([drop([f]) for _ in range(5)])) for f in feats}
            rho, pv = spearmanr([single[f] for f in feats], [uni[f] for f in feats])
            top5_pi = sorted(feats, key=lambda f: -single[f])[:5]
            top5_uni = sorted(feats, key=lambda f: -uni[f])[:5]
            rrows.append(dict(year=y, model=name, spearman_pi_vs_univariate=rho, p_value=pv,
                              top5_pi="|".join(top5_pi), top5_univariate="|".join(top5_uni),
                              top5_overlap=len(set(top5_pi) & set(top5_uni))))
            print("faith", y, name, f"{time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(frows).to_csv(os.path.join(OUT, "exp_b_faithfulness.csv"), index=False)
    pd.DataFrame(rrows).to_csv(os.path.join(OUT, "exp_b_univariate_rank.csv"), index=False)

    meta = dict(script=os.path.basename(__file__), run_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                seconds=round(time.time() - t0), python=sys.version.split()[0], platform=platform.platform(),
                sklearn=sklearn.__version__, xgboost=xgboost.__version__, numpy=np.__version__,
                pandas=pd.__version__, features=feats, n_boot=N_BOOT, seeds=SEEDS, core=CORE)
    json.dump(meta, open(os.path.join(OUT, "exp_ab_meta.json"), "w"), indent=2)
    print("done", meta["seconds"], "s")


if __name__ == "__main__":
    main()
