"""
experiment.py - Runs the full benchmark and saves one row per (dataset, model, ratio, seed, alpha, method).

For every repetition (seed):
  1. make the dataset imbalanced (ratio = 1, 5, 10, 20, 50)
  2. split 60% train / 20% calibration / 20% test, stratified by class
  3. train the classifier on TRAIN only
  4. compute probabilities on CALIBRATION and TEST
  5. build prediction sets with 9 methods and measure coverage and set size on TEST
"""
import time
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from data import load_dataset, make_imbalanced, stratified_three_way_split
from conformal import calibrate, predict_sets, naive_sets, evaluate, rare_pooled_groups

SEEDS = list(range(10))                  # 10 repeated runs -> mean +- SD
RATIOS = [1, 5, 10, 20, 50]              # majority:minority size ratio
ALPHAS = [0.05, 0.10, 0.20]              # target miscoverage (main results use 0.10)
DATASETS = ["digits", "pendigits", "satimage", "letter"]
MODELS = ["logreg", "rf"]          # a linear model and a tree ensemble

# 9 methods: (name, score function, mode)
METHODS = [
    ("Naive",      None,   None),         # non-conformal baseline
    ("LAC",        "lac",  "marginal"),
    ("APS",        "aps",  "marginal"),
    ("RAPS",       "raps", "marginal"),
    ("CC-LAC",     "lac",  "class"),      # CC = class-conditional (Mondrian)
    ("CC-APS",     "aps",  "class"),
    ("CC-RAPS",    "raps", "class"),
    ("RP-LAC",     "lac",  "group"),      # RP = our Rare-Pooled class-conditional method
    ("RP-APS",     "aps",  "group"),
]


def make_model(name, seed):
    if name == "logreg":
        # scaler is inside the pipeline -> it is fitted on the training data only (no leakage)
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    if name == "rf":
        return RandomForestClassifier(n_estimators=200, min_samples_leaf=1, n_jobs=-1, random_state=seed)
    raise ValueError(name)


def run(out_csv="results/raw_results.csv"):
    rows = []
    for ds in DATASETS:
        X_full, y_full = load_dataset(ds)
        for ratio in RATIOS:
            for seed in SEEDS:
                rng = np.random.default_rng(seed)
                X, y, minority = make_imbalanced(X_full, y_full, ratio, rng)
                tr, ca, te = stratified_three_way_split(y, rng)
                for model_name in MODELS:
                    t0 = time.time()
                    model = make_model(model_name, seed).fit(X[tr], y[tr])
                    p_cal, p_te = model.predict_proba(X[ca]), model.predict_proba(X[te])
                    acc = (p_te.argmax(1) == y[te]).mean()
                    K = p_cal.shape[1]
                    n_cal_min = np.bincount(y[ca], minlength=K)[minority].min()
                    train_counts = np.bincount(y[tr], minlength=K)
                    for alpha in ALPHAS:
                        for mname, score, mode in METHODS:
                            mrng = np.random.default_rng(seed * 1000 + 7)   # randomisation of APS/RAPS
                            if score is None:
                                sets = naive_sets(p_te, alpha)
                            else:
                                groups = rare_pooled_groups(train_counts, alpha) if mode == "group" else None
                                thr = calibrate(p_cal, y[ca], score, alpha, mode, mrng, groups=groups)
                                sets = predict_sets(p_te, score, thr, mrng)
                            res = evaluate(sets, y[te], minority, alpha)
                            rows.append(dict(dataset=ds, model=model_name, ratio=ratio, seed=seed,
                                             alpha=alpha, method=mname, accuracy=acc,
                                             n_cal_minority_min=n_cal_min, **res))
                    print(f"{ds:10s} ratio={ratio:3d} seed={seed} {model_name:6s} "
                          f"acc={acc:.3f} min_cal/class={n_cal_min:4d} ({time.time()-t0:.1f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    return df


if __name__ == "__main__":
    run()
