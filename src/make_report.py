"""
make_report.py - Turns results/raw_results.csv into the tables (CSV + HTML) and figures used in the paper.

Aggregation rule (used everywhere): for each seed we first average over the requested
datasets/models, then report mean +- standard deviation ACROSS THE 10 SEEDS.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(RES, "figures")
TAB = os.path.join(RES, "tables")
os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)

ORDER = ["Naive", "LAC", "APS", "RAPS", "CC-LAC", "CC-APS", "CC-RAPS", "RP-LAC", "RP-APS"]
METRICS = {"coverage": "Overall cov.", "minority_coverage": "Minority cov.",
           "worst_class_coverage": "Worst-class cov.", "set_size": "Avg. set size",
           "cov_gap": "CovGap (%)"}
STYLE = {"Naive": ("#888888", ":"), "LAC": ("#1f77b4", "-"), "APS": ("#17becf", "-"),
         "CC-LAC": ("#d62728", "--"), "CC-APS": ("#ff7f0e", "--"),
         "RP-LAC": ("#2ca02c", "-"), "RP-APS": ("#9467bd", "-")}


def per_seed(d, keys):
    return d.groupby(keys + ["seed"])[list(METRICS)].mean().reset_index()


def mean_sd(d, keys):
    s = per_seed(d, keys)
    return s.groupby(keys)[list(METRICS)].agg(["mean", "std"])


def fmt(m, s, metric):
    return f"{m:.2f} ± {s:.2f}" if metric in ("set_size", "cov_gap") else f"{m:.3f} ± {s:.3f}"


def html_table(df, path, caption_id):
    with open(path, "w", encoding="utf-8") as f:
        f.write(df.to_html(index=False, escape=False, border=0, classes="tbl"))


def main_table(df, alpha=0.1, ratios=(1, 10, 50)):
    d = df[(df.alpha == alpha) & (df.ratio.isin(ratios))]
    agg = mean_sd(d, ["ratio", "method"])
    rows = []
    for r in ratios:
        for m in ORDER:
            row = {"Ratio": r, "Method": m}
            for met, name in METRICS.items():
                row[name] = fmt(agg.loc[(r, m), (met, "mean")], agg.loc[(r, m), (met, "std")], met)
            rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(TAB, "table2_main.csv"), index=False)
    html_table(t, os.path.join(TAB, "table2_main.html"), "2")
    return t


def per_dataset_table(df, alpha=0.1, ratio=10, methods=("LAC", "APS", "CC-LAC", "RP-LAC", "RP-APS")):
    d = df[(df.alpha == alpha) & (df.ratio == ratio) & (df.method.isin(methods))]
    agg = mean_sd(d, ["dataset", "method"])
    ncal = df[(df.ratio == ratio)].groupby("dataset").n_cal_minority_min.mean()
    rows = []
    for ds in ["digits", "pendigits", "satimage", "letter"]:
        row = {"Dataset": ds, "Min. cal. / minority class": f"{ncal[ds]:.0f}"}
        for m in methods:
            cm, cs = agg.loc[(ds, m), ("minority_coverage", "mean")], agg.loc[(ds, m), ("minority_coverage", "std")]
            sm = agg.loc[(ds, m), ("set_size", "mean")]
            row[m] = f"{cm:.3f} ± {cs:.3f}<br><small>size {sm:.2f}</small>"
        rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(TAB, "table3_per_dataset.csv"), index=False)
    html_table(t, os.path.join(TAB, "table3_per_dataset.html"), "3")
    return t


def per_model_table(df, alpha=0.1, ratio=10, methods=("Naive", "LAC", "CC-LAC", "RP-LAC")):
    d = df[(df.alpha == alpha) & (df.ratio == ratio) & (df.method.isin(methods))]
    agg = mean_sd(d, ["model", "method"])
    acc = df[(df.ratio == ratio)].groupby(["model", "seed"]).accuracy.mean().groupby("model").agg(["mean", "std"])
    rows = []
    for mod, label in [("logreg", "Logistic Regression"), ("rf", "Random Forest")]:
        row = {"Model": label, "Accuracy": f"{acc.loc[mod, 'mean']:.3f} ± {acc.loc[mod, 'std']:.3f}"}
        for m in methods:
            row[m] = (f"{agg.loc[(mod, m), ('minority_coverage', 'mean')]:.3f}"
                      f"<br><small>size {agg.loc[(mod, m), ('set_size', 'mean')]:.2f}</small>")
        rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(TAB, "table4_per_model.csv"), index=False)
    html_table(t, os.path.join(TAB, "table4_per_model.html"), "4")
    return t


def line_figure(df, metric, ylabel, fname, alpha=0.1, target=None, logy=False):
    d = df[df.alpha == alpha]
    agg = mean_sd(d, ["ratio", "method"])
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    ratios = sorted(d.ratio.unique())
    for m, (c, ls) in STYLE.items():
        mu = [agg.loc[(r, m), (metric, "mean")] for r in ratios]
        sd = [agg.loc[(r, m), (metric, "std")] for r in ratios]
        ax.errorbar(ratios, mu, yerr=sd, label=m, color=c, linestyle=ls, marker="o", ms=4, capsize=3, lw=1.6)
    if target is not None:
        ax.axhline(target, color="black", lw=0.8, ls="-.", label=f"target {target}")
    ax.set_xscale("log"); ax.set_xticks(ratios); ax.set_xticklabels([str(r) for r in ratios])
    if logy:
        ax.set_yscale("log")
        ax.set_yticks([1, 1.5, 2, 3, 5, 8])
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Imbalance ratio (majority : minority)"); ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3); ax.legend(fontsize=7.5, ncol=2, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, fname), dpi=200); plt.close(fig)


def alpha_figure(df, ratio=10, methods=("LAC", "CC-LAC", "RP-LAC", "RP-APS")):
    d = df[(df.ratio == ratio) & (df.method.isin(methods))]
    agg = mean_sd(d, ["alpha", "method"])
    alphas = sorted(d.alpha.unique())
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.3))
    w = 0.2
    for i, m in enumerate(methods):
        c = STYLE[m][0]
        x = np.arange(len(alphas)) + (i - 1.5) * w
        axes[0].bar(x, [agg.loc[(a, m), ("minority_coverage", "mean")] for a in alphas], w,
                    yerr=[agg.loc[(a, m), ("minority_coverage", "std")] for a in alphas], color=c, label=m, capsize=2)
        axes[1].bar(x, [agg.loc[(a, m), ("set_size", "mean")] for a in alphas], w,
                    yerr=[agg.loc[(a, m), ("set_size", "std")] for a in alphas], color=c, label=m, capsize=2)
    for ax, yl in zip(axes, ["Minority coverage", "Avg. set size"]):
        ax.set_xticks(np.arange(len(alphas))); ax.set_xticklabels([f"α={a:g}" for a in alphas])
        ax.set_ylabel(yl); ax.grid(axis="y", alpha=0.3)
    for a_i, a in enumerate(alphas):
        axes[0].hlines(1 - a, a_i - 0.45, a_i + 0.45, color="black", lw=1, ls="-.")
    axes[0].legend(fontsize=7.5, frameon=False, loc="lower left")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig3_alpha_ablation.png"), dpi=200); plt.close(fig)


def datasets_table(df):
    info = {"digits": ("UCI Optical Digits (scikit-learn)", 1797, 64, 10),
            "pendigits": ("UCI Pen Digits (OpenML id 32)", 10992, 16, 10),
            "satimage": ("Statlog Landsat Satellite (OpenML id 182)", 6430, 36, 6),
            "letter": ("UCI Letter Recognition (OpenML id 6)", 20000, 16, 26)}
    rows = [{"Dataset": k, "Source": v[0], "Samples": f"{v[1]:,}", "Features": v[2], "Classes": v[3],
             "Minority classes": v[3] - v[3] // 2} for k, v in info.items()]
    t = pd.DataFrame(rows)
    html_table(t, os.path.join(TAB, "table1_datasets.html"), "1")
    return t


def regime_table(df, alpha=0.1):
    """Table 5: what RP does in each (dataset, ratio) cell and how it compares with CC-LAC.
    The regime is recomputed exactly as in the experiment (from training counts only)."""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from data import load_dataset, make_imbalanced, stratified_three_way_split
    from conformal import rare_pooled_groups
    d = df[(df.alpha == alpha) & (df.ratio > 1)]
    agg = mean_sd(d, ["dataset", "ratio", "method"])
    rows = []
    for ds in ["digits", "pendigits", "satimage", "letter"]:
        X, y = load_dataset(ds)
        for r in sorted(d.ratio.unique()):
            rng = np.random.default_rng(0)
            Xi, yi, _ = make_imbalanced(X, y, r, rng)
            tr, _, _ = stratified_three_way_split(yi, rng)
            g = rare_pooled_groups(np.bincount(yi[tr]), alpha)
            regime = "fallback" if (g == -1).any() else ("pooled" if (g == len(g)).any() else "= CC")
            row = {"Dataset": ds, "Ratio": r, "RP regime": regime}
            for m in ["APS", "CC-LAC", "RP-LAC", "RP-APS"]:
                row[m] = (f"{agg.loc[(ds, r, m), ('minority_coverage', 'mean')]:.2f}"
                          f" / {agg.loc[(ds, r, m), ('set_size', 'mean')]:.2f}")
            rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(TAB, "table5_regimes.csv"), index=False)
    html_table(t, os.path.join(TAB, "table5_regimes.html"), "5")
    return t

def main():
    df = pd.read_csv(os.path.join(RES, "raw_results.csv"))
    datasets_table(df)
    print(main_table(df).to_string())
    print(per_dataset_table(df).to_string())
    print(per_model_table(df).to_string())
    line_figure(df, "minority_coverage", "Coverage on minority classes", "fig1_minority_coverage.png", target=0.9)
    line_figure(df, "set_size", "Average prediction-set size", "fig2_set_size.png", logy=True)
    alpha_figure(df)
    print(regime_table(df).to_string())
    # extra numbers quoted in the text
    d = df[df.alpha == 0.1]
    print(d.groupby(["dataset", "ratio"]).n_cal_minority_min.mean().unstack())
    print("accuracy:\n", df.groupby(["dataset", "model"]).accuracy.mean().unstack().round(3))


if __name__ == "__main__":
    main()
