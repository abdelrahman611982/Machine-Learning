# Conformal Prediction Under Class Imbalance: A Controlled Benchmark and a Simple Rare-Pooled Fix

Code for the paper *"Conformal Prediction Under Class Imbalance: A Controlled Benchmark and a Simple Rare-Pooled Fix"*.

**Question.** Conformal prediction promises that a prediction *set* contains the true label 90% of the time.
Does this promise still hold for **rare (minority) classes** when the data are imbalanced, and what does it cost to fix it?

**What this repository does**
- Benchmarks 9 set-prediction methods (1 non-conformal baseline + 3 marginal conformal + 3 class-conditional conformal + 2 versions of our proposed **Rare-Pooled (RP)** method)
- on 4 public tabular datasets, 2 classifiers (Logistic Regression and Random Forest), 5 imbalance ratios (1, 5, 10, 20, 50), 3 target levels (α = 0.05, 0.10, 0.20)
- with **10 repeated runs** (seeds 0-9) and reports **mean ± SD**.

## 1. Setup

Tested with **Python 3.9.13** on Windows 11 (CPU only, no GPU needed).

```bash
git clone <this-repo-url>
cd <repo-folder>
python -m venv venv
# Windows:  venv\Scripts\activate      Linux/macOS:  source venv/bin/activate
pip install -r requirements.txt
```

Library versions (pinned in `requirements.txt`): numpy 1.26.4, scipy 1.11.4, pandas 2.1.4, scikit-learn 1.3.2, matplotlib 3.8.2.

> Windows note: if you get `DLL load failed ... The filename or extension is too long`, create the virtual
> environment in a short path (for example `C:\venv`).

## 2. Run (reproduces every number in the paper)

```bash
python run_all.py
```

Takes about 2-3 minutes on a laptop. It
1. downloads the datasets (first run only, cached in `data/`),
2. runs all experiments and writes `results/raw_results.csv` (one row per dataset × model × ratio × seed × α × method),
3. writes the paper's tables to `results/tables/` and figures to `results/figures/`.

You can also run the two steps separately: `python src/experiment.py` then `python src/make_report.py` (from the repository root).

## 3. Data

| Dataset | Source | Samples | Features | Classes |
|---|---|---|---|---|
| digits | UCI Optical Digits, bundled with scikit-learn (`load_digits`) | 1,797 | 64 | 10 |
| pendigits | UCI Pen-Based Digits, OpenML id **32** | 10,992 | 16 | 10 |
| satimage | Statlog Landsat Satellite, OpenML id **182** | 6,430 | 36 | 6 |
| letter | UCI Letter Recognition, OpenML id **6** | 20,000 | 16 | 26 |

OpenML datasets are fetched by their fixed id with `sklearn.datasets.fetch_openml(data_id=...)`, so the exact version is pinned.

## 4. Reproducibility details
- **Fixed seeds:** seeds 0-9 control the imbalance subsampling, the data split, the Random Forest and the APS/RAPS randomisation. Running `run_all.py` twice gives byte-identical `raw_results.csv`.
- **Splits:** stratified 60% train / 20% calibration / 20% test, built separately inside each class. The three sets never overlap.
- **No leakage:** the classifier (and the `StandardScaler` inside the Logistic-Regression pipeline) is fitted on the training set only; the calibration set is used only to compute conformal thresholds; the test set is used only for evaluation. The RP grouping is decided from training counts only.
- **Imbalance protocol:** the second half of the classes (by label index) are minority classes; each keeps 1/ratio of its samples (min. 5).

## 5. Repository structure
```
run_all.py              one-command reproduction
requirements.txt        pinned library versions
src/data.py             dataset loading, imbalance, stratified 3-way split
src/conformal.py        conformal scores (LAC/APS/RAPS), marginal / class-conditional / rare-pooled calibration, metrics
src/experiment.py       full experimental grid
src/make_report.py      tables and figures
results/raw_results.csv all raw results
results/tables/         Tables 1-4 of the paper (CSV + HTML)
results/figures/        Figures 1-3 of the paper
paper/                  the paper (PDF)
```

## 6. Methods in one line each
| Name | Type | Threshold |
|---|---|---|
| Naive | not conformal | add labels until the model's own probabilities sum to 1-α |
| LAC / APS / RAPS | marginal conformal | one threshold for all classes |
| CC-LAC / CC-APS / CC-RAPS | class-conditional (Mondrian) | one threshold per class |
| **RP-LAC / RP-APS (ours)** | rare-pooled | own threshold for frequent classes, one shared threshold for rare classes (rare = fewer than 3·⌈1/α⌉ training samples) |
