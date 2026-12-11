# Conformal Prediction Under Class Imbalance: A Controlled Benchmark and a Simple Rare-Pooled Fix

The whole project is in **one notebook**: [`conformal_imbalance.ipynb`](conformal_imbalance.ipynb).

**Question.** Conformal prediction promises that a prediction *set* contains the true label 90% of the time.
Does this still hold for **rare (minority) classes** when the data is imbalanced, and what does it cost to fix it?

**What the notebook does**
- Compares 9 methods: 1 non-conformal baseline (Naive), 3 marginal conformal (LAC, APS, RAPS), 3 class-conditional conformal (CC-LAC, CC-APS, CC-RAPS) and 2 versions of our **Rare-Pooled (RP)** method
- on 4 public datasets, 2 models (Logistic Regression, Random Forest), 5 imbalance ratios (1, 5, 10, 20, 50) and 3 target levels (α = 0.05, 0.10, 0.20)
- with **10 repeated runs** (seeds 0-9), reported as **mean ± SD**.

## 1. Setup
Tested with **Python 3.9.13** on Windows 11 (CPU only, no GPU).

```bash
pip install -r requirements.txt
```
Versions (pinned in `requirements.txt`): numpy 1.26.4, scipy 1.11.4, pandas 2.1.4, scikit-learn 1.3.2, matplotlib 3.8.2, jupyter.

## 2. Run
Open `conformal_imbalance.ipynb` in Jupyter (or VS Code) and choose **Run All**. It takes about 2-3 minutes.
Or from the command line:
```bash
jupyter nbconvert --to notebook --execute conformal_imbalance.ipynb
```
It downloads the datasets (first run only, into `data/`), runs all experiments, and writes
`results/raw_results.csv`, the tables in `results/tables/` and the figures in `results/figures/`.

## 3. Data
| Dataset | Source | Samples | Features | Classes |
|---|---|---|---|---|
| digits | UCI Optical Digits, bundled with scikit-learn | 1,797 | 64 | 10 |
| pendigits | UCI Pen-Based Digits, OpenML id **32** | 10,992 | 16 | 10 |
| satimage | Statlog Landsat Satellite, OpenML id **182** | 6,430 | 36 | 6 |
| letter | UCI Letter Recognition, OpenML id **6** | 20,000 | 16 | 26 |

## 4. Reproducibility
- **Fixed seeds:** seeds 0-9 control the imbalance, the split, the Random Forest and the APS/RAPS randomness. Running the notebook again gives the same `raw_results.csv`.
- **Splits:** stratified 60% train / 20% calibration / 20% test inside each class; the three parts never overlap.
- **No leakage:** the model (and its scaler) is trained on the training part only; the calibration part is used only for thresholds; the test part only for results. RP decides rare classes from training counts only.

## 5. Files
```
conformal_imbalance.ipynb   the whole project (code + results + figures)
requirements.txt            library versions
results/raw_results.csv     all raw results (10,800 rows)
results/tables/             Tables 2-5 of the paper
results/figures/            Figures 1-3 of the paper
paper/paper.pdf             the paper
```
