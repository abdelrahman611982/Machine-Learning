"""
data.py - Loading datasets, creating controlled class imbalance, and splitting without leakage.
"""
import os
import numpy as np
from sklearn.datasets import load_digits, fetch_openml
from sklearn.preprocessing import LabelEncoder

DATA_HOME = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

# name -> (source, OpenML id). OpenML ids pin the exact dataset version.
DATASETS = {
    "digits":    ("sklearn", None),   # 1,797 samples, 64 features, 10 classes (UCI optical digits)
    "pendigits": ("openml", 32),      # 10,992 samples, 16 features, 10 classes
    "satimage":  ("openml", 182),     # 6,430 samples, 36 features, 6 classes
    "letter":    ("openml", 6),       # 20,000 samples, 16 features, 26 classes
}


def load_dataset(name):
    """Return X (float array) and y (integer labels 0..K-1)."""
    source, oid = DATASETS[name]
    if source == "sklearn":
        X, y = load_digits(return_X_y=True)
    else:
        d = fetch_openml(data_id=oid, as_frame=False, parser="auto", data_home=DATA_HOME)
        X, y = d.data, d.target
    y = LabelEncoder().fit_transform(y)
    return np.asarray(X, dtype=float), y


def make_imbalanced(X, y, ratio, rng, min_per_class=5):
    """Controlled imbalance: the second half of the classes become MINORITY classes.
    Each minority class keeps only 1/ratio of its samples (at least `min_per_class`).
    ratio = 1 means the original (balanced) data."""
    K = len(np.unique(y))
    minority = np.arange(K // 2, K)
    keep = []
    for k in range(K):
        idx = np.flatnonzero(y == k)
        if k in minority and ratio > 1:
            m = max(min_per_class, int(round(len(idx) / ratio)))
            idx = rng.choice(idx, size=m, replace=False)
        keep.append(idx)
    keep = np.concatenate(keep)
    return X[keep], y[keep], minority


def stratified_three_way_split(y, rng, frac_train=0.6, frac_cal=0.2):
    """Split indices into train / calibration / test (60/20/20) separately inside each class,
    so every class appears in every split in the same proportion. The three sets never overlap,
    so there is no leakage between training, calibration and testing."""
    tr, ca, te = [], [], []
    for k in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == k))
        n = len(idx)
        n_tr = max(1, int(round(frac_train * n)))
        n_ca = max(1, int(round(frac_cal * n)))
        n_ca = min(n_ca, n - n_tr - 1) if n - n_tr > 1 else max(0, n - n_tr)
        tr.append(idx[:n_tr]); ca.append(idx[n_tr:n_tr + n_ca]); te.append(idx[n_tr + n_ca:])
    return np.concatenate(tr), np.concatenate(ca), np.concatenate(te)
