"""
conformal.py - Conformal prediction methods for classification.

All functions work on predicted probabilities `probs` with shape (n_samples, n_classes)
coming from ANY trained classifier (model.predict_proba).

Idea of conformal prediction (split / inductive version):
  1. Compute a "non-conformity score" s(x, y) on a held-out CALIBRATION set:
     a big score means "label y looks strange for input x".
  2. Take the (1 - alpha) quantile q of the calibration scores (with a small finite-sample correction).
  3. For a new test input x, the prediction SET is every label k with s(x, k) <= q.
  Guarantee: P(true label is in the set) >= 1 - alpha  (marginal coverage).

Class-conditional ("Mondrian") version: compute one threshold q_k per class k using only the
calibration points whose true label is k. Guarantee: P(y in set | y = k) >= 1 - alpha for EVERY class.

Our proposal (RP, Rare-Pooled): classes with enough data keep their own threshold, and all rare
classes share one pooled threshold. Guarantee: per-class coverage for frequent classes and
group coverage for the rare group, without the useless "include every rare label" sets.
"""
import numpy as np


# ----------------------------------------------------------------------------------------------
# 1) Non-conformity scores
# ----------------------------------------------------------------------------------------------
def score_all_labels(probs, method, u=None, lam=0.01, k_reg=2):
    """Return a matrix S (n, K) where S[i, k] = score of label k for sample i.

    method:
      'lac'  : S = 1 - p_k                                  (Sadinle et al., 2019)
      'aps'  : S = sum of probs ranked above k + u * p_k     (Romano et al., 2020)
      'raps' : APS + lam * max(0, rank(k) - k_reg)           (Angelopoulos et al., 2021)
    u: uniform random numbers in [0,1], one per sample (randomisation used by APS/RAPS).
    """
    n, K = probs.shape
    if method == "lac":
        return 1.0 - probs

    if u is None:
        u = np.ones(n)
    order = np.argsort(-probs, axis=1, kind="stable")          # labels sorted by prob (high -> low)
    sorted_p = np.take_along_axis(probs, order, axis=1)
    cum_before = np.cumsum(sorted_p, axis=1) - sorted_p         # mass strictly above each rank
    sorted_scores = cum_before + u[:, None] * sorted_p
    if method == "raps":
        ranks = np.arange(1, K + 1)[None, :]                    # rank 1 = most likely label
        sorted_scores = sorted_scores + lam * np.maximum(0, ranks - k_reg)
    elif method != "aps":
        raise ValueError(method)
    # put scores back in the original label order
    S = np.empty_like(sorted_scores)
    np.put_along_axis(S, order, sorted_scores, axis=1)
    return S


# ----------------------------------------------------------------------------------------------
# 2) Conformal quantile
# ----------------------------------------------------------------------------------------------
def conformal_quantile(scores, alpha):
    """Finite-sample-corrected (1-alpha) quantile: the ceil((n+1)(1-alpha))-th smallest score.
    If there are too few scores (n < 1/alpha - 1) the quantile is +inf, i.e. the label is always
    included. This is exactly what the theory requires and is a key point of our study."""
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if n == 0 or k > n:
        return np.inf
    return np.sort(scores)[k - 1]


# ----------------------------------------------------------------------------------------------
# 3) Calibrate + predict
# ----------------------------------------------------------------------------------------------
def rare_pooled_groups(train_counts, alpha):
    """OUR PROPOSED GROUPING (Rare-Pooled Class-Conditional CP, "RP").
    A class is 'rare' if it has fewer than m = 3 * ceil(1/alpha) TRAINING examples
    (with a 60/20 split this means roughly fewer than 1/alpha calibration examples, which is
    exactly when the per-class quantile becomes infinite).
    Frequent classes keep their own group; all rare classes share ONE pooled group.
    The groups are decided from the TRAINING set only, so the calibration and test data stay
    exchangeable and the Mondrian guarantee still holds."""
    m = 3 * int(np.ceil(1 / alpha))
    K = len(train_counts)
    groups = np.arange(K)
    rare = np.flatnonzero(train_counts < m)
    if len(rare) > 0:
        groups[rare] = K                                        # one shared id for all rare classes
        if train_counts[rare].sum() < m:
            # even the pooled group is too small -> fall back to the marginal threshold (id -1)
            groups[rare] = -1
    return groups


def calibrate(cal_probs, cal_y, method, alpha, mode, rng, groups=None, **kw):
    """Return one threshold per class.
    mode='marginal': same threshold for every class (standard split conformal).
    mode='class'   : each class gets its own threshold (class-conditional / Mondrian).
    mode='group'   : classes in the same group share a threshold (used by our RP method)."""
    n, K = cal_probs.shape
    u = rng.uniform(size=n)
    S = score_all_labels(cal_probs, method, u=u, **kw)
    true_scores = S[np.arange(n), cal_y]                        # score of the TRUE label only
    if mode == "marginal":
        groups = np.zeros(K, dtype=int)
    elif mode == "class":
        groups = np.arange(K)
    elif mode != "group":
        raise ValueError(mode)
    thr = np.empty(K)
    for g in np.unique(groups):
        members = np.flatnonzero(groups == g)
        pool = true_scores if g == -1 else true_scores[np.isin(cal_y, members)]   # -1 = use all
        thr[members] = conformal_quantile(pool, alpha)
    return thr


def predict_sets(test_probs, method, thresholds, rng, **kw):
    """Boolean matrix (n, K): True if label k is inside the prediction set of sample i."""
    u = rng.uniform(size=len(test_probs))
    S = score_all_labels(test_probs, method, u=u, **kw)
    return S <= thresholds[None, :]


def naive_sets(test_probs, alpha):
    """NON-conformal baseline: add labels from most to least likely until the model's own
    probabilities sum to >= 1 - alpha. It trusts the model's probabilities blindly."""
    order = np.argsort(-test_probs, axis=1, kind="stable")
    sorted_p = np.take_along_axis(test_probs, order, axis=1)
    cum_before = np.cumsum(sorted_p, axis=1) - sorted_p
    keep_sorted = cum_before < (1 - alpha)                      # keep until mass reaches 1-alpha
    sets = np.zeros_like(keep_sorted)
    np.put_along_axis(sets, order, keep_sorted, axis=1)
    return sets


# ----------------------------------------------------------------------------------------------
# 4) Evaluation metrics
# ----------------------------------------------------------------------------------------------
def evaluate(sets, y, minority_classes, alpha):
    """Coverage and efficiency metrics for prediction sets."""
    K = sets.shape[1]
    covered = sets[np.arange(len(y)), y]
    per_class = np.array([covered[y == k].mean() if np.any(y == k) else np.nan for k in range(K)])
    minority = np.isin(y, minority_classes)
    return {
        "coverage": covered.mean(),                                 # should be >= 1 - alpha
        "set_size": sets.sum(axis=1).mean(),                        # smaller = more informative
        "minority_coverage": covered[minority].mean() if minority.any() else np.nan,
        "majority_coverage": covered[~minority].mean() if (~minority).any() else np.nan,
        "worst_class_coverage": np.nanmin(per_class),
        # CovGap (Ding et al., 2023): average distance of per-class coverage from the target, in %
        "cov_gap": 100 * np.nanmean(np.abs(per_class - (1 - alpha))),
        "minority_set_size": sets[minority].sum(axis=1).mean() if minority.any() else np.nan,
    }
