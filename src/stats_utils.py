"""
Paired significance tests for comparing two models evaluated on the SAME rows.

For each row we compute the absolute percentage error (APE) of model A and model B,
then test whether B's APE is lower than A's:
  - Wilcoxon signed-rank test (non-parametric, main test -- APE is heavily skewed)
  - paired t-test (reported alongside for reference)
both one-sided (H1: model B has lower error than model A).

Caveat: rows from the same part model (e.g. 500 listings of one GPU) are not independent,
so row-level p-values are optimistic. When `groups` is given we also report how many
held-out models (groups) B beats A on by median APE -- with only 1-5 held-out models per
part this is descriptive, not a formal test.
"""
import numpy as np
from scipy import stats


def ape(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    return np.abs(y_true - np.asarray(y_pred, dtype=float)) / y_true * 100


def paired_tests(y_true, pred_a, pred_b, groups=None) -> dict:
    """Compare model B (challenger) against model A (reference) on the same rows."""
    ape_a, ape_b = ape(y_true, pred_a), ape(y_true, pred_b)
    diff = ape_a - ape_b  # > 0 means B is better
    out = {
        "n": len(diff),
        "mape_a_pct": ape_a.mean(),
        "mape_b_pct": ape_b.mean(),
        "mean_ape_diff_pct": -diff.mean(),  # B minus A (negative = B better)
        "b_better_row_share": float((diff > 0).mean()),
    }
    if np.allclose(diff, 0):
        out.update(wilcoxon_p=1.0, ttest_p=1.0)
    else:
        out["wilcoxon_p"] = float(stats.wilcoxon(ape_a, ape_b, alternative="greater").pvalue)
        out["ttest_p"] = float(stats.ttest_rel(ape_a, ape_b, alternative="greater").pvalue)
    if groups is not None:
        groups = np.asarray(groups)
        uniq = np.unique(groups)
        wins = sum(np.median(ape_b[groups == g]) < np.median(ape_a[groups == g]) for g in uniq)
        out["n_groups"] = len(uniq)
        out["b_better_groups"] = int(wins)
    return out
