"""
Train baseline / Ridge / gradient-boosting models for each part (CPU, GPU, RAM, SSD),
evaluate on the held-out-model validation set, and report MAPE/RMSE.

Uses data/processed_v2/{part}_train.csv and {part}_val.csv built by build_train_val_v2.py.

Note: this box doesn't have xgboost installed, so the tree model uses sklearn's
HistGradientBoostingRegressor instead (similar algorithm family, no extra install).
Swap in xgboost later by replacing `make_tree_model()` if desired.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from stats_utils import paired_tests

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed_v2"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

TARGET = "price"

# Per-part feature spec: numeric cols (imputed + scaled for Ridge), categorical cols (one-hot),
# and whether to fit Ridge on log(price) instead of price.
#
# use_log_target and the extra `format` feature for GPU were chosen by GroupKFold CV
# (grouped by model_query, so each fold tests on model(s) unseen in that fold's training
# data -- the same kind of generalization test as our held-out validation split) rather
# than by just eyeballing the single held-out val set, to avoid picking settings that
# happen to flatter that one set. Both only helped GPU:
#   - log(price) target:  GPU benefits (price scales more multiplicatively with
#                          performance tier there), but hurts CPU/RAM/SSD, where the
#                          price/score relationship is closer to linear already.
#   - `format` (auction/best_offer/buy_it_now): small, consistent help for GPU.
#   - `brand` (AIB vendor / manufacturer) was also tried, but has 100-240 distinct
#     values against only 1.5k-12k rows per part -- it overfits (worse CV score
#     everywhere) rather than helping, so it's left out.
FEATURE_SPEC = {
    "cpu": {
        "numeric": ["score", "days_before_ref"],
        "categorical": ["condition"],
        "use_log_target": False,
    },
    "gpu": {
        "numeric": ["score", "days_before_ref"],
        "categorical": ["condition", "format"],
        "use_log_target": True,
    },
    "ram": {
        "numeric": ["total_gb", "sticks", "speed_mhz", "cas_latency", "days_before_ref"],
        "categorical": ["ddr", "condition"],
        "use_log_target": False,
    },
    "ssd": {
        "numeric": ["capacity_gb", "health_pct", "days_before_ref"],
        "categorical": ["interface", "pcie_gen", "form_factor", "condition"],
        "use_log_target": False,
    },
}


def load_part(part: str):
    train = pd.read_csv(DATA / f"{part}_train.csv")
    val = pd.read_csv(DATA / f"{part}_val.csv")
    # drop rows with missing target or missing score (e.g. i5-6500 with no PassMark match)
    # Only drop rows missing the TARGET -- missing feature values are handled by the
    # SimpleImputer inside the pipeline, so we deliberately do NOT dropna on features
    # here (doing so previously threw away most of the RAM rows, since cas_latency
    # alone is missing on 1123/1530 of them).
    train = train.dropna(subset=[TARGET])
    val = val.dropna(subset=[TARGET])
    spec = FEATURE_SPEC[part]
    return train, val, spec


def make_preprocessor(spec, scale_numeric: bool):
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))
    numeric_pipe = Pipeline(numeric_steps)
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric_pipe, spec["numeric"]),
        ("cat", categorical_pipe, spec["categorical"]),
    ])


def make_baseline_predict(train: pd.DataFrame):
    """Rule-based baseline: median price per model (teammate's lookup-table method)."""
    median_by_model = train.groupby("model_query")[TARGET].median()
    overall_median = train[TARGET].median()

    def predict(df: pd.DataFrame) -> np.ndarray:
        return df["model_query"].map(median_by_model).fillna(overall_median).to_numpy()

    return predict


def evaluate(y_true, y_pred, label: str):
    mape = mean_absolute_percentage_error(y_true, y_pred) * 100
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    print(f"    {label:22s} MAPE={mape:6.2f}%   RMSE=${rmse:8.2f}")
    return {"model": label, "mape_pct": mape, "rmse": rmse}


def run_part(part: str, results: list, sig_rows: list):
    print(f"=== {part.upper()} ===")
    train, val, spec = load_part(part)
    if val.empty:
        print("  (no validation rows, skipping)")
        return

    use_log = spec.get("use_log_target", False)
    y_train = train[TARGET].to_numpy()
    y_val = val[TARGET].to_numpy()
    y_train_fit = np.log(y_train) if use_log else y_train

    X_train = train[spec["numeric"] + spec["categorical"]]
    X_val = val[spec["numeric"] + spec["categorical"]]

    # 1. Baseline: median price per model.
    #    NOTE: by construction this CANNOT predict held-out (unseen) models at all —
    #    it falls back to the overall median, which is exactly the failure mode we're
    #    testing for. Reported for comparison even though it's an unfair fight.
    baseline_predict = make_baseline_predict(train)
    pred_base = baseline_predict(val)
    results.append({"part": part, **evaluate(y_val, pred_base, "Baseline (median)")})

    # 2. Ridge regression on score + specs (log(price) target for GPU -- see FEATURE_SPEC note)
    ridge_pre = make_preprocessor(spec, scale_numeric=True)
    ridge = Pipeline([("pre", ridge_pre), ("model", Ridge(alpha=1.0))])
    ridge.fit(X_train, y_train_fit)
    pred_ridge = ridge.predict(X_val)
    if use_log:
        pred_ridge = np.exp(pred_ridge)
    results.append({"part": part, **evaluate(y_val, pred_ridge, "Ridge regression")})

    # 3. Gradient boosting (tree model) on score + specs.
    #    GPU hyperparameters picked via GroupKFold CV grouped by model_query; other
    #    parts use sklearn defaults since CV didn't show a clear win from tuning there.
    tree_pre = make_preprocessor(spec, scale_numeric=False)
    tree_kwargs = dict(random_state=42)
    if part == "gpu":
        tree_kwargs.update(learning_rate=0.02, max_iter=150, max_leaf_nodes=10, l2_regularization=1.0)
    tree = Pipeline([("pre", tree_pre), ("model", HistGradientBoostingRegressor(**tree_kwargs))])
    tree.fit(X_train, y_train_fit)
    pred_tree = tree.predict(X_val)
    if use_log:
        pred_tree = np.exp(pred_tree)
    results.append({"part": part, **evaluate(y_val, pred_tree, "Gradient boosting")})

    # 4. Paired significance tests vs. baseline (same validation rows for every model).
    for label, pred in [("Ridge regression", pred_ridge), ("Gradient boosting", pred_tree)]:
        row = paired_tests(y_val, pred_base, pred, groups=val["model_query"].to_numpy())
        sig_rows.append({"part": part, "comparison": f"{label} vs Baseline (median)", **row})
        print(f"    {label} vs baseline: APE diff={row['mean_ape_diff_pct']:+.2f} pts, "
              f"Wilcoxon p={row['wilcoxon_p']:.2e}, paired t p={row['ttest_p']:.2e}")
    row = paired_tests(y_val, pred_tree, pred_ridge, groups=val["model_query"].to_numpy())
    sig_rows.append({"part": part, "comparison": "Ridge regression vs Gradient boosting", **row})
    print()


def main():
    results, sig_rows = [], []
    for part in ["cpu", "gpu", "ram", "ssd"]:
        run_part(part, results, sig_rows)

    sig = pd.DataFrame(sig_rows)
    sig.to_csv(RESULTS / "significance_tests.csv", index=False)
    print("Saved paired significance tests to results/significance_tests.csv")

    df = pd.DataFrame(results)
    df.to_csv(RESULTS / "part_model_eval.csv", index=False)
    print("Saved full results table to results/part_model_eval.csv")
    print()
    print(df.pivot(index="part", columns="model", values="mape_pct").round(2))


if __name__ == "__main__":
    main()
