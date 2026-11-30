"""
Grouped cross-validation for model selection, mimicking the December eBay test set: every fold
scores methods only on models the fold's training data never saw -- part models (eBay parts) or
GPU models (Jawa whole PCs). The same methods are also run on a random split, to show how much a
random split flatters models that memorize a price per model (gradient boosting).

Outputs:
  results/cv_part_models.csv   part x split x method: pooled MAPE, per-model MAPE mean/std, worst model
  results/cv_whole_pc.csv      split x whole-PC method: MAPE/RMSE, paired test vs current parts sum

Run from src/:  ../.venv/bin/python -W ignore cv_eval.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold, LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from gpu_features import gpu_features
from direct_whole_pc import fit_direct_models, predict_direct
from estimate_whole_pc import (build_model, fit_secondary_constants, load_jawa_sold, metrics, predict_parts,
                               predict_whole_pc, train_final_part_models)
from stats_utils import ape, paired_tests
from train_models import load_part, make_preprocessor

RESULTS = Path(__file__).resolve().parent.parent / "results"

# Feature that sets each part's price tier; log-transformed in the log-log models
KEY_FEATURE = {"cpu": "score", "gpu": "score", "ram": "total_gb", "ssd": "capacity_gb"}
CURRENT_PART = "Ridge (current)"
CURRENT_WHOLE = "Parts sum, current part models"
RANDOM_KFOLD = KFold(n_splits=5, shuffle=True, random_state=42)


class RidgePlusResidualTree(BaseEstimator, RegressorMixin):
    """Ridge for the price trend, plus a tree fitted to Ridge's training residuals"""

    def __init__(self, ridge, tree):
        self.ridge = ridge
        self.tree = tree

    def fit(self, X, y):
        self.ridge_ = clone(self.ridge).fit(X, y)
        self.tree_ = clone(self.tree).fit(X, y - self.ridge_.predict(X))
        return self

    def predict(self, X):
        return self.ridge_.predict(X) + self.tree_.predict(X)


def loglog_preprocessor(spec, key):
    others = [c for c in spec["numeric"] if c != key]
    key_pipe = Pipeline([("impute", SimpleImputer(strategy="median")), ("log", FunctionTransformer(np.log)),
                         ("scale", StandardScaler())])
    num_pipe = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat_pipe = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                         ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("key", key_pipe, [key]), ("num", num_pipe, others),
                              ("cat", cat_pipe, spec["categorical"])])


def part_methods(part, spec) -> dict:
    """{name: (model factory, fit on log price?)}"""
    key = KEY_FEATURE[part]
    current_log = spec.get("use_log_target", False)

    def loglog():
        return Pipeline([("pre", loglog_preprocessor(spec, key)), ("model", Ridge(alpha=1.0))])

    def residual_tree():
        # Leaves out the key feature, which would let the tree memorize a price per model
        no_key = {"numeric": [c for c in spec["numeric"] if c != key], "categorical": spec["categorical"]}
        return Pipeline([("pre", make_preprocessor(no_key, scale_numeric=False)),
                         ("model", HistGradientBoostingRegressor(learning_rate=0.05, max_iter=100, max_leaf_nodes=8,
                                                                 min_samples_leaf=50, random_state=42))])

    methods = {
        CURRENT_PART: (lambda: build_model("ridge", spec), current_log),
        "Gradient boosting (current)": (lambda: build_model("tree", spec), current_log),
        "Ridge log-log": (loglog, True),
        "Ridge log-log + residual tree": (lambda: RidgePlusResidualTree(loglog(), residual_tree()), True),
    }
    if part == "gpu":
        methods.update(gpu_feature_methods(spec, current_log))
    return methods


# GPU chip vendor + generation variants (see gpu_features.py), same Ridge / log-price setup as the
# current GPU model, just with extra columns. Generation as a category can't help a held-out model
# whose whole generation lands in one fold (one-hot ignores unseen categories); release year as a
# number still can, so both are tried.
GPU_FEATURE_SETS = {
    "Ridge + vendor/generation": (["gpu_vendor", "gpu_generation"], []),
    "Ridge + vendor/release year/VRAM": (["gpu_vendor"], ["gpu_release_year", "gpu_vram_gb"]),
    "Ridge + vendor/generation/release year/VRAM": (["gpu_vendor", "gpu_generation"],
                                                     ["gpu_release_year", "gpu_vram_gb"]),
}


def gpu_feature_methods(spec, log_target) -> dict:
    out = {}
    for name, (cats, nums) in GPU_FEATURE_SETS.items():
        extended = {**spec, "numeric": spec["numeric"] + nums, "categorical": spec["categorical"] + cats}
        out[name] = ((lambda e=extended: Pipeline([("pre", make_preprocessor(e, scale_numeric=True)),
                                                   ("model", Ridge(alpha=1.0))])), log_target)
    return out


def load_all_rows(part):
    train, val, spec = load_part(part)
    full = pd.concat([train, val], ignore_index=True)
    if part == "gpu":
        full = pd.concat([full, gpu_features(full["model_query"])], axis=1)
    return full, spec


def out_of_fold(make, log_target, X, y, splitter, groups):
    y_fit = np.log(y) if log_target else y
    pred = np.empty(len(y))
    for tr, te in splitter.split(X, y, groups):
        pred[te] = make().fit(X.iloc[tr], y_fit[tr]).predict(X.iloc[te])
    return np.exp(pred) if log_target else pred


def evaluate_parts():
    rows, best = [], {}
    for part in KEY_FEATURE:
        full, spec = load_all_rows(part)
        X = full
        y = full["price"].to_numpy()
        groups = full["model_query"].to_numpy()
        n_models = len(np.unique(groups))
        # Too few RAM/SSD models for 5 folds, so each model is held out on its own
        grouped = GroupKFold(n_splits=5) if n_models >= 10 else LeaveOneGroupOut()
        methods = part_methods(part, spec)
        print(f"=== {part.upper()}: {n_models} models, {len(full)} rows")
        for split, splitter in [("grouped by model", grouped), ("random rows", RANDOM_KFOLD)]:
            preds = {name: out_of_fold(make, log, X, y, splitter, groups) for name, (make, log) in methods.items()}
            for name, pred in preds.items():
                errors = ape(y, pred)
                per_model = pd.Series(errors).groupby(groups).mean()
                row = {"part": part, "split": split, "method": name, "n_rows": len(y), "n_models": n_models,
                       "pooled_mape_pct": errors.mean(), "per_model_mape_mean": per_model.mean(),
                       "per_model_mape_std": per_model.std(), "worst_model": per_model.idxmax(),
                       "worst_model_mape": per_model.max()}
                if name != CURRENT_PART:
                    t = paired_tests(y, preds[CURRENT_PART], pred, groups=groups)
                    row.update(models_better_than_current=t["b_better_groups"], wilcoxon_p_vs_current=t["wilcoxon_p"])
                rows.append(row)
                print(f"  [{split:16s}] {name:30s} per-model MAPE {per_model.mean():6.2f}% ±{per_model.std():5.2f}"
                      f"   pooled {errors.mean():6.2f}%")
        grouped_rows = [r for r in rows if r["part"] == part and r["split"] == "grouped by model"]
        best[part] = min(grouped_rows, key=lambda r: r["per_model_mape_mean"])["method"]
        print(f"  -> best on grouped CV: {best[part]}\n")
    return pd.DataFrame(rows), best


def train_best_part_models(best) -> dict:
    """{part: (model, spec, use_log_target, ref_date)}, the format predict_parts expects"""
    models = {}
    for part, name in best.items():
        full, spec = load_all_rows(part)
        make, log_target = part_methods(part, spec)[name]
        y = full["price"].to_numpy()
        # Whole frame: models pick their own columns by name (the GPU feature variants need extra ones)
        model = make().fit(full, np.log(y) if log_target else y)
        models[part] = (model, spec, log_target, pd.to_datetime(full["sold_date"], errors="coerce").max())
    return models


def evaluate_whole_pc(current_models, best_models) -> pd.DataFrame:
    pcs = pd.concat(load_jawa_sold(), ignore_index=True)
    actual = pcs["Price_USD"].to_numpy()
    gpu_groups = pcs["GPU"].astype(str).to_numpy()
    print(f"=== WHOLE PC (Jawa sold): {len(pcs)} PCs, {len(np.unique(gpu_groups))} GPU models")

    rows = []
    for split, splitter in [("grouped by GPU model", GroupKFold(n_splits=5)), ("random PCs", RANDOM_KFOLD)]:
        # Hyperparameter search inside each fold uses the same kind of split as the outer loop
        inner = GroupKFold(n_splits=5) if isinstance(splitter, GroupKFold) else RANDOM_KFOLD
        preds = {}
        for tr, te in splitter.split(pcs, actual, gpu_groups):
            train, test = pcs.iloc[tr], pcs.iloc[te]
            fitted, _, consts = fit_direct_models(current_models, train, verbose=False, cv=inner, groups=gpu_groups[tr])
            ref = predict_whole_pc(test, current_models, consts)
            best_consts = fit_secondary_constants(train, predict_parts(train, best_models)["parts_sum"],
                                                  per_condition=True)
            fold = {CURRENT_WHOLE: ref["predicted_price"].to_numpy(),
                    "Parts sum, CV-best part models": predict_whole_pc(test, best_models, best_consts)[
                        "predicted_price"].to_numpy(),
                    **predict_direct(fitted, test, ref["parts_sum"])}
            for name, p in fold.items():
                preds.setdefault(name, np.empty(len(pcs)))[te] = p

        for name, pred in preds.items():
            row = {"split": split, "method": name, "n": len(actual), **metrics(actual, pred)}
            if name != CURRENT_WHOLE:
                t = paired_tests(actual, preds[CURRENT_WHOLE], pred)
                row.update(ape_diff_vs_current_pts=t["mean_ape_diff_pct"], wilcoxon_p_vs_current=t["wilcoxon_p"],
                           wilcoxon_p_current_better=paired_tests(actual, pred, preds[CURRENT_WHOLE])["wilcoxon_p"])
            rows.append(row)
            print(f"  [{split:20s}] {name:38s} MAPE {row['mape_pct']:6.2f}%   RMSE ${row['rmse']:7.2f}")
    return pd.DataFrame(rows)


def main():
    part_df, best = evaluate_parts()
    part_df.to_csv(RESULTS / "cv_part_models.csv", index=False)
    whole_df = evaluate_whole_pc(train_final_part_models(verbose=False), train_best_part_models(best))
    whole_df.to_csv(RESULTS / "cv_whole_pc.csv", index=False)
    print("\nSaved results/cv_part_models.csv and results/cv_whole_pc.csv")


if __name__ == "__main__":
    main()
