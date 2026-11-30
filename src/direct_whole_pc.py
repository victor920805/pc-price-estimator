"""
Bonus (reviewer suggestion, PLAN.md item 6): predict the whole-PC price DIRECTLY from
whole-PC specs, and compare against the parts-sum method (estimate_whole_pc.py).

Models (all trained on Jawa TRAIN, sold only; evaluated on Jawa VAL, sold only -- the
same rows the parts-sum method is evaluated on, so the comparison is paired):
  1. Direct Ridge:   log(price) ~ log(CPU/GPU PassMark), log(RAM/Storage GB), DDR gen,
                     storage interface, condition, CPU/GPU brand
  2. Direct HGB:     HistGradientBoostingRegressor on the same features, log(price) target
  3. Hybrid (stack): Ridge on log(price) with log(parts_sum) from the eBay part models as an
                     extra feature -- lets the Jawa data correct the parts-sum estimate
                     (e.g. scale it non-additively) instead of just adding a constant.

Hyperparameters (Ridge alpha, HGB depth/learning rate) are picked by 5-fold CV on Jawa
train only; Jawa val is touched once, for the final numbers.

Caveat: the direct models only ever see Jawa.gg prices, so they learn Jawa's market. The
parts-sum method learns part prices from eBay and only a single constant from Jawa, which
is the closer match to the official December eBay test set. A lower Jawa-val error for a
direct model therefore doesn't automatically mean it'll win on the eBay test set.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from estimate_whole_pc import (fit_secondary_constants, load_jawa_sold, metrics, normalize_condition,
                               parse_storage_interface, predict_parts, predict_whole_pc,
                               train_final_part_models)
from stats_utils import paired_tests

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

NUMERIC = ["log_cpu_score", "log_gpu_score", "log_ram_gb", "log_storage_gb", "ddr"]
CATEGORICAL = ["storage_interface", "condition", "cpu_brand", "gpu_brand"]


def make_features(pcs: pd.DataFrame, parts_sum=None) -> pd.DataFrame:
    X = pd.DataFrame(index=pcs.index)
    X["log_cpu_score"] = np.log(pcs["PassMark_CPU_Score"].clip(lower=1))
    X["log_gpu_score"] = np.log(pcs["PassMark_GPU_Score"].clip(lower=1))
    X["log_ram_gb"] = np.log(pcs["RAM_GB"].clip(lower=1))
    X["log_storage_gb"] = np.log(pcs["Storage_GB"].clip(lower=1))
    X["ddr"] = pcs["RAM_Type"].astype(str).str.extract(r"(\d)").astype(float).iloc[:, 0]
    X["storage_interface"] = pcs["Storage_Type"].apply(parse_storage_interface)
    X["condition"] = normalize_condition(pcs["Condition"])
    X["cpu_brand"] = pcs["CPU_Brand"].astype(str)
    X["gpu_brand"] = pcs["GPU_Brand"].astype(str)
    if parts_sum is not None:
        X["log_parts_sum"] = np.log(np.asarray(parts_sum, float).clip(min=1))
    return X


def preprocessor(numeric, scale: bool):
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=10))])
    return ColumnTransformer([("num", Pipeline(num_steps), numeric), ("cat", cat, CATEGORICAL)])


def fit_cv(pipe, grid, X, y, cv=None, groups=None):
    if cv is None:
        cv = KFold(n_splits=5, shuffle=True, random_state=42)
    search = GridSearchCV(pipe, grid, cv=cv, scoring="neg_mean_absolute_error", n_jobs=-1)
    search.fit(X, y, groups=groups)
    return search.best_estimator_, search.best_params_


def fit_direct_models(models, jawa_train, verbose: bool = True, cv=None, groups=None):
    """Fit the direct and hybrid models on Jawa train (sold). Returns (fitted, train_parts, consts).

    `cv` / `groups` override the default shuffled 5-fold hyperparameter search (e.g. GroupKFold by GPU).
    """
    y_train = np.log(jawa_train["Price_USD"].to_numpy())
    train_parts = predict_parts(jawa_train, models)
    consts = fit_secondary_constants(jawa_train, train_parts["parts_sum"], per_condition=True)
    X_train = make_features(jawa_train)
    X_train_h = make_features(jawa_train, train_parts["parts_sum"])

    alphas = {"model__alpha": [0.1, 0.3, 1, 3, 10, 30]}
    ridge, ridge_p = fit_cv(Pipeline([("pre", preprocessor(NUMERIC, True)), ("model", Ridge())]),
                            alphas, X_train, y_train, cv, groups)
    hgb, hgb_p = fit_cv(
        Pipeline([("pre", preprocessor(NUMERIC, False)), ("model", HistGradientBoostingRegressor(random_state=42))]),
        {"model__learning_rate": [0.03, 0.1], "model__max_leaf_nodes": [7, 15, 31],
         "model__max_iter": [200, 400], "model__l2_regularization": [0.0, 1.0]},
        X_train, y_train, cv, groups)
    hybrid, hybrid_p = fit_cv(
        Pipeline([("pre", preprocessor(NUMERIC + ["log_parts_sum"], True)), ("model", Ridge())]),
        alphas, X_train_h, y_train, cv, groups)
    if verbose:
        print(f"CV-picked params: ridge={ridge_p}, hgb={hgb_p}, hybrid={hybrid_p}\n")
    return {"ridge": ridge, "hgb": hgb, "hybrid": hybrid}, train_parts, consts


def predict_direct(fitted, pcs: pd.DataFrame, parts_sum) -> dict:
    X = make_features(pcs)
    X_h = make_features(pcs, parts_sum)
    return {
        "Direct Ridge": np.exp(fitted["ridge"].predict(X)),
        "Direct gradient boosting": np.exp(fitted["hgb"].predict(X)),
        "Hybrid (Ridge on parts sum + specs)": np.exp(fitted["hybrid"].predict(X_h)),
    }


def main():
    print("Training eBay per-part models (for parts-sum reference and hybrid feature)...")
    models = train_final_part_models(verbose=False)
    jawa_train, jawa_val = load_jawa_sold()
    actual = jawa_val["Price_USD"].to_numpy()

    fitted, train_parts, consts = fit_direct_models(models, jawa_train)
    # Reference: parts-sum + per-condition constant (current default method)
    ref = predict_whole_pc(jawa_val, models, consts)
    ref_pred = ref["predicted_price"].to_numpy()

    candidates = {"Parts sum + per-condition constant": ref_pred,
                  **predict_direct(fitted, jawa_val, ref["parts_sum"])}

    rows = []
    for name, pred in candidates.items():
        m = metrics(actual, pred)
        row = {"method": name, "n": len(actual), **m}
        if name != "Parts sum + per-condition constant":
            t = paired_tests(actual, ref_pred, pred)
            row.update(ape_diff_vs_parts_sum_pts=t["mean_ape_diff_pct"],
                       wilcoxon_p_vs_parts_sum=t["wilcoxon_p"], ttest_p_vs_parts_sum=t["ttest_p"])
            # two-sided version too: is the direct model significantly WORSE?
            t_rev = paired_tests(actual, pred, ref_pred)
            row.update(wilcoxon_p_parts_sum_better=t_rev["wilcoxon_p"])
        rows.append(row)

    df = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(df.round(4).to_string(index=False))
    print("\n(ape_diff < 0 / small wilcoxon_p_vs_parts_sum => method beats parts sum;"
          " small wilcoxon_p_parts_sum_better => parts sum beats method)")
    df.to_csv(RESULTS / "direct_vs_parts_sum.csv", index=False)
    print("Saved to results/direct_vs_parts_sum.csv")


if __name__ == "__main__":
    main()
