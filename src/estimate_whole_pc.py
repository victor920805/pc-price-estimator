"""
Sum the four per-part price models into a whole-PC price estimate, learn a
constant for the "everything else" (motherboard/case/cooling/PSU), and
evaluate against real whole-PC prices from the Jawa dataset.

Steps:
  1. Train the best model per part (picked from the earlier eval: results/part_model_eval.csv)
     on ALL available eBay part data for that part (train+val combined), since we're not
     testing per-part generalization anymore -- we're testing the whole-PC pipeline.
  2. Map Jawa's whole-PC columns (CPU/GPU PassMark score, RAM_GB/RAM_Type, Storage_GB/Storage_Type)
     onto each part model's expected features, and predict a price for each of the 4 parts.
  3. Secondary-parts constant, learned on Jawa TRAIN (status == 'sold' only -- 'available'
     rows are asking prices, not real transactions). Two versions are compared:
       a. global:        one median(actual - parts_sum) for every PC (original method)
       b. per-condition: one median per Jawa `Condition` bucket (bnib / bnob / used /
                         used-good / ...), falling back to the global median for buckets
                         with fewer than MIN_BUCKET_ROWS training rows. Fixes README
                         known-issue #1 (new-in-box PCs sell ~$80 above used-good ones).
  4. whole_pc_estimate = sum(4 part predictions) + secondary_constant
  5. Evaluate MAPE/RMSE of both versions vs actual Price_USD on Jawa VAL (sold only), plus a
     paired significance test of per-condition vs global.

NOTE: this is an out-of-domain application -- the per-part models were trained on eBay
single-part listings, now applied to specs read off whole-PC listings. Several eBay-only
features (sticks, speed_mhz, cas_latency, health_pct, pcie_gen, form_factor) aren't available
from whole-PC listings and are left for the trained imputer to fill with the training
median/mode. The eBay part `condition` feature is always "Pre-Owned" (zero variance in
training); PC-level condition is handled by the per-condition secondary constant instead.

`days_before_ref`: Jawa has no sale date, so it's 0 ("as recent as our newest eBay data").
If the input has a `Sold_Date` column (the December eBay test set should), it's converted to
days before each part's newest eBay sale date, clipped at 0 for sales newer than our data.

The functions here (train_final_part_models / fit_secondary_constants / predict_whole_pc)
are reused by direct_whole_pc.py and predict_new_pcs.py.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from gpu_features import gpu_features
from stats_utils import paired_tests
from train_models import load_part, make_preprocessor

ROOT = Path(__file__).resolve().parent.parent
DATA_V2 = ROOT / "data_v2"
RESULTS = ROOT / "results"

# Best model per part, picked from results/part_model_eval.csv (lowest MAPE on held-out models)
BEST_MODEL = {"cpu": "ridge", "gpu": "ridge", "ram": "ridge", "ssd": "ridge"}

# Condition buckets with fewer training rows than this use the global constant instead
# (e.g. manufacturer_refurbished has only 6 sold rows in Jawa train).
MIN_BUCKET_ROWS = 30
GLOBAL_KEY = "_global"


def build_model(kind: str, spec):
    if kind == "ridge":
        return Pipeline([("pre", make_preprocessor(spec, scale_numeric=True)), ("model", Ridge(alpha=1.0))])
    tree_kwargs = dict(random_state=42)
    if spec.get("use_log_target"):
        # currently only GPU uses log target, and GPU's tree hyperparams were CV-tuned in train_models.py
        tree_kwargs.update(learning_rate=0.02, max_iter=150, max_leaf_nodes=10, l2_regularization=1.0)
    return Pipeline([("pre", make_preprocessor(spec, scale_numeric=False)), ("model", HistGradientBoostingRegressor(**tree_kwargs))])


def train_final_part_models(verbose: bool = True):
    """Returns {part: (model, spec, use_log_target, ref_date)}."""
    models = {}
    for part, kind in BEST_MODEL.items():
        train, val, spec = load_part(part)
        full = pd.concat([train, val], ignore_index=True).dropna(subset=["price"])
        X = full[spec["numeric"] + spec["categorical"]]
        use_log = spec.get("use_log_target", False)
        y = np.log(full["price"]) if use_log else full["price"]
        model = build_model(kind, spec)
        model.fit(X, y)
        # same reference date build_train_val_v2.py used for days_before_ref (newest sale for this part)
        ref_date = pd.to_datetime(full["sold_date"], errors="coerce").max()
        models[part] = (model, spec, use_log, ref_date)
        if verbose:
            print(f"  trained final {kind} model for {part} on {len(full)} rows" + (" (log target)" if use_log else ""))
    return models


def parse_storage_interface(storage_type) -> str:
    if not isinstance(storage_type, str):
        return np.nan
    s = storage_type.lower()
    if "nvme" in s or "pcie" in s:
        return "nvme"
    if "sata" in s:
        return "sata"
    return np.nan


def days_before_ref(pcs: pd.DataFrame, ref_date) -> pd.Series:
    """0 when there's no sale date (Jawa); otherwise days before the part's newest eBay sale, clipped at 0."""
    if "Sold_Date" not in pcs.columns:
        return pd.Series(0, index=pcs.index)
    sold = pd.to_datetime(pcs["Sold_Date"], errors="coerce")
    days = (ref_date - sold).dt.days.clip(lower=0)
    return days.fillna(0)


def build_part_input(pcs: pd.DataFrame, part: str, spec, ref_date) -> pd.DataFrame:
    cols = {"days_before_ref": days_before_ref(pcs, ref_date), "condition": "Pre-Owned"}
    if part == "cpu":
        cols["score"] = pcs["PassMark_CPU_Score"]
    elif part == "gpu":
        cols["score"] = pcs["PassMark_GPU_Score"]
        # Whole-PC listings have no eBay part-listing format; leave NaN so the
        # trained imputer fills it with the most-frequent training category.
        cols["format"] = np.nan
        # Vendor / generation / release year / VRAM parsed from the GPU name (gpu_features.py). Only
        # models that list these columns use them; others pick their own columns by name and ignore them.
        for col, values in gpu_features(pcs["GPU"]).items():
            cols[col] = values
    elif part == "ram":
        cols["total_gb"] = pcs["RAM_GB"]
        cols["sticks"] = np.nan  # unknown from whole-PC listing; imputer fills with training median
        cols["speed_mhz"] = np.nan
        cols["cas_latency"] = np.nan
        cols["ddr"] = pcs["RAM_Type"].astype(str).str.extract(r"(\d)").astype(float).iloc[:, 0]
    elif part == "ssd":
        cols["capacity_gb"] = pcs["Storage_GB"]
        cols["health_pct"] = np.nan
        cols["interface"] = pcs["Storage_Type"].apply(parse_storage_interface)
        cols["pcie_gen"] = np.nan
        cols["form_factor"] = np.nan
    df = pd.DataFrame(cols, index=pcs.index)
    extra = [c for c in df.columns if c.startswith("gpu_")]
    return df[spec["numeric"] + spec["categorical"] + extra]


def predict_parts(pcs: pd.DataFrame, models) -> pd.DataFrame:
    preds = pd.DataFrame(index=pcs.index)
    for part, (model, spec, use_log, ref_date) in models.items():
        X = build_part_input(pcs, part, spec, ref_date)
        pred = model.predict(X)
        preds[part] = np.exp(pred) if use_log else pred
    # Prices hard drives at zero: the storage model only knows SSDs and overprices HDDs several times
    # over, while a used HDD adds little to a PC's price
    preds.loc[is_hdd(pcs), "ssd"] = 0.0
    preds["parts_sum"] = preds[["cpu", "gpu", "ram", "ssd"]].sum(axis=1)
    return preds


def is_hdd(pcs: pd.DataFrame) -> pd.Series:
    return pcs["Storage_Type"].astype(str).str.contains("hdd", case=False)


def normalize_condition(cond: pd.Series) -> pd.Series:
    return cond.astype(str).str.strip().str.lower()


def fit_secondary_constants(pcs: pd.DataFrame, parts_sum: pd.Series, per_condition: bool) -> dict:
    """{GLOBAL_KEY: global median residual, <condition>: bucket median residual, ...}"""
    residual = pcs["Price_USD"] - parts_sum
    consts = {GLOBAL_KEY: float(residual.median())}
    if per_condition:
        cond = normalize_condition(pcs["Condition"])
        for c, r in residual.groupby(cond):
            if len(r) >= MIN_BUCKET_ROWS:
                consts[c] = float(r.median())
    return consts


def secondary_for(pcs: pd.DataFrame, consts: dict) -> pd.Series:
    if "Condition" not in pcs.columns or len(consts) == 1:
        return pd.Series(consts[GLOBAL_KEY], index=pcs.index)
    cond = normalize_condition(pcs["Condition"])
    return cond.map(consts).fillna(consts[GLOBAL_KEY]).astype(float)


def predict_whole_pc(pcs: pd.DataFrame, models, consts: dict) -> pd.DataFrame:
    preds = predict_parts(pcs, models)
    preds["secondary"] = secondary_for(pcs, consts)
    preds["predicted_price"] = preds["parts_sum"] + preds["secondary"]
    return preds


def load_jawa_sold():
    jawa_train = pd.read_csv(DATA_V2 / "jawa_train_passmark.csv")
    jawa_val = pd.read_csv(DATA_V2 / "jawa_val_passmark.csv")
    # Only real transactions (sold), not seller asking prices.
    return (jawa_train[jawa_train["Status"] == "sold"].copy(),
            jawa_val[jawa_val["Status"] == "sold"].copy())


def metrics(actual, pred) -> dict:
    actual, pred = np.asarray(actual, float), np.asarray(pred, float)
    return {"mape_pct": float(np.mean(np.abs(actual - pred) / actual) * 100),
            "rmse": float(np.sqrt(np.mean((actual - pred) ** 2)))}


def main():
    print("Training final per-part models (best model type per part)...")
    models = train_final_part_models()
    print()

    jawa_train_sold, jawa_val_sold = load_jawa_sold()
    print(f"Jawa sold-only rows: train={len(jawa_train_sold)}, val={len(jawa_val_sold)}")

    # --- Learn the secondary-parts constants on Jawa TRAIN ---
    train_parts = predict_parts(jawa_train_sold, models)
    consts_global = fit_secondary_constants(jawa_train_sold, train_parts["parts_sum"], per_condition=False)
    consts_cond = fit_secondary_constants(jawa_train_sold, train_parts["parts_sum"], per_condition=True)
    print(f"Global secondary-parts constant (median residual on train): ${consts_global[GLOBAL_KEY]:.2f}")
    print("Per-condition constants (buckets with <%d train rows fall back to global):" % MIN_BUCKET_ROWS)
    for k, v in consts_cond.items():
        print(f"  {k:26s} ${v:.2f}")
    print()

    # --- Evaluate both versions on Jawa VAL ---
    actual = jawa_val_sold["Price_USD"].to_numpy()
    pred_global = predict_whole_pc(jawa_val_sold, models, consts_global)
    pred_cond = predict_whole_pc(jawa_val_sold, models, consts_cond)

    rows = []
    for name, p in [("Parts sum + global constant", pred_global), ("Parts sum + per-condition constant", pred_cond)]:
        m = metrics(actual, p["predicted_price"])
        rows.append({"method": name, "n": len(actual), **m})
        print(f"{name:38s} MAPE = {m['mape_pct']:.2f}%   RMSE = ${m['rmse']:.2f}")
    test = paired_tests(actual, pred_global["predicted_price"], pred_cond["predicted_price"])
    print(f"Per-condition vs global: APE diff={test['mean_ape_diff_pct']:+.2f} pts, "
          f"Wilcoxon p={test['wilcoxon_p']:.3g}, paired t p={test['ttest_p']:.3g}")

    # Per-condition breakdown on val, so the effect is visible bucket by bucket
    cond = normalize_condition(jawa_val_sold["Condition"]).to_numpy()
    print("\nVal MAPE by condition (global -> per-condition):")
    for c in sorted(set(cond)):
        mask = cond == c
        g = metrics(actual[mask], pred_global["predicted_price"].to_numpy()[mask])["mape_pct"]
        k = metrics(actual[mask], pred_cond["predicted_price"].to_numpy()[mask])["mape_pct"]
        print(f"  {c:26s} n={mask.sum():3d}   {g:6.2f}% -> {k:6.2f}%")

    pd.DataFrame(rows).to_csv(RESULTS / "whole_pc_summary.csv", index=False)
    pd.DataFrame([{"key": k, "constant_usd": v} for k, v in consts_cond.items()]).to_csv(
        RESULTS / "secondary_constants.csv", index=False)

    out = jawa_val_sold[["PC_ID", "Title", "Condition", "Price_USD"]].copy()
    out["predicted_price"] = pred_cond["predicted_price"].values
    out["abs_pct_error"] = (np.abs(actual - out["predicted_price"]) / actual * 100).values
    out["predicted_price_global_const"] = pred_global["predicted_price"].values
    for c in ["cpu", "gpu", "ram", "ssd", "parts_sum", "secondary"]:
        out[c] = pred_cond[c].values
    out.to_csv(RESULTS / "whole_pc_eval.csv", index=False)
    print("\nSaved per-PC predictions to results/whole_pc_eval.csv "
          "(predicted_price = per-condition version), summary to results/whole_pc_summary.csv")


if __name__ == "__main__":
    main()
