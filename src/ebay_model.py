"""
eBay-calibrated whole-PC model: Ridge on log(price) over the four log part estimates plus prebuilt,
HDD and market flags, trained on Jawa sold PCs and eBay dev PCs together. Jawa (1.5k PCs) supplies how
part prices combine into a PC price; the market flag (and its interaction with the parts sum) moves the
level and slope to eBay's, since a Jawa-only calibration overprices eBay PCs by ~30%.

Part estimates come from the part models that won grouped CV (results/cv_part_models.csv).

Run from src/ to cross-validate on the eBay dev set (folds grouped by GPU model):
    ../.venv/bin/python -W ignore ebay_model.py      # -> results/ebay_dev_eval.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cv_eval import train_best_part_models
from estimate_whole_pc import (fit_secondary_constants, is_hdd, load_jawa_sold, predict_parts, predict_whole_pc,
                               train_final_part_models)
from stats_utils import ape, paired_tests

ROOT = Path(__file__).resolve().parent.parent
DEV = ROOT / "data" / "dev_ebay" / "ebay_dev_pcs.csv"
RESULTS = ROOT / "results"

# Grouped-CV winners per part, from results/cv_part_models.csv
# GPU stays on "Ridge (current)": the vendor/generation/VRAM variant wins grouped CV on GPU parts (14.8% vs
# 29.4% pooled MAPE) but makes this whole-PC model worse on the eBay dev set (22.9% vs 19.5%), mainly because
# whole-PC listings rarely state VRAM -- see results/gpu_feature_eval.csv
BEST_PARTS = {"cpu": "Ridge log-log", "gpu": "Ridge (current)", "ram": "Ridge log-log + residual tree",
              "ssd": "Ridge log-log"}
PREBUILT = (r"\b(?:dell|alienware|hp|omen|lenovo|legion|cyberpower|cyberpowerpc|ibuypower|skytech|nzxt|acer"
            r"|predator|xps|optiplex|prodesk|thinkcentre|asus rog)\b")
FEATURES = ["log_cpu", "log_gpu", "log_ram", "log_ssd", "prebuilt", "hdd", "ebay", "ebay_x_log_parts_sum"]


def load_dev() -> pd.DataFrame:
    from predict_new_pcs import prepare  # deferred: predict_new_pcs imports this module
    return prepare(pd.read_csv(DEV, dtype={"PC_ID": str}))


def features(pcs: pd.DataFrame, part_models, ebay: bool) -> pd.DataFrame:
    parts = predict_parts(pcs, part_models)
    # Floors part estimates so a zero-priced HDD (or a tiny extrapolated price) doesn't blow up the log
    X = pd.DataFrame({f"log_{p}": np.log(parts[p].clip(lower=5)) for p in ["cpu", "gpu", "ram", "ssd"]})
    X["prebuilt"] = pcs["Title"].astype(str).str.lower().str.contains(PREBUILT).astype(int)
    X["hdd"] = is_hdd(pcs).astype(int)
    X["ebay"] = int(ebay)
    # Gives eBay its own price slope: cheap eBay PCs sell relatively lower and high-end ones higher than on
    # Jawa, which a level shift alone over- and underprices by ~5%
    X["ebay_x_log_parts_sum"] = int(ebay) * np.log(parts["parts_sum"].clip(lower=50))
    return X[FEATURES]


def fit(part_models, jawa: pd.DataFrame, ebay: pd.DataFrame):
    X = pd.concat([features(jawa, part_models, ebay=False), features(ebay, part_models, ebay=True)])
    y = np.log(np.r_[jawa["Price_USD"].to_numpy(), ebay["Price_USD"].to_numpy()])
    return Pipeline([("scale", StandardScaler()), ("model", Ridge(alpha=3.0))]).fit(X, y)


def predict(model, part_models, pcs: pd.DataFrame) -> np.ndarray:
    return np.exp(model.predict(features(pcs, part_models, ebay=True)))


def summarize(name, actual, pred, generic, ref=None) -> dict:
    errors = ape(actual, pred)
    row = {"method": name, "n": len(actual), "mape_pct": errors.mean(), "median_ape_pct": np.median(errors),
           "within_20pct_share": np.mean(errors <= 20), "signed_median_pct": np.median((pred - actual) / actual * 100),
           "generic_n": int(generic.sum()), "generic_mape_pct": errors[generic].mean(),
           "generic_within_20pct_share": np.mean(errors[generic] <= 20)}
    if ref is not None:
        t = paired_tests(actual, ref, pred)
        row.update(ape_diff_vs_current_pts=t["mean_ape_diff_pct"], wilcoxon_p_vs_current=t["wilcoxon_p"])
    print(f"  {name:42s} MAPE {row['mape_pct']:5.1f}%  median APE {row['median_ape_pct']:5.1f}%  "
          f"within 20% {row['within_20pct_share']:4.0%}  | generic-search PCs: MAPE {row['generic_mape_pct']:5.1f}%")
    return row


def main():
    dev = load_dev().reset_index(drop=True)
    jawa = pd.concat(load_jawa_sold(), ignore_index=True)
    actual = dev["Price_USD"].to_numpy()
    generic = dev["Source_Search"].str.contains("Gaming PC").to_numpy()
    current_parts = train_final_part_models(verbose=False)
    best_parts = train_best_part_models(BEST_PARTS)

    consts = fit_secondary_constants(jawa, predict_parts(jawa, current_parts)["parts_sum"], per_condition=True)
    current = predict_whole_pc(dev, current_parts, consts)["predicted_price"].to_numpy()
    pooled = np.empty(len(dev))
    for tr, te in GroupKFold(n_splits=5).split(dev, actual, dev["GPU"].astype(str)):
        model = fit(best_parts, jawa, dev.iloc[tr])
        pooled[te] = predict(model, best_parts, dev.iloc[te])

    print(f"eBay dev set: {len(dev)} PCs ({generic.sum()} from generic gaming-PC searches), 5-fold CV grouped by GPU")
    rows = [summarize("Parts sum + Jawa constant (current)", actual, current, generic),
            summarize("eBay-calibrated pooled Ridge", actual, pooled, generic, ref=current)]
    pd.DataFrame(rows).to_csv(RESULTS / "ebay_dev_eval.csv", index=False)
    print("Saved results/ebay_dev_eval.csv")


if __name__ == "__main__":
    main()
