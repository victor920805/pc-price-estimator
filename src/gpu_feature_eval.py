"""
Resolves the GPU open item in the eBay-calibration decision record: does the GPU vendor+generation
feature (gpu_features.py) actually improve GPU pricing when measured the project's way?

Compares the current GPU part model ("Ridge (current)") against "Ridge + vendor/generation/release
year/VRAM" (cv_eval.part_methods) on:
  - GPU parts, grouped 5-fold CV by model        (same as results/cv_part_models.csv)
  - GPU parts, leave-one-model-out
  - GPU parts, leave-one-GENERATION-out          (harder: a whole generation never seen in training)
  - whole PCs, eBay dev set, eBay-calibrated pooled Ridge (ebay_model.py), 5-fold grouped by GPU

Run from src/:  ../.venv/bin/python -W ignore gpu_feature_eval.py   # -> results/gpu_feature_eval.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut

import cv_eval
import ebay_model
from estimate_whole_pc import load_jawa_sold
from stats_utils import ape, paired_tests

RESULTS = Path(__file__).resolve().parent.parent / "results"
CURRENT = "Ridge (current)"
NEW = "Ridge + vendor/generation/release year/VRAM"


def part_level(rows):
    full, spec = cv_eval.load_all_rows("gpu")
    methods = cv_eval.part_methods("gpu", spec)
    y = full["price"].to_numpy()
    for label, splitter, groups in [
        ("GPU parts, grouped 5-fold by model", GroupKFold(n_splits=5), full["model_query"].to_numpy()),
        ("GPU parts, leave-one-model-out", LeaveOneGroupOut(), full["model_query"].to_numpy()),
        ("GPU parts, leave-one-generation-out", LeaveOneGroupOut(), full["gpu_generation"].to_numpy()),
    ]:
        preds = {n: cv_eval.out_of_fold(*methods[n], full, y, splitter, groups) for n in (CURRENT, NEW)}
        t = paired_tests(y, preds[CURRENT], preds[NEW], groups=groups)
        rows.append({"evaluation": label, "n": len(y), "current_mape_pct": ape(y, preds[CURRENT]).mean(),
                     "new_mape_pct": ape(y, preds[NEW]).mean(), "groups_new_better": t["b_better_groups"],
                     "n_groups": t["n_groups"], "wilcoxon_p_new_better": t["wilcoxon_p"]})
        print(f"  {label:40s} current {rows[-1]['current_mape_pct']:5.1f}%   new {rows[-1]['new_mape_pct']:5.1f}%")


def whole_pc_level(rows):
    dev = ebay_model.load_dev().reset_index(drop=True)
    jawa = pd.concat(load_jawa_sold(), ignore_index=True)
    y = dev["Price_USD"].to_numpy()
    preds = {}
    for name in (CURRENT, NEW):
        parts = cv_eval.train_best_part_models({**ebay_model.BEST_PARTS, "gpu": name})
        pred = np.empty(len(dev))
        for tr, te in GroupKFold(n_splits=5).split(dev, y, dev["GPU"].astype(str)):
            pred[te] = ebay_model.predict(ebay_model.fit(parts, jawa, dev.iloc[tr]), parts, dev.iloc[te])
        preds[name] = pred
    t = paired_tests(y, preds[CURRENT], preds[NEW])
    rows.append({"evaluation": "Whole PCs, eBay dev set, eBay-calibrated pooled Ridge", "n": len(y),
                 "current_mape_pct": ape(y, preds[CURRENT]).mean(), "new_mape_pct": ape(y, preds[NEW]).mean(),
                 "wilcoxon_p_new_better": t["wilcoxon_p"]})
    print(f"  {rows[-1]['evaluation']:40s} current {rows[-1]['current_mape_pct']:5.1f}%   "
          f"new {rows[-1]['new_mape_pct']:5.1f}%")


def main():
    rows = []
    part_level(rows)
    whole_pc_level(rows)
    pd.DataFrame(rows).to_csv(RESULTS / "gpu_feature_eval.csv", index=False)
    print("Saved results/gpu_feature_eval.csv")


if __name__ == "__main__":
    main()
