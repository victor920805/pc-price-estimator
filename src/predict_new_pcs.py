"""
Price new whole-PC listings with the finished pipeline -- the entry point for the official
eBay test set (~100 used US whole PCs sold 2026-11-25 or later, after all training data).

Usage:
    cd src
    python3 predict_new_pcs.py ../data/test_ebay/ebay_test_pcs.csv            # writes results/test_predictions.csv
    python3 predict_new_pcs.py my.csv --out ../results/my_predictions.csv

Input: a CSV in the format of data/test_ebay/ebay_test_pcs_TEMPLATE.csv (same columns as the
Jawa files, plus Sold_Date). Notes on the columns:
  - Sold_Date (YYYY-MM-DD): REQUIRED for a fair test -- it's turned into days_before_ref,
    which matters for fast-moving GPU/RAM prices. Sales newer than our newest eBay part data
    are clipped to 0 (treated as "as recent as our data"); missing dates are also 0.
  - Condition: eBay wording (New / Open box / Used / Seller refurbished / ...) or Jawa buckets
    (bnib / bnob / used / used-good / ...); eBay wording is mapped to Jawa buckets below.
  - PassMark_CPU_Score / PassMark_GPU_Score: fill them in if you can. Blank ones are looked up
    from data/processed_v2/score_lookup.csv by CPU / GPU name; any still missing are reported
    and left for the model's imputer (training median), which will hurt accuracy.
  - Price_USD: optional. If present (the real sold price), MAPE/RMSE and paired significance
    tests are printed for every method.

Methods output (one column each):
  pred_parts_sum      -- MAIN method from the proposal: eBay per-part models + per-condition constant
  pred_direct_hgb     -- direct whole-PC gradient boosting trained on Jawa (bonus comparison)
  pred_direct_ridge   -- direct whole-PC Ridge trained on Jawa
  pred_hybrid         -- Ridge on log(parts sum) + specs, trained on Jawa
  pred_ebay_pooled    -- RECOMMENDED: Ridge on log part estimates + prebuilt/HDD/market flags, trained on
                         Jawa + the eBay dev set (ebay_model.py); dev rows that are also in the input are
                         left out of its training data, so scoring the dev set itself stays out-of-sample
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from build_train_val_v2 import norm_cpu, norm_gpu, norm_gpu_base
import ebay_model
from cv_eval import train_best_part_models
from direct_whole_pc import fit_direct_models, predict_direct
from estimate_whole_pc import load_jawa_sold, metrics, predict_whole_pc, train_final_part_models
from stats_utils import paired_tests

ROOT = Path(__file__).resolve().parent.parent
LOOKUP = ROOT / "data" / "processed_v2" / "score_lookup.csv"

REQUIRED = ["CPU", "GPU", "RAM_GB", "RAM_Type", "Storage_GB", "Storage_Type", "Condition", "Sold_Date"]

# eBay item-condition wording -> Jawa condition buckets used by the secondary-parts constant.
# Unmapped / unknown values fall back to the global constant.
EBAY_CONDITION_MAP = {
    "new": "bnib",
    "brand new": "bnib",
    "new other (see details)": "bnob",
    "open box": "bnob",
    "used": "used",
    "pre-owned": "used",
    "certified - refurbished": "manufacturer_refurbished",
    "seller refurbished": "manufacturer_refurbished",
    "refurbished": "manufacturer_refurbished",
    "for parts or not working": "used",
}

METHOD_COLS = {
    "Parts sum + per-condition constant": "pred_parts_sum",
    "Direct gradient boosting": "pred_direct_hgb",
    "Direct Ridge": "pred_direct_ridge",
    "Hybrid (Ridge on parts sum + specs)": "pred_hybrid",
    "eBay-calibrated pooled Ridge": "pred_ebay_pooled",
}


def fill_scores(pcs: pd.DataFrame) -> pd.DataFrame:
    lookup = pd.read_csv(LOOKUP)
    cpu = lookup[lookup.part == "cpu"]
    gpu = lookup[lookup.part == "gpu"]
    cpu_map = dict(zip(cpu.norm_key, cpu.score))
    gpu_map = dict(zip(gpu.norm_key, gpu.score))
    gpu_base = gpu.groupby("base_key").score.median().to_dict()

    for col in ["PassMark_CPU_Score", "PassMark_GPU_Score"]:
        if col not in pcs.columns:
            pcs[col] = np.nan
        pcs[col] = pd.to_numeric(pcs[col], errors="coerce")

    cpu_fill = pcs["CPU"].astype(str).map(lambda n: cpu_map.get(norm_cpu(n)))
    gpu_fill = pcs["GPU"].astype(str).map(lambda n: gpu_map.get(norm_gpu(n), gpu_base.get(norm_gpu_base(n))))
    pcs["PassMark_CPU_Score"] = pcs["PassMark_CPU_Score"].fillna(cpu_fill.astype(float))
    pcs["PassMark_GPU_Score"] = pcs["PassMark_GPU_Score"].fillna(gpu_fill.astype(float))

    for col, name_col in [("PassMark_CPU_Score", "CPU"), ("PassMark_GPU_Score", "GPU")]:
        missing = pcs.loc[pcs[col].isna(), name_col].unique()
        if len(missing):
            print(f"WARNING: no PassMark score for {len(missing)} {name_col} model(s), "
                  f"fill {col} by hand for best results: {list(missing)}")
    return pcs


def prepare(pcs: pd.DataFrame) -> pd.DataFrame:
    missing_cols = [c for c in REQUIRED if c not in pcs.columns]
    if missing_cols:
        raise SystemExit(f"Input is missing required columns: {missing_cols}")
    pcs = pcs.copy()
    cond = pcs["Condition"].astype(str).str.strip().str.lower()
    pcs["Condition"] = cond.map(EBAY_CONDITION_MAP).fillna(cond)
    for b in ["CPU_Brand", "GPU_Brand"]:
        if b not in pcs.columns:
            pcs[b] = np.nan
    pcs["CPU_Brand"] = pcs["CPU_Brand"].fillna(
        pcs["CPU"].astype(str).str.contains("ryzen|threadripper|athlon", case=False).map({True: "AMD", False: "Intel"}))
    pcs["GPU_Brand"] = pcs["GPU_Brand"].fillna(
        pcs["GPU"].astype(str).str.contains("rx |radeon", case=False).map({True: "AMD", False: "NVIDIA"}))
    n_no_date = pd.to_datetime(pcs["Sold_Date"], errors="coerce").isna().sum()
    if n_no_date:
        print(f"WARNING: {n_no_date} row(s) have no valid Sold_Date -- days_before_ref set to 0 for them")
    return fill_scores(pcs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input_csv")
    ap.add_argument("--out", default=str(ROOT / "results" / "test_predictions.csv"))
    args = ap.parse_args()

    pcs = prepare(pd.read_csv(args.input_csv))
    print(f"Pricing {len(pcs)} PCs...")

    models = train_final_part_models(verbose=False)
    jawa_train, _ = load_jawa_sold()
    fitted, _, consts = fit_direct_models(models, jawa_train, verbose=False)

    ref = predict_whole_pc(pcs, models, consts)
    preds = {"Parts sum + per-condition constant": ref["predicted_price"].to_numpy(),
             **predict_direct(fitted, pcs, ref["parts_sum"])}

    best_parts = train_best_part_models(ebay_model.BEST_PARTS)
    dev = ebay_model.load_dev()
    if "PC_ID" in pcs.columns:
        dev = dev[~dev["PC_ID"].isin(pcs["PC_ID"].astype(str))]
    if len(dev):
        pooled = ebay_model.fit(best_parts, pd.concat(load_jawa_sold(), ignore_index=True), dev)
        preds["eBay-calibrated pooled Ridge"] = ebay_model.predict(pooled, best_parts, pcs)
    else:
        print("NOTE: every eBay dev PC is in the input, so the eBay-calibrated model is skipped "
              "(run ebay_model.py for its cross-validated dev score)")

    out = pcs.copy()
    for part in ["cpu", "gpu", "ram", "ssd", "parts_sum", "secondary"]:
        out[f"est_{part}"] = ref[part].values
    for name, pred in preds.items():
        out[METHOD_COLS[name]] = pred
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"Saved predictions to {args.out}")

    if "Price_USD" in pcs.columns and pcs["Price_USD"].notna().all():
        actual = pcs["Price_USD"].to_numpy(float)
        main_pred = preds["Parts sum + per-condition constant"]
        rows = []
        for name, pred in preds.items():
            row = {"method": name, "n": len(actual), **metrics(actual, pred)}
            if name != "Parts sum + per-condition constant":
                t = paired_tests(actual, main_pred, pred)
                row.update(ape_diff_vs_parts_sum_pts=t["mean_ape_diff_pct"], wilcoxon_p=t["wilcoxon_p"])
            rows.append(row)
        summary = pd.DataFrame(rows)
        print(summary.round(4).to_string(index=False))
        summary_path = Path(args.out).with_name(Path(args.out).stem + "_summary.csv")
        summary.to_csv(summary_path, index=False)
        print(f"Saved evaluation summary to {summary_path}")


if __name__ == "__main__":
    main()
