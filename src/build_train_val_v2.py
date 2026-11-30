"""
v2: merge old + new eBay parts data, add REAL PassMark scores (not Jawa's
internal score), and rebuild train/val splits.

Sources:
  data/parts_all.csv                - original eBay data (15 CPU / 15 GPU / 5 RAM / 7 SSD models)
  data_v2/parts_new*.csv             - newer eBay batches parsed by parse_ebay_html.py (parts_new.csv:
                                        9 more CPU / 8 more GPU models, no overlap with parts_all.csv;
                                        adds an extra `offer_accepted` column), all merged
  data_v2/jawa_train_passmark.csv   - Jawa whole-PC listings, now with REAL PassMark_CPU_Score /
  data_v2/jawa_val_passmark.csv       PassMark_GPU_Score columns (used only as a model->score
                                        lookup table, same role the Jawa score played before)

Output:
  data/processed_v2/{part}_train.csv
  data/processed_v2/{part}_val.csv
  data/processed_v2/score_lookup.csv
"""
import re
from pathlib import Path
from collections import defaultdict

import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DATA_V2 = ROOT / "data_v2"
OUT = DATA / "processed_v2"
OUT.mkdir(exist_ok=True)

# Models held out entirely from training, per part, so validation tests
# generalization to models never seen in training. Chosen to span price tiers
# and to include some from the NEW batch (newer-gen parts) as well as the old one.
HOLDOUT_MODELS = {
    "cpu": {"i3-12100F", "Ryzen 5 5600X", "i7-12700", "Ryzen 7 9800X3D", "i7-14700K"},
    "gpu": {"GTX 1660 Super 6GB", "RTX 3070 8GB", "RX 6800 XT 16GB", "RTX 5070 12GB", "RX 9070 XT 16GB"},
    "ram": {"32GB DDR4"},
    "ssd": {"1TB NVMe SSD"},
}

BOOL_COLS = ["is_oem", "has_box", "no_box", "tested", "lhr", "mentions_mining", "title_mismatch", "offer_accepted"]


def norm_cpu(name: str) -> str:
    return name.replace("Core ", "").strip().lower()


def norm_gpu(name: str) -> str:
    """Key WITH memory size kept (size affects performance, e.g. 1060 3GB vs 6GB)."""
    s = name.replace("GeForce ", "").replace("Radeon ", "")
    return re.sub(r"\s+", " ", s).strip().lower()


def norm_gpu_base(name: str) -> str:
    """Fallback key with memory size stripped, used when the exact (with-size) key misses."""
    return re.sub(r"\s*\d+\s*gb\b", "", norm_gpu(name)).strip()


def merge_ebay_data() -> pd.DataFrame:
    old = pd.read_csv(DATA / "parts_all.csv")
    new = pd.concat([pd.read_csv(p) for p in sorted(DATA_V2.glob("parts_new*.csv"))], ignore_index=True)
    old["offer_accepted"] = pd.NA  # column doesn't exist in old data
    merged = pd.concat([old, new], ignore_index=True)
    print(f"Merged eBay data: {len(old)} (old) + {len(new)} (new) = {len(merged)} rows")
    return merged


def build_score_lookup() -> pd.DataFrame:
    """Model -> real PassMark score, sourced from the Jawa whole-PC data's PassMark columns."""
    jawa = pd.concat(
        [pd.read_csv(DATA_V2 / "jawa_train_passmark.csv"), pd.read_csv(DATA_V2 / "jawa_val_passmark.csv")],
        ignore_index=True,
    )
    # scores come in mixed '12345' / '12345.0' string formats across the two files; cast to float first
    jawa["PassMark_CPU_Score"] = pd.to_numeric(jawa["PassMark_CPU_Score"], errors="coerce")
    jawa["PassMark_GPU_Score"] = pd.to_numeric(jawa["PassMark_GPU_Score"], errors="coerce")

    cpu_scores = jawa.dropna(subset=["CPU", "PassMark_CPU_Score"]).groupby("CPU")["PassMark_CPU_Score"].median()
    gpu_scores = jawa.dropna(subset=["GPU", "PassMark_GPU_Score"]).groupby("GPU")["PassMark_GPU_Score"].median()

    rows = []
    for name, score in cpu_scores.items():
        rows.append({"part": "cpu", "model_name": name, "norm_key": norm_cpu(name), "base_key": norm_cpu(name), "score": score})
    for name, score in gpu_scores.items():
        rows.append({"part": "gpu", "model_name": name, "norm_key": norm_gpu(name), "base_key": norm_gpu_base(name), "score": score})
    lookup = pd.DataFrame(rows)
    lookup.to_csv(OUT / "score_lookup.csv", index=False)
    return lookup


def clean_bools(df: pd.DataFrame) -> pd.DataFrame:
    for col in BOOL_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
    return df


def add_date_feature(df: pd.DataFrame) -> pd.DataFrame:
    df["sold_date"] = pd.to_datetime(df["sold_date"], errors="coerce")
    ref_date = df["sold_date"].max()
    df["days_before_ref"] = (ref_date - df["sold_date"]).dt.days
    return df


def add_score_feature(df: pd.DataFrame, part: str, lookup: pd.DataFrame) -> pd.DataFrame:
    df["score"] = np.nan
    if part not in ("cpu", "gpu"):
        return df
    norm_fn = norm_cpu if part == "cpu" else norm_gpu
    base_fn = norm_cpu if part == "cpu" else norm_gpu_base

    part_lookup = lookup[lookup["part"] == part]
    exact_map = part_lookup.groupby("norm_key")["score"].mean()
    base_map = part_lookup.groupby("base_key")["score"].mean()

    df["_norm_key"] = df["model_query"].map(norm_fn)
    df["_base_key"] = df["model_query"].map(base_fn)
    df["score"] = df["_norm_key"].map(exact_map)
    df["score"] = df["score"].fillna(df["_base_key"].map(base_map))

    n_missing = df["score"].isna().sum()
    if n_missing:
        missing_models = sorted(df.loc[df["score"].isna(), "model_query"].unique())
        print(f"  [{part}] {n_missing}/{len(df)} rows have no PassMark score match: {missing_models}")
    df.drop(columns=["_norm_key", "_base_key"], inplace=True)
    return df


def build_part(df: pd.DataFrame, part: str, lookup: pd.DataFrame):
    sub = df[df["part"] == part].copy()
    sub = clean_bools(sub)
    sub = add_date_feature(sub)
    sub = add_score_feature(sub, part, lookup)

    holdout = HOLDOUT_MODELS.get(part, set())
    is_val = sub["model_query"].isin(holdout)
    train, val = sub[~is_val].copy(), sub[is_val].copy()

    train.to_csv(OUT / f"{part}_train.csv", index=False)
    val.to_csv(OUT / f"{part}_val.csv", index=False)

    n_models_total = sub["model_query"].nunique()
    print(
        f"[{part}] total={len(sub)} rows, {n_models_total} models  |  "
        f"train={len(train)} rows ({sub[~is_val]['model_query'].nunique()} models)  |  "
        f"val={len(val)} rows (held-out models: {sorted(holdout)})"
    )


def main():
    merged = merge_ebay_data()
    lookup = build_score_lookup()
    print(f"PassMark score lookup: {len(lookup)} models ({(lookup.part=='cpu').sum()} CPU, {(lookup.part=='gpu').sum()} GPU)")
    print()

    for part in ["cpu", "gpu", "ram", "ssd"]:
        build_part(merged, part, lookup)

    print()
    print(f"Done. Processed files in {OUT}")


if __name__ == "__main__":
    main()
