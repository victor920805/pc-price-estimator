"""
Build cleaned, feature-engineered train/val splits for the per-part price models.

Source data:
  data/parts_all.csv      - eBay sold-listing data for CPU/GPU/RAM/SSD (main train/val source)
  data/jawa_train.csv     - Jawa.gg whole-PC listings (used here only to build a
  data/jawa_val.csv         model -> performance-score lookup table, interim stand-in
                             for PassMark until we have that data)

Split strategy (per proposal 4a): split by MODEL, not randomly by row, so the
validation set contains some CPU/GPU models the training set never saw. This is
what lets us test whether the score-based feature actually generalizes.

Output:
  data/processed/{part}_train.csv
  data/processed/{part}_val.csv
  data/processed/score_lookup.csv   (model -> jawa score, for reference / reuse)
"""
import re
import csv
from pathlib import Path
from collections import defaultdict

import pandas as pd
import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"
OUT = DATA / "processed"
OUT.mkdir(exist_ok=True)

# Models to hold out entirely for validation (per-part), so validation tests
# generalization to *unseen* models, not just unseen listings of a known model.
# Picked to span price tiers (budget / mid / high-end).
HOLDOUT_MODELS = {
    "cpu": {"i3-12100F", "Ryzen 5 5600X", "i7-12700"},
    "gpu": {"GTX 1660 Super 6GB", "RTX 3070 8GB", "RX 6800 XT 16GB"},
    "ram": {"32GB DDR4"},
    "ssd": {"1TB NVMe SSD"},
}

BOOL_COLS = ["is_oem", "has_box", "no_box", "tested", "lhr", "mentions_mining", "title_mismatch"]


def norm_cpu(name: str) -> str:
    return name.replace("Core ", "").replace("Core Ultra ", "Ultra ").strip().lower()


def norm_gpu(name: str) -> str:
    """Normalized key WITH memory size kept (size changes performance, e.g. 1060 3GB vs 6GB)."""
    s = name.replace("GeForce ", "").replace("Radeon ", "")
    s = re.sub(r"\s+", " ", s)
    return s.strip().lower()


def norm_gpu_base(name: str) -> str:
    """Fallback key with memory size stripped, for when an exact (with-size) match fails."""
    s = norm_gpu(name)
    s = re.sub(r"\s*\d+\s*gb\b", "", s)
    return s.strip()


def build_score_lookup() -> pd.DataFrame:
    """Model -> performance score, built from Jawa data (interim stand-in for PassMark)."""
    jawa = pd.concat(
        [pd.read_csv(DATA / "jawa_train.csv"), pd.read_csv(DATA / "jawa_val.csv")],
        ignore_index=True,
    )

    cpu_scores = (
        jawa.dropna(subset=["CPU", "Jawa_CPU_Score"])
        .groupby("CPU")["Jawa_CPU_Score"]
        .median()
    )
    gpu_scores = (
        jawa.dropna(subset=["GPU", "Jawa_GPU_Score"])
        .groupby("GPU")["Jawa_GPU_Score"]
        .median()
    )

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
    # exact (model_query normalized, memory size kept for GPU) -> score, deduped by mean
    exact_map = part_lookup.groupby("norm_key")["score"].mean()
    # fallback (memory size stripped for GPU; same as exact for CPU) -> score, deduped by mean
    base_map = part_lookup.groupby("base_key")["score"].mean()

    df["_norm_key"] = df["model_query"].map(norm_fn)
    df["_base_key"] = df["model_query"].map(base_fn)
    df["score"] = df["_norm_key"].map(exact_map)
    df["score"] = df["score"].fillna(df["_base_key"].map(base_map))

    n_missing = df["score"].isna().sum()
    if n_missing:
        print(f"  [{part}] {n_missing}/{len(df)} rows have no score match (model not in Jawa lookup)")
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

    print(
        f"[{part}] total={len(sub)}  train={len(train)} ({sub[~is_val]['model_query'].nunique()} models)  "
        f"val={len(val)} ({sorted(holdout)})"
    )


def main():
    parts_all = pd.read_csv(DATA / "parts_all.csv")
    lookup = build_score_lookup()
    print(f"Score lookup built: {len(lookup)} models ({(lookup.part=='cpu').sum()} CPU, {(lookup.part=='gpu').sum()} GPU)")
    print()

    for part in ["cpu", "gpu", "ram", "ssd"]:
        build_part(parts_all, part, lookup)

    print()
    print(f"Done. Processed files in {OUT}")


if __name__ == "__main__":
    main()
