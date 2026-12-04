"""
Exports the finished eBay-calibrated pipeline (predict_new_pcs.py's pred_ebay_pooled) to docs/model.json for
the static web app in docs/ (served by GitHub Pages).

Every part model reduces to log(price) = a + b * f(key) once the other part features are fixed the way
whole-PC listings fill them (no sale date, unknown sticks/speed/health, ...):
  CPU  f = log(PassMark score)          GPU  f = PassMark score
  RAM  f = log(total GB), a per DDR gen SSD  f = log(capacity GB), a per interface (HDDs are priced at 0)
This script fits a and b by probing the trained models and refuses to export if the fit isn't exact, so the
web app gives the same prices as Python. The final model is a scaled Ridge over 8 features, exported as is.

Run from src/:  ../.venv/bin/python -W ignore export_web_model.py
"""
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

import ebay_model
from cv_eval import train_best_part_models
from estimate_whole_pc import load_jawa_sold, predict_parts

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "model.json"
LOOKUP = ROOT / "data" / "processed_v2" / "score_lookup.csv"
TEST_SUMMARY = ROOT / "results" / "test_predictions_complete_summary.csv"  # 127-PC full-spec test set
TOL = 1e-9

BASE_PC = dict(CPU="x", GPU="x", RAM_GB=16.0, RAM_Type="DDR4", Storage_GB=1000.0, Storage_Type="NVMe SSD",
               PassMark_CPU_Score=20000.0, PassMark_GPU_Score=15000.0, Condition="used", Title="")


def probe(parts, part, column, grid, transform, **fixed):
    pcs = pd.DataFrame([BASE_PC] * len(grid))
    pcs[column] = grid
    for k, v in fixed.items():
        pcs[k] = v
    y = np.log(predict_parts(pcs, parts)[part].to_numpy())
    A = np.c_[np.ones(len(grid)), transform(grid)]
    (a, b), *_ = np.linalg.lstsq(A, y, rcond=None)
    worst = np.abs(A @ [a, b] - y).max()
    if worst > TOL:
        raise SystemExit(f"{part} {fixed}: price isn't exactly log-linear (max residual {worst:.2e}); "
                         "the web app's formula would be wrong -- update this exporter")
    return float(a), float(b)


def main():
    parts = train_best_part_models(ebay_model.BEST_PARTS)
    pooled = ebay_model.fit(parts, pd.concat(load_jawa_sold(), ignore_index=True), ebay_model.load_dev())
    scale, ridge = pooled.named_steps["scale"], pooled.named_steps["model"]

    a_cpu, b_cpu = probe(parts, "cpu", "PassMark_CPU_Score", np.geomspace(500, 80000, 40), np.log)
    a_gpu, b_gpu = probe(parts, "gpu", "PassMark_GPU_Score", np.geomspace(500, 50000, 40), lambda x: x)
    ram, ssd = {}, {}
    # "unknown" = RAM type not given, which the pipeline's imputer fills like most listings do
    for ddr in ["DDR3", "DDR4", "DDR5", "unknown"]:
        ram[ddr] = probe(parts, "ram", "RAM_GB", np.array([4, 8, 16, 32, 64, 128.0]), np.log,
                         RAM_Type=np.nan if ddr == "unknown" else ddr)
    for kind in ["NVMe SSD", "SATA SSD", "SSD"]:
        ssd[kind] = probe(parts, "ssd", "Storage_GB", np.geomspace(64, 8000, 20), np.log, Storage_Type=kind)
    # One shared slope per part; only the intercept moves with DDR gen / interface
    for fits in (ram, ssd):
        slopes = [b for _, b in fits.values()]
        assert np.ptp(slopes) < TOL, slopes

    lookup = pd.read_csv(LOOKUP)
    models = {p: [{"name": r.model_name, "score": float(r.score)}
                  for r in lookup[lookup.part == p].sort_values("model_name").itertuples()] for p in ["cpu", "gpu"]}

    test = pd.read_csv(TEST_SUMMARY).set_index("method").loc["eBay-calibrated pooled Ridge"]
    model = {
        "exported": date.today().isoformat(),
        "parts": {
            "cpu": {"a": a_cpu, "b": b_cpu, "x": "log_score"},
            "gpu": {"a": a_gpu, "b": b_gpu, "x": "score"},
            "ram": {"a": {k: v[0] for k, v in ram.items()}, "b": ram["DDR4"][1], "x": "log_gb"},
            "ssd": {"a": {k: v[0] for k, v in ssd.items()}, "b": ssd["NVMe SSD"][1], "x": "log_gb"},
            "floor": 5.0, "parts_sum_floor": 50.0,
        },
        "pooled": {"features": ebay_model.FEATURES, "mean": scale.mean_.tolist(), "scale": scale.scale_.tolist(),
                   "coef": ridge.coef_.tolist(), "intercept": float(ridge.intercept_)},
        "models": models,
        "test": {"n": int(test["n"]), "mape_pct": float(test["mape_pct"])},
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(model, indent=1))
    print(f"Wrote {OUT.relative_to(ROOT)}: {len(models['cpu'])} CPUs, {len(models['gpu'])} GPUs")


if __name__ == "__main__":
    main()
