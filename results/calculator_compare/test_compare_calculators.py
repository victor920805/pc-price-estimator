"""Tests for compare_calculators.py.   Run: python3 -m pytest -q test_compare_calculators.py
(or plain `python3 test_compare_calculators.py` when pytest is not installed)."""
import json
from pathlib import Path

import pandas as pd

import compare_calculators as cc

HERE = Path(__file__).resolve().parent


def test_pcgc_page_default_example():
    # Page defaults on 2026-12-06: RTX 4070, i5-14600K, 32GB DDR5, 1TB NVMe,
    # Excellent, case + PSU ticked. Each part is MSRP * (1-rate)^age * 0.9, rounded.
    parts = {"gpu": (599, 2023), "cpu": (299, 2023), "ram": (100, 2022), "storage": (80, 2022)}
    # 256 + 165 + 28 + 29 + 58 + 46 (hand-computed)
    expected = 582
    assert expected == (cc.js_round(599 * .78 ** 3 * .9) + cc.js_round(299 * .85 ** 3 * .9)
                + cc.js_round(100 * .75 ** 4 * .9) + cc.js_round(80 * .8 ** 4 * .9)
                + cc.js_round(100 * .8 ** 2 * .9) + cc.js_round(80 * .8 ** 2 * .9))
    assert cc.pcgc_value(parts) == expected


def test_pcgc_depreciation_floor():
    assert cc.pcgc_depreciation(30, "gpu") == 0.20
    assert cc.pcgc_depreciation(0, "cpu") == 1.0


def test_js_round_halves_up():
    assert cc.js_round(2.5) == 3 and cc.js_round(3.5) == 4 and cc.js_round(-0.5) == 0


def test_everycalc_page_default_example():
    # Page defaults: Dell, 3 yrs, i3 (first option), 4GB, HDD, 256GB, integrated, Like New, $1200.
    # base = 1200*.8^3 = 614.4; mults (0.8+0.9+0.9+1.0)/4 = 0.9; *1.05 brand -> 580.6
    assert round(cc.everycalc_value("Dell", 3, "i3", 4, "hdd", 256, "none", "new", 1200), 1) == 580.6


def test_every_test_set_part_is_mapped_to_a_real_menu_item():
    df = cc.load_test_set()
    for g in df.gpu:
        assert cc.GPU[g][3] in cc.PCGC_GPU_MENU
    for c in df.cpu:
        assert cc.CPU[c][2] in cc.PCGC_CPU_MENU


def test_python_matches_the_live_websites():
    """browser_results_*.json were produced by running the sites' own JS
    functions in a real browser on browser_inputs_*.json (2026-12-06)."""
    df = cc.load_test_set()
    out, _, _ = cc.build(df)
    pcgc = json.loads((HERE / "browser_results_pcgc.json").read_text())
    ec = json.loads((HERE / "browser_results_everycalc.json").read_text())
    assert list(out.pcgc_menu) == pcgc["excellent"]
    assert list(out.pcgc_menu_good) == pcgc["good"]
    assert list(out.everycalc) == ec["good"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
