"""Compare our whole-PC price model with two public "PC value" calculators.

Both calculators run entirely in the browser (no server call, no market data):
  * PC Game Check  https://pcgamecheck.com/pc-value          -> calculateValue()
  * EveryCalculators https://everycalculators.com/used-desktop-price-calculator.html
                                                              -> calculateUsedDesktopPrice()
Their JavaScript was read on 2026-12-06 and is reproduced below line for line.
The browser cross-check (browser_check.md) runs the sites' own functions on the
same inputs and confirms these Python versions give identical numbers.

Input : ../test_predictions_complete.csv (the 127-PC eBay test set, sold
        2026-11-25 to 12-03, with our reported prediction `pred_ebay_pooled`)
Output: calculator_estimates.csv, calculator_metrics.csv, browser_inputs_*.json

Run:   cd results/calculator_compare && python3 compare_calculators.py
Test:  python3 -m pytest -q test_compare_calculators.py
"""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
TEST_SET = HERE.parent / "test_predictions_complete.csv"
CURRENT_YEAR = 2026  # pcgamecheck hard-codes `currentYear` = 2026 in the page

# ---------------------------------------------------------------------------
# 1. PC Game Check: menu options exactly as on the page ("name|msrp|year")
# ---------------------------------------------------------------------------
PCGC_GPU_MENU = {
    "RTX 5090": "5090|1999|2025", "RTX 5080": "5080|999|2025",
    "RTX 5070 Ti": "5070ti|749|2025", "RTX 5070": "5070|549|2025",
    "RTX 4090": "4090|1599|2022", "RTX 4080 Super": "4080s|999|2024",
    "RTX 4080": "4080|1199|2022", "RTX 4070 Ti Super": "4070tis|799|2024",
    "RTX 4070 Ti": "4070ti|799|2023", "RTX 4070 Super": "4070s|599|2024",
    "RTX 4070": "4070|599|2023", "RTX 4060 Ti": "4060ti|449|2023",
    "RTX 4060": "4060|299|2023", "RTX 3090 Ti": "3090ti|1999|2022",
    "RTX 3090": "3090|1499|2020", "RTX 3080 Ti": "3080ti|1199|2021",
    "RTX 3080": "3080|699|2020", "RTX 3070 Ti": "3070ti|599|2021",
    "RTX 3070": "3070|499|2020", "RTX 3060 Ti": "3060ti|399|2020",
    "RTX 3060": "3060|329|2021", "RX 9070 XT": "9070xt|599|2025",
    "RX 9070": "9070|499|2025", "RX 7900 XTX": "7900xtx|999|2022",
    "RX 7900 XT": "7900xt|899|2022", "RX 7800 XT": "7800xt|499|2023",
    "RX 7700 XT": "7700xt|449|2023", "RX 7600": "7600|269|2023",
    "RX 6950 XT": "6950xt|1099|2022", "RX 6900 XT": "6900xt|999|2020",
    "RX 6800 XT": "6800xt|649|2020", "RX 6700 XT": "6700xt|479|2021",
    "RX 6600 XT": "6600xt|379|2021",
}
PCGC_CPU_MENU = {
    "Core Ultra 9 285K": "ultra9-285k|589|2024", "Core Ultra 7 265K": "ultra7-265k|394|2024",
    "Core Ultra 5 245K": "ultra5-245k|309|2024", "i9-14900K": "i9-14900k|549|2023",
    "i7-14700K": "i7-14700k|399|2023", "i5-14600K": "i5-14600k|299|2023",
    "i5-14400": "i5-14400|199|2024", "i9-13900K": "i9-13900k|549|2022",
    "i7-13700K": "i7-13700k|399|2022", "i5-13600K": "i5-13600k|299|2022",
    "i9-12900K": "i9-12900k|549|2021", "i7-12700K": "i7-12700k|399|2021",
    "i5-12600K": "i5-12600k|279|2021", "Ryzen 9 9950X": "r9-9950x|599|2024",
    "Ryzen 9 9900X": "r9-9900x|449|2024", "Ryzen 7 9800X3D": "r7-9800x3d|479|2024",
    "Ryzen 7 9700X": "r7-9700x|329|2024", "Ryzen 5 9600X": "r5-9600x|249|2024",
    "Ryzen 9 7950X3D": "r9-7950x3d|699|2023", "Ryzen 9 7950X": "r9-7950x|549|2022",
    "Ryzen 7 7800X3D": "r7-7800x3d|449|2023", "Ryzen 7 7700X": "r7-7700x|349|2022",
    "Ryzen 5 7600X": "r5-7600x|249|2022", "Ryzen 9 5950X": "r9-5950x|549|2020",
    "Ryzen 9 5900X": "r9-5900x|449|2020", "Ryzen 7 5800X3D": "r7-5800x3d|449|2022",
    "Ryzen 7 5800X": "r7-5800x|299|2020", "Ryzen 5 5600X": "r5-5600x|199|2020",
}
PCGC_RAM_MENU = {("DDR5", 64): "ddr5-64|200|2022", ("DDR5", 32): "ddr5-32|100|2022",
                 ("DDR5", 16): "ddr5-16|50|2022", ("DDR4", 64): "ddr4-64|120|2020",
                 ("DDR4", 32): "ddr4-32|60|2020", ("DDR4", 16): "ddr4-16|30|2020"}
PCGC_STORAGE_MENU = {"nvme-4tb": "nvme-4tb|300|2023", "nvme-2tb": "nvme-2tb|150|2022",
                     "nvme-1tb": "nvme-1tb|80|2022", "sata-2tb": "sata-2tb|100|2020",
                     "sata-1tb": "sata-1tb|50|2020", "sata-500": "sata-500|25|2020"}
PCGC_DEFAULT_CONDITION = 0.9   # page default "Excellent"
PCGC_DEFAULT_CASE, PCGC_DEFAULT_PSU, PCGC_DEFAULT_COOLER = True, True, False  # page defaults

# ---------------------------------------------------------------------------
# 2. Part facts for the test set.
#    gpu: launch MSRP (USD), launch year, EveryCalc tier, nearest PCGC menu item
#    cpu: launch MSRP (USD), launch year, nearest PCGC menu item
#    For parts that ARE on the PCGC menu we use the menu's own MSRP/year, so
#    "pcgc_true" equals "pcgc_menu" for those parts.
#    Nearest menu item = the listed part closest in performance; a part slower
#    than everything listed maps to the slowest listed part of the same brand
#    (RTX 3060 / RX 7600 for GPUs, i5-14400 / Ryzen 5 5600X for CPUs).
# ---------------------------------------------------------------------------
GPU = {  # name: (msrp, year, everycalc_tier, pcgc_menu_name)
    "GTX 1050 Ti": (139, 2016, "low", "RTX 3060"), "GTX 1060": (249, 2016, "low", "RTX 3060"),
    "GTX 1070": (379, 2016, "low", "RTX 3060"), "GTX 1080": (599, 2016, "mid", "RTX 3060"),
    "GTX 1660": (219, 2019, "low", "RTX 3060"), "GTX 1660 Super": (229, 2019, "low", "RTX 3060"),
    "GTX 1660 Ti": (279, 2019, "low", "RTX 3060"), "RTX 2060": (349, 2019, "mid", "RTX 3060"),
    "RTX 2060 Super": (399, 2019, "mid", "RTX 3060"), "RTX 2070": (499, 2018, "mid", "RTX 3060"),
    "RTX 2070 Super": (499, 2019, "mid", "RTX 3060 Ti"), "RTX 2080 Super": (699, 2019, "mid", "RTX 3060 Ti"),
    "RTX 2080 Ti": (999, 2018, "high", "RTX 3070"), "RTX 3050": (249, 2022, "low", "RTX 3060"),
    "RTX 3060": (329, 2021, "mid", "RTX 3060"), "RTX 3060 Ti": (399, 2020, "mid", "RTX 3060 Ti"),
    "RTX 3070": (499, 2020, "mid", "RTX 3070"), "RTX 3080": (699, 2020, "high", "RTX 3080"),
    "RTX 3090": (1499, 2020, "high", "RTX 3090"), "RTX 4060": (299, 2023, "mid", "RTX 4060"),
    "RTX 4060 Ti": (449, 2023, "mid", "RTX 4060 Ti"), "RTX 4070": (599, 2023, "high", "RTX 4070"),
    "RTX 4070 Ti": (799, 2023, "high", "RTX 4070 Ti"), "RTX 4090": (1599, 2022, "high", "RTX 4090"),
    "RTX 5060": (299, 2025, "mid", "RTX 4060 Ti"), "RTX 5060 Ti": (379, 2025, "mid", "RTX 4060 Ti"),
    "RTX 5070": (549, 2025, "high", "RTX 5070"), "RTX 5070 Ti": (749, 2025, "high", "RTX 5070 Ti"),
    "RTX 5080": (999, 2025, "high", "RTX 5080"), "RTX 5090": (1999, 2025, "high", "RTX 5090"),
    "RX 480": (239, 2016, "low", "RX 7600"), "RX 550": (79, 2017, "low", "RX 7600"),
    "RX 570": (169, 2017, "low", "RX 7600"), "RX 580": (229, 2017, "low", "RX 7600"),
    "RX 5700 XT": (399, 2019, "mid", "RX 6600 XT"), "RX 6600": (329, 2021, "mid", "RX 7600"),
    "RX 6600 XT": (379, 2021, "mid", "RX 6600 XT"), "RX 6650 XT": (399, 2022, "mid", "RX 6600 XT"),
    "RX 6700 XT": (479, 2021, "mid", "RX 6700 XT"), "RX 6750 XT": (549, 2022, "mid", "RX 6700 XT"),
    "RX 7700 XT": (449, 2023, "mid", "RX 7700 XT"), "RX 7800 XT": (499, 2023, "high", "RX 7800 XT"),
    "RX 9060 XT": (349, 2025, "mid", "RX 7700 XT"),
}
CPU = {  # name: (msrp, year, pcgc_menu_name)
    "Core Ultra 7 265F": (379, 2025, "Core Ultra 7 265K"), "Core Ultra 9 285": (549, 2025, "Core Ultra 9 285K"),
    "Core Ultra 9 285K": (589, 2024, "Core Ultra 9 285K"),
    "Ryzen 5 1600": (219, 2017, "Ryzen 5 5600X"), "Ryzen 5 3600": (199, 2019, "Ryzen 5 5600X"),
    "Ryzen 5 5500": (159, 2022, "Ryzen 5 5600X"), "Ryzen 5 5600": (199, 2022, "Ryzen 5 5600X"),
    "Ryzen 5 5600G": (259, 2021, "Ryzen 5 5600X"), "Ryzen 5 5600X": (199, 2020, "Ryzen 5 5600X"),
    "Ryzen 5 5600XT": (194, 2024, "Ryzen 5 5600X"), "Ryzen 5 7600": (229, 2023, "Ryzen 5 7600X"),
    "Ryzen 5 7600X": (249, 2022, "Ryzen 5 7600X"), "Ryzen 5 8400F": (169, 2024, "Ryzen 5 7600X"),
    "Ryzen 5 8500G": (179, 2024, "Ryzen 5 5600X"), "Ryzen 5 9600X": (249, 2024, "Ryzen 5 9600X"),
    "Ryzen 7 1800X": (499, 2017, "Ryzen 5 5600X"), "Ryzen 7 2700": (299, 2018, "Ryzen 5 5600X"),
    "Ryzen 7 2700X": (329, 2018, "Ryzen 5 5600X"), "Ryzen 7 3700X": (329, 2019, "Ryzen 7 5800X"),
    "Ryzen 7 3800X": (399, 2019, "Ryzen 7 5800X"), "Ryzen 7 5700": (175, 2023, "Ryzen 7 5800X"),
    "Ryzen 7 5700G": (359, 2021, "Ryzen 7 5800X"), "Ryzen 7 5700X": (299, 2022, "Ryzen 7 5800X"),
    "Ryzen 7 5800": (299, 2021, "Ryzen 7 5800X"), "Ryzen 7 5800X": (299, 2020, "Ryzen 7 5800X"),
    "Ryzen 7 5800XT": (249, 2024, "Ryzen 7 5800X"), "Ryzen 7 7700": (329, 2023, "Ryzen 7 7700X"),
    "Ryzen 7 7800X3D": (449, 2023, "Ryzen 7 7800X3D"), "Ryzen 7 8700F": (269, 2024, "Ryzen 7 7700X"),
    "Ryzen 7 9700X": (329, 2024, "Ryzen 7 9700X"), "Ryzen 7 9800X3D": (479, 2024, "Ryzen 7 9800X3D"),
    "Ryzen 9 3900X": (499, 2019, "Ryzen 9 5900X"), "Ryzen 9 3950X": (749, 2019, "Ryzen 9 5950X"),
    "Ryzen 9 5900X": (449, 2020, "Ryzen 9 5900X"), "Ryzen 9 7900X3D": (599, 2023, "Ryzen 9 7950X3D"),
    "Ryzen 9 9900X": (449, 2024, "Ryzen 9 9900X"),
    "i3-9100F": (79, 2019, "i5-14400"), "i5-8400": (182, 2017, "i5-14400"),
    "i5-8500": (192, 2018, "i5-14400"), "i5-9400F": (157, 2019, "i5-14400"),
    "i5-10400": (182, 2020, "i5-14400"), "i5-10400F": (155, 2020, "i5-14400"),
    "i5-10500": (192, 2020, "i5-14400"), "i5-10600K": (262, 2020, "i5-14400"),
    "i5-11400F": (157, 2021, "i5-14400"), "i5-12400F": (167, 2022, "i5-14400"),
    "i5-13400F": (196, 2023, "i5-14400"), "i5-14400F": (196, 2024, "i5-14400"),
    "i7-7700": (303, 2017, "i5-14400"), "i7-7800X": (383, 2017, "i5-14400"),
    "i7-8700": (303, 2017, "i5-14400"), "i7-8700K": (359, 2017, "i5-14400"),
    "i7-9700": (323, 2019, "i5-14400"), "i7-9700K": (374, 2018, "i5-14400"),
    "i7-10700": (323, 2020, "i5-14400"), "i7-10700K": (374, 2020, "i5-14400"),
    "i7-11700F": (323, 2021, "i5-14400"), "i7-11700K": (399, 2021, "i5-14400"),
    "i7-11700KF": (374, 2021, "i5-14400"), "i7-12700": (323, 2022, "i7-12700K"),
    "i7-12700F": (314, 2022, "i7-12700K"), "i7-12700K": (399, 2021, "i7-12700K"),
    "i7-12700KF": (384, 2021, "i7-12700K"), "i7-13700": (384, 2023, "i7-13700K"),
    "i7-13700K": (399, 2022, "i7-13700K"), "i7-14700F": (384, 2024, "i7-14700K"),
    "i7-14700KF": (384, 2023, "i7-14700K"), "i9-9900K": (488, 2018, "i5-14400"),
    "i9-10900K": (488, 2020, "i5-14400"), "i9-13900K": (549, 2022, "i9-13900K"),
    "i9-14900K": (549, 2023, "i9-14900K"), "i9-14900KF": (564, 2023, "i9-14900K"),
}
# Use the PCGC menu's own price/year for parts that are on the menu.
for _n, _v in PCGC_GPU_MENU.items():
    if _n in GPU:
        _m, _y = _v.split("|")[1:]
        GPU[_n] = (int(_m), int(_y), GPU[_n][2], _n)
for _n, _v in PCGC_CPU_MENU.items():
    if _n in CPU:
        _m, _y = _v.split("|")[1:]
        CPU[_n] = (int(_m), int(_y), _n)

# Per-unit prices implied by the PCGC menu, used for RAM/storage sizes that are
# not on the menu (e.g. 8 GB or 128 GB RAM). HDD is not on the menu at all:
# $20/TB, 2020 is our assumption.
RAM_PER_GB = {"DDR4": (60 / 32, 2020), "DDR5": (100 / 32, 2022)}
STORAGE_PER_TB = {"nvme": (80, 2022), "sata": (50, 2020), "hdd": (20, 2020)}
EC_OTHER_PARTS_NEW = 350  # motherboard + PSU + case + cooler, new, for the "original price"


def load_test_set() -> pd.DataFrame:
    cols = {"PC_ID": "id", "Title": "title", "GPU": "gpu", "CPU": "cpu", "RAM_GB": "ram_gb",
            "Storage_GB": "storage_gb", "Storage_Type": "storage_type", "Price_USD": "sold_price",
            "pred_ebay_pooled": "our_pred", "Sold_Date": "sold_date"}
    return pd.read_csv(TEST_SET).rename(columns=cols)[list(cols.values())]


def is_ddr5(row) -> bool:
    cpu = row["cpu"]
    am5 = cpu.startswith(("Ryzen 5 7", "Ryzen 7 7", "Ryzen 9 7", "Ryzen 5 8", "Ryzen 7 8",
                          "Ryzen 5 9", "Ryzen 7 9", "Ryzen 9 9"))
    return "DDR5" in row["title"].upper() or am5 or cpu.startswith("Core Ultra")


def storage_kind(storage_type: str) -> str:
    s = storage_type.lower()
    return "nvme" if "nvme" in s else "hdd" if "hdd" in s else "sata"


# ---------------------------------------------------------------------------
# 3. The two calculators, reproduced from their JavaScript
# ---------------------------------------------------------------------------
def js_round(x: float) -> int:
    """JavaScript Math.round (halves round up), unlike Python's banker's round."""
    return math.floor(x + 0.5)


def pcgc_depreciation(years: int, kind: str) -> float:
    rate = {"gpu": 0.22, "cpu": 0.15, "ram": 0.25, "storage": 0.20}.get(kind, 0.20)
    return max(0.20, (1 - rate) ** years)


def pcgc_value(parts: dict, condition: float = PCGC_DEFAULT_CONDITION,
               has_case: bool = PCGC_DEFAULT_CASE, has_psu: bool = PCGC_DEFAULT_PSU,
               has_cooler: bool = PCGC_DEFAULT_COOLER, current_year: int = CURRENT_YEAR) -> int:
    """parts = {"gpu": (msrp, year), "cpu": ..., "ram": ..., "storage": ...}"""
    comps = [(msrp, current_year - year, kind) for kind, (msrp, year) in parts.items()]
    if has_case:
        comps.append((100, 2, "other"))
    if has_psu:
        comps.append((80, 2, "other"))
    if has_cooler:
        comps.append((60, 2, "other"))
    return sum(js_round(m * pcgc_depreciation(age, k) * condition) for m, age, k in comps)


def everycalc_value(brand: str, age: float, cpu: str, ram: float, storage: str,
                    storage_size: float, gpu: str, condition: str, original_price: float) -> float:
    cpu_mult = {"i3": 0.8, "i5": 1.0, "i7": 1.2, "i9": 1.4,
                "r3": 0.8, "r5": 1.0, "r7": 1.2, "r9": 1.4}.get(cpu, 1.0)
    ram_mult = 0.9
    if ram >= 16:
        ram_mult = 1.0
    if ram >= 32:
        ram_mult = 1.1
    size_mult = 1.0
    if storage_size >= 1024:
        size_mult = 1.1
    if storage_size >= 2048:
        size_mult = 1.15
    storage_mult = {"hdd": 0.9, "ssd": 1.0, "nvme": 1.2}.get(storage, 1.0) * size_mult
    gpu_mult = {"none": 1.0, "low": 1.1, "mid": 1.3, "high": 1.6}.get(gpu, 1.0)
    cond_mult = {"new": 1.0, "good": 0.85, "fair": 0.70, "poor": 0.50}.get(condition, 1.0)
    brand_mult = {"Dell": 1.05, "HP": 1.05, "Lenovo": 1.05, "Apple": 1.15,
                  "Acer": 0.95, "ASUS": 1.0, "Custom": 1.10}.get(brand, 1.0)
    if age <= 1:
        dep = 0.35
    elif age <= 2:
        dep = 0.25
    elif age <= 3:
        dep = 0.20
    elif age <= 5:
        dep = 0.15
    else:
        dep = 0.10
    base = original_price * (1 - dep) ** age
    comp = base * (cpu_mult + ram_mult + storage_mult + gpu_mult) / 4
    return comp * brand_mult * cond_mult  # page shows Math.round(finalValue)


# ---------------------------------------------------------------------------
# 4. Turning one eBay listing into each calculator's inputs
# ---------------------------------------------------------------------------
def pcgc_menu_inputs(row) -> dict:
    """What a person would pick from PCGC's dropdowns for this PC."""
    ddr = "DDR5" if is_ddr5(row) else "DDR4"
    ram = min(PCGC_RAM_MENU, key=lambda k: (k[0] != ddr, abs(k[1] - row["ram_gb"]), -k[1]))
    kind, gb = storage_kind(row["storage_type"]), row["storage_gb"]
    if gb < 750:
        st = "sata-500"
    elif gb <= 1500:
        st = "nvme-1tb" if kind == "nvme" else "sata-1tb"
    elif gb <= 3000 or kind != "nvme":
        st = "nvme-2tb" if kind == "nvme" else "sata-2tb"
    else:
        st = "nvme-4tb"
    return {"gpu": PCGC_GPU_MENU[GPU[row["gpu"]][3]], "cpu": PCGC_CPU_MENU[CPU[row["cpu"]][2]],
            "ram": PCGC_RAM_MENU[ram], "storage": PCGC_STORAGE_MENU[st]}


def parse_menu(v: str) -> tuple[int, int]:
    _, msrp, year = v.split("|")
    return int(msrp), int(year)


def true_parts(row) -> dict:
    """The PC's actual parts, priced the way PCGC prices its own menu items."""
    ddr = "DDR5" if is_ddr5(row) else "DDR4"
    per_gb, ram_year = RAM_PER_GB[ddr]
    per_tb, st_year = STORAGE_PER_TB[storage_kind(row["storage_type"])]
    return {"gpu": GPU[row["gpu"]][:2], "cpu": CPU[row["cpu"]][:2],
            "ram": (round(per_gb * row["ram_gb"]), ram_year),
            "storage": (round(per_tb * row["storage_gb"] / 1000), st_year)}


BRANDS = [("Alienware", "Dell"), ("Dell", "Dell"), ("HP ", "HP"), ("OMEN", "HP"),
          ("Lenovo", "Lenovo"), ("Legion", "Lenovo"), ("ASUS", "ASUS"), ("ROG", "ASUS"),
          ("Acer", "Acer"), ("Predator", "Acer")]


def everycalc_inputs(row) -> dict:
    title = row["title"]
    brand = next((b for key, b in BRANDS if key.lower() in title.lower()), "Custom")
    cpu = row["cpu"]
    if cpu.startswith("Core Ultra"):
        tier = "i" + cpu.split()[2]
    elif cpu.startswith("Ryzen"):
        tier = "r" + cpu.split()[1]
    else:
        tier = cpu[:2]
    parts = true_parts(row)
    original = sum(m for m, _ in parts.values()) + EC_OTHER_PARTS_NEW
    age = max(1, CURRENT_YEAR - max(parts["gpu"][1], parts["cpu"][1]))
    sizes = [256, 512, 1024, 2048]
    size = max([s for s in sizes if s <= row["storage_gb"] * 1.024] or [256])
    kind = {"nvme": "nvme", "sata": "ssd", "hdd": "hdd"}[storage_kind(row["storage_type"])]
    return {"brand": brand, "age": age, "cpu": tier, "ram": int(min(64, max(4, row["ram_gb"]))),
            "storage": kind, "storage_size": size, "gpu": GPU[row["gpu"]][2],
            "condition": "good", "original_price": original}


# ---------------------------------------------------------------------------
# 5. Metrics
# ---------------------------------------------------------------------------
def metrics(y: pd.Series, p: pd.Series) -> dict:
    err = p - y
    ape = err.abs() / y
    # Best single scale factor for this tool (chosen on the test set itself, so
    # it flatters the tool): tells us whether the tool only has the wrong level.
    grid = [c / 100 for c in range(20, 401)]
    best_c = min(grid, key=lambda c: ((c * p - y).abs() / y).mean())
    return {"n": len(y), "MAE": err.abs().mean(), "MAPE_%": 100 * ape.mean(),
            "MdAPE_%": 100 * ape.median(), "bias_%": 100 * (err / y).mean(),
            "within_15%_share": 100 * (ape <= 0.15).mean(),
            "spearman": y.rank().corr(p.rank()),  # Spearman = Pearson on ranks
            "best_scale": best_c,
            "MAPE_after_best_scale_%": 100 * ((best_c * p - y).abs() / y).mean()}


def build(df: pd.DataFrame) -> tuple[pd.DataFrame, list, list]:
    out = df.copy()
    menu = [pcgc_menu_inputs(r) for _, r in df.iterrows()]
    out["pcgc_gpu_pick"] = [m["gpu"] for m in menu]
    out["pcgc_cpu_pick"] = [m["cpu"] for m in menu]
    out["pcgc_ram_pick"] = [m["ram"] for m in menu]
    out["pcgc_storage_pick"] = [m["storage"] for m in menu]
    out["pcgc_exact"] = [GPU[g][3] == g and CPU[c][2] == c for g, c in zip(df.gpu, df.cpu)]
    out["pcgc_menu"] = [pcgc_value({k: parse_menu(v) for k, v in m.items()}) for m in menu]
    out["pcgc_menu_good"] = [pcgc_value({k: parse_menu(v) for k, v in m.items()}, condition=0.8)
                             for m in menu]
    out["pcgc_menu_best"] = [pcgc_value({k: parse_menu(v) for k, v in m.items()}, condition=1.0,
                                        has_cooler=True) for m in menu]
    out["pcgc_true"] = [pcgc_value(true_parts(r)) for _, r in df.iterrows()]
    ec = [everycalc_inputs(r) for _, r in df.iterrows()]
    for k in ("brand", "age", "original_price"):
        out[f"ec_{k}"] = [e[k] for e in ec]
    out["everycalc"] = [js_round(everycalc_value(**e)) for e in ec]
    return out, menu, ec


MODELS = {"our_pred": "Our model (reported test predictions)",
          "pcgc_menu": "PC Game Check, as a user would enter it (dropdowns, 'Excellent')",
          "pcgc_menu_good": "PC Game Check, dropdowns, condition 'Good'",
          "pcgc_menu_best": "PC Game Check, dropdowns, most generous ('Like New' + all 3 extras)",
          "pcgc_true": "PC Game Check formula with each PC's real parts",
          "everycalc": "EveryCalculators (estimated original price, 'Good')"}


def main() -> None:
    df = load_test_set()
    missing = sorted(set(df.gpu) - set(GPU)) + sorted(set(df.cpu) - set(CPU))
    if missing:
        sys.exit(f"Parts missing from the lookup tables: {missing}")
    out, menu, ec = build(df)
    out.to_csv(HERE / "calculator_estimates.csv", index=False)
    (HERE / "browser_inputs_pcgc.json").write_text(json.dumps(
        [{"id": str(i), **m} for i, m in zip(df.id, menu)]))
    (HERE / "browser_inputs_everycalc.json").write_text(json.dumps(
        [{"id": str(i), **e} for i, e in zip(df.id, ec)]))
    rows = []
    for subset, mask in [("all 127", out.index == out.index),
                         ("GPU and CPU both on PCGC menu", out.pcgc_exact)]:
        for col, label in MODELS.items():
            rows.append({"subset": subset, "estimator": label,
                         **metrics(out.loc[mask, "sold_price"], out.loc[mask, col])})
    m = pd.DataFrame(rows)
    # Paired bootstrap over listings: 95% interval of (tool MAPE - our MAPE).
    rng = random.Random(441)
    ape = {col: ((out[col] - out.sold_price).abs() / out.sold_price).to_numpy() for col in MODELS}
    n = len(out)
    draws = {col: [] for col in MODELS}
    for _ in range(2000):
        idx = [rng.randrange(n) for _ in range(n)]
        ours = sum(ape["our_pred"][i] for i in idx) / n
        for col in MODELS:
            draws[col].append(100 * (sum(ape[col][i] for i in idx) / n - ours))
    ci = {col: sorted(v) for col, v in draws.items()}
    m["MAPE_minus_ours_95CI"] = [
        f"[{ci[c][50]:.1f}, {ci[c][1949]:.1f}]" if s_ == "all 127" else ""
        for s_, c in zip(m.subset, list(MODELS) * 2)]
    m.to_csv(HERE / "calculator_metrics.csv", index=False, float_format="%.3f")

    # MAPE by sold-price band (thirds of the test set)
    out["price_band"] = pd.qcut(out.sold_price, 3, labels=["low third", "middle third", "high third"])
    band = out.groupby("price_band", observed=True).apply(lambda g: pd.Series(
        {"n": len(g), "price_range": f"${g.sold_price.min():.0f}-${g.sold_price.max():.0f}",
         **{col: 100 * ((g[col] - g.sold_price).abs() / g.sold_price).mean() for col in MODELS}}))
    band.to_csv(HERE / "calculator_mape_by_band.csv", float_format="%.2f")

    # EveryCalculators depends on the "original price" we had to invent: show how
    # its MAPE moves with the assumed cost of the non-tracked parts.
    sens = []
    for other in (0, 175, 350, 525, 700):
        for cond in ("new", "good"):
            est = []
            for e in ec:
                e2 = dict(e, condition=cond)
                e2["original_price"] = e["original_price"] - EC_OTHER_PARTS_NEW + other
                est.append(js_round(everycalc_value(**e2)))
            est = pd.Series(est, index=out.index)
            sens.append({"other_parts_new_$": other, "condition": cond,
                         "MAPE_%": 100 * ((est - out.sold_price).abs() / out.sold_price).mean(),
                         "bias_%": 100 * ((est - out.sold_price) / out.sold_price).mean()})
    sens = pd.DataFrame(sens)
    sens.to_csv(HERE / "everycalc_sensitivity.csv", index=False, float_format="%.2f")

    with pd.option_context("display.width", 250, "display.max_colwidth", 70):
        print(m.round(2).to_string(index=False))
        print()
        print(band.round(1).to_string())
        print()
        print(sens.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
