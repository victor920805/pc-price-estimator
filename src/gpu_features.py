"""
GPU chip-vendor + generation features parsed from a GPU model name, e.g.
  "RTX 5070 12GB" / "GeForce RTX 5070" -> vendor nvidia, generation nvidia-50, release_year 2025, vram_gb 12
  "RX 6800 XT 16GB" / "Radeon RX 6800 XT" -> vendor amd,    generation amd-6000,  release_year 2020, vram_gb 16

Why: at the same PassMark score, newer generations sell for much more used (RTX 5060 ~ $400 vs
RTX 3060 Ti ~ $260 at nearly identical scores), which a score-only model can't see. The features
are parsed from the name alone, so they work the same on eBay part rows (`model_query`), Jawa
whole-PC rows and eBay whole-PC rows (`GPU`), and for models never seen in training.
"""
import re

import numpy as np
import pandas as pd

# (vendor, series regex on the lower-cased name, generation label, launch year of that generation)
_GENERATIONS = [
    ("nvidia", r"\brtx\s*50\d\d", "nvidia-50", 2025),
    ("nvidia", r"\brtx\s*40\d\d", "nvidia-40", 2022),
    ("nvidia", r"\brtx\s*30\d\d", "nvidia-30", 2020),
    ("nvidia", r"\brtx\s*20\d\d", "nvidia-20", 2018),
    ("nvidia", r"\bgtx\s*16\d\d", "nvidia-16", 2019),
    ("nvidia", r"\bgtx\s*10\d\d", "nvidia-10", 2016),
    ("nvidia", r"\bgtx\s*9\d\d\b", "nvidia-9", 2014),
    ("amd", r"\brx\s*9\d\d\d", "amd-9000", 2025),
    ("amd", r"\brx\s*7\d\d\d", "amd-7000", 2022),
    ("amd", r"\brx\s*6\d\d\d", "amd-6000", 2020),
    ("amd", r"\brx\s*5\d\d\d", "amd-5000", 2019),
    ("amd", r"\brx\s*(4|5)\d\d\b", "amd-polaris", 2016),
    ("amd", r"\brx\s*vega", "amd-vega", 2017),
    ("intel", r"\barc\s*b\d", "intel-b", 2024),
    ("intel", r"\barc\s*a\d", "intel-a", 2022),
]


def _parse_one(name) -> tuple:
    if not isinstance(name, str):
        return (np.nan, np.nan, np.nan, np.nan)
    s = name.lower()
    vram = re.search(r"(\d+)\s*gb", s)
    vram_gb = float(vram.group(1)) if vram else np.nan
    for vendor, pattern, gen, year in _GENERATIONS:
        if re.search(pattern, s):
            return (vendor, gen, float(year), vram_gb)
    vendor = "nvidia" if re.search(r"rtx|gtx|geforce|quadro", s) else "amd" if re.search(r"\brx\b|radeon", s) \
        else "intel" if "arc" in s else np.nan
    return (vendor, np.nan, np.nan, vram_gb)


def gpu_features(names: pd.Series) -> pd.DataFrame:
    """Columns: gpu_vendor, gpu_generation, gpu_release_year, gpu_vram_gb (NaN where not parseable)."""
    parsed = [_parse_one(n) for n in names]
    return pd.DataFrame(parsed, index=names.index,
                        columns=["gpu_vendor", "gpu_generation", "gpu_release_year", "gpu_vram_gb"])
