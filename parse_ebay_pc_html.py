"""Parses saved eBay sold whole-PC search pages into the dev/test set format

Specs come from the listing title only. Listings whose title gives a CPU and GPU with a known
PassMark score plus RAM and storage size go to the dev set; the rest that are otherwise usable go to
a review file with a link, to be filled in by hand from the listing page.

Usage: python3 parse_ebay_pc_html.py [raw_dir] [out_csv] [review_csv]
Defaults: data_v2/ebay_pcs_sold -> data/dev_ebay/ebay_dev_pcs.csv, data/dev_ebay/ebay_dev_pcs_review.csv
"""
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import pandas as pd

from parse_ebay_html import card_tokens, money

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from build_train_val_v2 import norm_cpu, norm_gpu, norm_gpu_base  # noqa: E402

LOOKUP = Path(__file__).resolve().parent / "data" / "processed_v2" / "score_lookup.csv"
COLUMNS = ["PC_ID", "Link", "Title", "Sold_Date", "Condition", "Price_USD", "CPU", "CPU_Brand", "GPU", "GPU_Brand",
           "RAM_GB", "RAM_Type", "Storage_GB", "Storage_Type", "PassMark_CPU_Score", "PassMark_GPU_Score",
           "Shipping_USD", "Source_Search"]

# Listings that don't price one complete, working PC
EXCLUDE = re.compile(
    r"monitor|\blot\b|for parts|parts only|not working|\bbroken\b|\bas[- ]is\b|\bdefective\b|\bdead\b"
    r"|barebones?|\bno (gpu|graphics|video card|ram|memory|ssd|hdd|hard drive|storage|drive)"
    r"|without (gpu|graphics|ram|ssd|storage)|all[- ]in[- ]one|case only|chassis only|\blaptop\b"
    # Local-pickup-only sales go far below the shipped market price
    r"|local pick ?up",
    re.I,
)
RAM_SIZES = {4, 8, 12, 16, 24, 32, 48, 64, 96, 128}


def parse_cpu(t):
    if m := re.search(r"\bi([3579])[-\s]?(\d{4,5})([a-z]{0,2})\b", t):
        return f"i{m[1]}-{m[2]}{m[3].upper()}", "Intel"
    if m := re.search(r"\bultra\s?([579])\s?(\d{3})([a-z]?)\b", t):
        return f"Core Ultra {m[1]} {m[2]}{m[3].upper()}", "Intel"
    if m := re.search(r"\b(?:ryzen\s?|r)([3579])\s?-?\s?(\d{4})(x3d|xt|x|gt|ge|g|f)?\b", t):
        return f"Ryzen {m[1]} {m[2]}{(m[3] or '').upper()}", "AMD"
    return None, None


def parse_gpu(t):
    if m := re.search(r"\b(rtx|gtx)\s?-?(\d{3,4})\s?(ti\s?super|ti|super)?\b", t):
        suffix = {"ti": " Ti", "super": " Super"}.get(m[3], " Ti Super" if m[3] else "")
        return f"{m[1].upper()} {m[2]}{suffix}", "NVIDIA"
    if m := re.search(r"\brx\s?-?(\d{3,4})\s?(xtx|xt|gre)?\b", t):
        return f"RX {m[1]}{' ' + m[2].upper() if m[2] else ''}", "AMD"
    return None, None


def parse_ram(t):
    for m in re.finditer(r"(\d{1,3})\s?gb\s*(ddr[45])?\s*(ram|memory)?", t):
        if (m[2] or m[3]) and int(m[1]) in RAM_SIZES:
            return int(m[1])
    if (m := re.search(r"ddr[45]\s*(\d{1,3})\s?gb", t)) and int(m[1]) in RAM_SIZES:
        return int(m[1])
    return None


def parse_storage(t):
    """(GB, type) of the first SSD in the title, else the first HDD"""
    found = []
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s?(tb|gb)\s*(?:m\.?2\s*)?(nvme|m\.?2|pcie|ssd|sata|hdd|hard drive|storage)", t):
        gb = float(m[1]) * (1000 if m[2] == "tb" else 1)
        kind = m[3]
        if kind in ("hdd", "hard drive"):
            found.append((gb, "SATA HDD"))
        elif kind == "sata":
            found.append((gb, "SATA SSD"))
        elif kind in ("ssd", "storage"):
            found.append((gb, "SSD"))
        else:
            found.append((gb, "NVMe SSD"))
    ssd = [f for f in found if f[1] != "SATA HDD"]
    return (ssd or found or [(None, None)])[0]


def parse_card(card_html):
    toks = card_tokens(card_html)
    sold = next((i for i, t in enumerate(toks) if re.match(r"Sold\s+[A-Z][a-z]{2} \d", t)), None)
    if sold is None:
        return None, "ad slot"
    toks = toks[: toks.index("View similar active items")] if "View similar active items" in toks else toks
    title, condition = toks[sold + 1], toks[sold + 2]
    price_i = next(i for i in range(sold + 2, len(toks)) if toks[i].startswith("$"))
    rest = toks[price_i + 1:]
    if " to " in toks[price_i]:
        return None, "price range"
    if "Best offer accepted" in rest:
        return None, "best offer accepted (real price hidden)"
    if condition != "Pre-Owned":
        return None, "not pre-owned"
    if EXCLUDE.search(title):
        return None, "bundle/broken/incomplete"
    shipping = 0.0 if "Free delivery" in rest else next(
        (money(m[1]) for t in rest if (m := re.fullmatch(r"\+\$([\d,.]+) delivery", t))), None)
    t = title.lower()
    cpu, cpu_brand = parse_cpu(t)
    gpu, gpu_brand = parse_gpu(t)
    storage_gb, storage_type = parse_storage(t)
    ddr = re.search(r"\bddr([45])\b", t)
    return {
        "Title": title,
        "Sold_Date": datetime.strptime(toks[sold].split(None, 1)[1].strip(), "%b %d, %Y").date().isoformat(),
        "Condition": condition,
        "Price_USD": money(toks[price_i]),
        "CPU": cpu, "CPU_Brand": cpu_brand, "GPU": gpu, "GPU_Brand": gpu_brand,
        "RAM_GB": parse_ram(t), "RAM_Type": f"DDR{ddr[1]}" if ddr else None,
        "Storage_GB": storage_gb, "Storage_Type": storage_type,
        "Shipping_USD": shipping,
    }, None


def main(raw_dir="data_v2/ebay_pcs_sold", out_csv="data/dev_ebay/ebay_dev_pcs.csv",
         review_csv="data/dev_ebay/ebay_dev_pcs_review.csv"):
    lookup = pd.read_csv(LOOKUP)
    cpu_keys = set(lookup[lookup.part == "cpu"].norm_key)
    gpu_keys = set(lookup[lookup.part == "gpu"].norm_key) | set(lookup[lookup.part == "gpu"].base_key)

    rows, searches, dropped = {}, defaultdict(list), Counter()
    for path in sorted(Path(raw_dir).glob("*.html")):
        search = path.name.split(" in ")[0]
        page = path.read_text(encoding="utf-8", errors="replace")
        for chunk in re.split(r'<li[^>]*class="s-card', page)[1:]:
            listing_id = re.search(r"data-listingid=(\d+)", chunk)
            if listing_id is None:
                continue
            first_time = listing_id[1] not in searches
            searches[listing_id[1]].append(search)
            if not first_time:
                continue
            row, reason = parse_card(chunk)
            if row is None:
                dropped[reason] += 1
                continue
            rows[listing_id[1]] = {"PC_ID": listing_id[1], "Link": f"https://www.ebay.com/itm/{listing_id[1]}", **row}
    for listing_id, row in rows.items():
        # Every search a listing showed up in, so the generic-search subset can be told apart
        row["Source_Search"] = "; ".join(searches[listing_id])

    df = pd.DataFrame(list(rows.values())).reindex(columns=COLUMNS)
    known_cpu = df.CPU.notna() & df.CPU.astype(str).map(norm_cpu).isin(cpu_keys)
    known_gpu = df.GPU.notna() & (df.GPU.astype(str).map(norm_gpu).isin(gpu_keys)
                                  | df.GPU.astype(str).map(norm_gpu_base).isin(gpu_keys))
    complete = known_cpu & known_gpu & df.RAM_GB.notna() & df.Storage_GB.notna()
    review = df[~complete].assign(missing=lambda d: [
        ", ".join(c for c, ok in [("CPU", a), ("GPU", b), ("RAM", c_), ("storage", s)] if not ok)
        for a, b, c_, s in zip(known_cpu[~complete], known_gpu[~complete],
                                d.RAM_GB.notna(), d.Storage_GB.notna())])

    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    df[complete].to_csv(out_csv, index=False)
    review.to_csv(review_csv, index=False)

    print(f"{len(searches)} sold listings, {len(df)} usable after filters")
    for reason, n in dropped.most_common():
        print(f"  dropped {n:4d}  {reason}")
    print(f"wrote {complete.sum()} complete rows to {out_csv}")
    print(f"wrote {len(review)} rows needing specs from the listing page to {review_csv}")
    generic = df[complete].Source_Search.str.contains("Gaming PC")
    print(f"  of which {generic.sum()} came up in a generic gaming-PC search (the test set's searches)")


if __name__ == "__main__":
    main(*sys.argv[1:])
