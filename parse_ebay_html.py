"""Parses saved eBay sold-listing pages into rows matching data/parts_all.csv

Usage: python scripts/parse_ebay_html.py [raw_dir] [out_csv]
Defaults: data/raw_html -> data/parts_new.csv
"""
import csv
import html
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from statistics import median

COLUMNS = [
    "part", "model_query", "title", "sold_date", "condition", "price", "shipping",
    "total_price", "format", "bids", "brand", "is_oem", "has_box", "no_box", "tested",
    "lhr", "mentions_mining", "title_mismatch", "spec", "location", "capacity_gb",
    "interface", "pcie_gen", "health_pct", "form_factor", "total_gb", "sticks", "ddr",
    "speed_mhz", "cas_latency",
    # Marks a struck-through list price; the real accepted offer is lower and hidden
    "offer_accepted",
]

# Search text from the saved file name -> (part, model_query, title must match, title must not match)
MODELS = {
    "rtx 5070 -ti": ("gpu", "RTX 5070 12GB", r"5070", r"5070\s*-?ti"),
    "rtx 5060 -ti": ("gpu", "RTX 5060 8GB", r"5060", r"5060\s*-?ti"),
    "rx 9070 xt": ("gpu", "RX 9070 XT 16GB", r"9070\s*-?xt", r"\bgre\b"),
    "rtx 4070 -ti -super": ("gpu", "RTX 4070 12GB", r"4070", r"4070\s*-?(ti|super)"),
    "rtx 5080": ("gpu", "RTX 5080 16GB", r"5080", r"5080\s*-?(ti|super)"),
    "rtx 5070 ti": ("gpu", "RTX 5070 Ti 16GB", r"5070\s*-?ti", None),
    "rx 9060 xt 16gb": ("gpu", "RX 9060 XT 16GB", r"9060\s*-?xt", r"\b8\s?gb"),
    "rtx 5060 ti 8gb": ("gpu", "RTX 5060 Ti 8GB", r"5060\s*-?ti", r"\b16\s?gb"),
    "ryzen 5 5500 -5500gt": ("cpu", "Ryzen 5 5500", r"\b5500\b", None),
    "ryzen 7 7800x3d": ("cpu", "Ryzen 7 7800X3D", r"7800\s*x3d", None),
    "ryzen 7 9800x3d": ("cpu", "Ryzen 7 9800X3D", r"9800\s*x3d", None),
    "ryzen 5 7600x-7600x3d": ("cpu", "Ryzen 5 7600X", r"7600x\b", None),
    "ryzen 5 9600x": ("cpu", "Ryzen 5 9600X", r"9600x\b", None),
    "ryzen 7 7700x": ("cpu", "Ryzen 7 7700X", r"7700x\b", None),
    "ryzen 7 3700x": ("cpu", "Ryzen 7 3700X", r"3700x\b", None),
    "i5-14400f": ("cpu", "i5-14400F", r"14400f\b", None),
    "i7-14700k -14700kf": ("cpu", "i7-14700K", r"14700k\b", None),
    # Batch 2
    "rtx 4070 super -ti": ("gpu", "RTX 4070 Super 12GB", r"4070\s*-?super", r"4070\s*-?ti"),
    "rtx 4070 ti -super": ("gpu", "RTX 4070 Ti 12GB", r"4070\s*-?ti", r"super"),
    "rtx 4070 ti super": ("gpu", "RTX 4070 Ti Super 16GB", r"4070\s*-?ti\s*-?super", None),
    "rx 7800 xt": ("gpu", "RX 7800 XT 16GB", r"7800\s*-?xt", None),
    "gtx 1080 -ti": ("gpu", "GTX 1080 8GB", r"1080\b", r"1080\s*-?ti"),
    "gtx 1080 ti": ("gpu", "GTX 1080 Ti 11GB", r"1080\s*-?ti", None),
    "gtx 1660 ti": ("gpu", "GTX 1660 Ti 6GB", r"1660\s*-?ti", None),
    "rtx 3070 ti": ("gpu", "RTX 3070 Ti 8GB", r"3070\s*-?ti", None),
    "rtx 2080 super": ("gpu", "RTX 2080 Super 8GB", r"2080\s*-?super", None),
    "rtx 3080 ti": ("gpu", "RTX 3080 Ti 12GB", r"3080\s*-?ti", None),
    "rtx 4060 ti 8gb": ("gpu", "RTX 4060 Ti 8GB", r"4060\s*-?ti", r"\b16\s?gb"),
    "rx 7900 xtx": ("gpu", "RX 7900 XTX 24GB", r"7900\s*-?xtx", None),
    "gtx 1650 -super": ("gpu", "GTX 1650 4GB", r"1650\b", r"super"),
    "rtx 4080 super": ("gpu", "RTX 4080 Super 16GB", r"4080\s*-?super", None),
    "rx 7600 -xt": ("gpu", "RX 7600 8GB", r"7600\b", r"7600\s*-?xt"),
    "ryzen 5 2600 -2600x": ("cpu", "Ryzen 5 2600", r"\b2600\b", None),
    "ryzen 5 7500f": ("cpu", "Ryzen 5 7500F", r"7500f\b", None),
    "ryzen 7 9700x": ("cpu", "Ryzen 7 9700X", r"9700x\b", None),
    "ryzen 9 7900x -7900x3d": ("cpu", "Ryzen 9 7900X", r"7900x\b", None),
    "ryzen 7 5700x3d": ("cpu", "Ryzen 7 5700X3D", r"5700\s*x3d", None),
    "ryzen 7 7700 -7700x": ("cpu", "Ryzen 7 7700", r"\b7700\b", r"\bi7"),
    "ryzen 7 5800x3d": ("cpu", "Ryzen 7 5800X3D", r"5800\s*x3d", None),
    "ryzen 9 5900x -5900xt": ("cpu", "Ryzen 9 5900X", r"5900x\b", None),
    "ryzen 5 4500": ("cpu", "Ryzen 5 4500", r"\b4500\b", None),
    "i7-7700 -7700k": ("cpu", "i7-7700", r"i7[- ]?7700\b", None),
    "i7-8700 -8700k": ("cpu", "i7-8700", r"i7[- ]?8700\b", None),
    "i5-12600kf": ("cpu", "i5-12600KF", r"12600kf\b", None),
    "i7-13700kf": ("cpu", "i7-13700KF", r"13700kf\b", None),
}

# Bundles, whole systems, accessories and broken items, which don't price a working part
NOT_A_PART = re.compile(
    r"motherboard|\bmobo\b|\bcombo\b|\bbundle\b|\blot\b|for parts|parts only|parts\s*/\s*repair"
    r"|card parts|not working|\bbroken\b|\bas[- ]is\b|\bdefective\b|\bdead\b|\bfaulty\b|bent pin"
    r"|missing pin|box only|empty box|water ?block|\bshroud\b|\blaptop\b|gaming pc|desktop pc"
    r"|prebuilt|desktop computer|atx tower|pc case|/ram/|\bssd\b|\d\s?tb\b|\b[abxz]\d{3}e?\b"
    r"|cooler only|fan air cooler$",
    re.I,
)
# Mentions of the other part type, which mark a CPU+GPU or CPU+RAM bundle
OTHER_PART = {
    "cpu": re.compile(r"\b(rtx|gtx|radeon|rx)\s?\d{3,4}|\bddr[45]\b", re.I),
    "gpu": re.compile(r"\bryzen\b|\bcore i[3579]\b|\bi[579]-\d{4,5}|\bddr[45]\b", re.I),
}
# Fraction of a model's median total price below which a sale is treated as bogus
LOW_PRICE_RATIO = 0.5
OEM_GPU_BRANDS ={"DELL", "HP", "LENOVO", "ACER", "ALIENWARE"}
GPU_BRANDS = ["ASUS", "MSI", "GIGABYTE", "EVGA", "ZOTAC", "PNY", "XFX", "SAPPHIRE", "POWERCOLOR",
              "ASROCK", "GALAX", "INNO3D", "PALIT", "GAINWARD", "COLORFUL", "YESTON", "ACER",
              "DELL", "HP", "LENOVO", "NVIDIA", "AMD"]
CONDITIONS = {"Pre-Owned", "Brand New", "Open Box", "Refurbished", "Parts Only",
              "Certified - Refurbished", "Excellent - Refurbished", "Very Good - Refurbished",
              "Good - Refurbished", "Seller refurbished"}


def card_tokens(card_html):
    card_html = re.sub(r"<(script|style|svg)[\s\S]*?</\1>", "", card_html)
    card_html = re.sub(r"<span class=clipped>[^<]*", "", card_html)
    parts = (html.unescape(t).strip() for t in re.split(r"<[^>]*>", card_html))
    return [p for p in parts if p]


def money(text):
    return float(text.replace("$", "").replace(",", ""))


def flag(pattern, text):
    return int(bool(re.search(pattern, text, re.I)))


def parse_card(card_html, part):
    toks = card_tokens(card_html)
    sold = next((i for i, t in enumerate(toks) if re.match(r"Sold\s+[A-Z][a-z]{2} \d", t)), None)
    if sold is None:
        return None  # ad slot, not a sold listing
    toks = toks[: toks.index("View similar active items")] if "View similar active items" in toks else toks
    title = toks[sold + 1]
    cond_i = next(i for i in range(sold + 2, len(toks)) if toks[i] in CONDITIONS)
    price_i = next(i for i in range(cond_i, len(toks)) if toks[i].startswith("$"))
    if " to " in toks[price_i]:
        return None  # multi-variation listing with a price range
    rest = toks[price_i + 1:]
    spec = " ".join(toks[sold + 2: cond_i])
    price = money(toks[price_i])

    bids = next((int(m.group(1)) for t in rest if (m := re.fullmatch(r"(\d+) bids?", t))), "")
    if bids != "":
        fmt = "auction"
    elif any("best offer" in t.lower() for t in rest):
        fmt = "best_offer"
    else:
        fmt = "buy_it_now"
    shipping = ""
    for t in rest:
        if t == "Free delivery":
            shipping = 0.0
        elif m := re.fullmatch(r"\+\$([\d,.]+) delivery", t):
            shipping = money(m.group(1))
    location = next((t.removeprefix("Located in ") for t in rest if t.startswith("Located in ")), "")

    if part == "gpu":
        brand = spec.split("·")[0].strip().upper() if "·" in spec else next(
            (b for b in GPU_BRANDS if re.search(rf"\b{b}\b", title, re.I)), "")
        is_oem = int(brand in OEM_GPU_BRANDS or flag(r"\boem\b", title))
    else:
        brand = "INTEL" if re.search(r"\bi[3579]-|intel", title, re.I) else "AMD"
        is_oem = flag(r"\boem\b|\btray\b", title)
    no_box = flag(r"\bno (original |retail )?box\b|without (the )?box|card only", title)

    return {
        "part": part,
        "title": title,
        "sold_date": datetime.strptime(toks[sold].split(None, 1)[1].strip(), "%b %d, %Y").date().isoformat(),
        "condition": toks[cond_i],
        "price": price,
        "shipping": shipping,
        "total_price": round(price + (shipping or 0.0), 2),
        "format": fmt,
        "bids": bids,
        "brand": brand,
        "is_oem": is_oem,
        "has_box": int(not no_box and flag(r"\b(w/|with)( the)?( original| retail)? box\b|\bboxed\b|\bin box\b|original box", title)),
        "no_box": no_box,
        "tested": int(flag(r"\btested\b", title) and not flag(r"untested|not tested", title)),
        "lhr": flag(r"\blhr\b", title),
        "mentions_mining": flag(r"\bmin(ing|ed)\b", title),
        "title_mismatch": 0,
        "spec": spec,
        "location": location,
        "offer_accepted": int("strikethrough" in card_html and "Best offer accepted" in toks),
    }


def main(raw_dir="data/raw_html", out_csv="data/parts_new.csv"):
    rows, seen, dropped = [], set(), Counter()
    for path in sorted(Path(raw_dir).glob("*/*.html")):
        key = re.sub(r"\s*\(\d+\)$", "", path.name.split(" in ")[0]).lower()
        part, model_query, must, must_not = MODELS[key]
        page = path.read_text(encoding="utf-8", errors="replace")
        for chunk in re.split(r'<li[^>]*class="s-card', page)[1:]:
            listing_id = re.search(r"data-listingid=(\d+)", chunk)
            row = parse_card(chunk, part)
            if row is None or listing_id.group(1) in seen:
                continue
            seen.add(listing_id.group(1))
            title = row["title"]
            if not re.search(must, title, re.I) or (must_not and re.search(must_not, title, re.I)):
                dropped[(model_query, "wrong model")] += 1
            elif NOT_A_PART.search(title) or OTHER_PART[part].search(title):
                dropped[(model_query, "bundle/broken/accessory")] += 1
            elif row["condition"] != "Pre-Owned":
                dropped[(model_query, "not pre-owned")] += 1
            else:
                rows.append({**dict.fromkeys(COLUMNS, ""), **row, "model_query": model_query})

    # Drops scam-like or cancelled sales priced far under the model's going rate
    by_model = defaultdict(list)
    for r in rows:
        by_model[r["model_query"]].append(r["total_price"])
    floor = {m: LOW_PRICE_RATIO * median(prices) for m, prices in by_model.items()}
    for r in rows:
        if r["total_price"] < floor[r["model_query"]]:
            dropped[(r["model_query"], "suspiciously low price")] += 1
    rows = [r for r in rows if r["total_price"] >= floor[r["model_query"]]]

    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    kept = Counter(r["model_query"] for r in rows)
    print(f"wrote {len(rows)} rows to {out_csv}")
    for model in sorted(kept):
        reasons = ", ".join(f"{reason} {n}" for (m, reason), n in sorted(dropped.items()) if m == model)
        print(f"  {model:18s} kept {kept[model]:4d}   dropped: {reasons or '-'}")


if __name__ == "__main__":
    main(*sys.argv[1:])
