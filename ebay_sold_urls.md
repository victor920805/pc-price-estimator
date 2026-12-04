# eBay sold-listing searches for missing models

Filters on every link: Sold, Used, US only, 240 per page, newest first. Save each page with Cmd+S (Webpage, HTML only) into `data/raw_html/<part>/`, one file per page. Click page 2, 3, … until results run out or sold dates go past ~90 days.

## Batch 1 (collected, in `data_v2/parts_new.csv`)

### GPU

| model_query | search |
|---|---|
| RTX 5070 12GB | [RTX 5070 -ti](https://www.ebay.com/sch/27386/i.html?_nkw=RTX+5070+-ti&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |
| RTX 5060 8GB | [RTX 5060 -ti](https://www.ebay.com/sch/27386/i.html?_nkw=RTX+5060+-ti&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |
| RX 9070 XT 16GB | [RX 9070 XT](https://www.ebay.com/sch/27386/i.html?_nkw=RX+9070+XT&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |
| RTX 4070 12GB | [RTX 4070 -ti -super](https://www.ebay.com/sch/27386/i.html?_nkw=RTX+4070+-ti+-super&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |
| RTX 5080 16GB | [RTX 5080](https://www.ebay.com/sch/27386/i.html?_nkw=RTX+5080&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |
| RTX 5070 Ti 16GB | [RTX 5070 Ti](https://www.ebay.com/sch/27386/i.html?_nkw=RTX+5070+Ti&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |
| RX 9060 XT 16GB | [RX 9060 XT 16GB](https://www.ebay.com/sch/27386/i.html?_nkw=RX+9060+XT+16GB&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |
| RTX 5060 Ti 8GB | [RTX 5060 Ti 8GB](https://www.ebay.com/sch/27386/i.html?_nkw=RTX+5060+Ti+8GB&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |

### CPU

| model_query | search |
|---|---|
| Ryzen 5 5500 | [Ryzen 5 5500 -5500GT](https://www.ebay.com/sch/164/i.html?_nkw=Ryzen+5+5500+-5500GT&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |
| Ryzen 7 7800X3D | [Ryzen 7 7800X3D](https://www.ebay.com/sch/164/i.html?_nkw=Ryzen+7+7800X3D&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |
| Ryzen 7 9800X3D | [Ryzen 7 9800X3D](https://www.ebay.com/sch/164/i.html?_nkw=Ryzen+7+9800X3D&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |
| Ryzen 5 7600X | [Ryzen 5 7600X -7600X3D](https://www.ebay.com/sch/164/i.html?_nkw=Ryzen+5+7600X+-7600X3D&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |
| Ryzen 5 9600X | [Ryzen 5 9600X](https://www.ebay.com/sch/164/i.html?_nkw=Ryzen+5+9600X&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |
| Ryzen 7 7700X | [Ryzen 7 7700X](https://www.ebay.com/sch/164/i.html?_nkw=Ryzen+7+7700X&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |
| Ryzen 7 3700X | [Ryzen 7 3700X](https://www.ebay.com/sch/164/i.html?_nkw=Ryzen+7+3700X&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |
| i5-14400F | [i5-14400F](https://www.ebay.com/sch/164/i.html?_nkw=i5-14400F&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |
| i7-14700K | [i7-14700K -14700KF](https://www.ebay.com/sch/164/i.html?_nkw=i7-14700K+-14700KF&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |

## Batch 2 (to collect, 2026-11-24)

Picked from the Jawa residual analysis: these models are missing from the eBay part data and
account for the most whole-PC pricing error. "Jawa PCs" = sold Jawa PCs using that part; "now" =
current mean signed error on those PCs (+ = we overprice). Do all P1 first; P2 if time allows.
The old Intel CPUs (i7-7700, i7-8700) extend the score range downward for Dell/HP-style prebuilts,
which should be common in the eBay test set.

Save pages into a fresh folder (e.g. `data/raw_html_batch2/<part>/`) and parse into a separate file,
so batch 1 isn't overwritten:

```bash
python3 parse_ebay_html.py data/raw_html_batch2 data_v2/parts_new2.csv
cd src && ../.venv/bin/python build_train_val_v2.py   # merges every data_v2/parts_new*.csv
```

### GPU

| model_query | priority | Jawa PCs | now | search |
|---|---|---|---|---|
| RTX 4070 Super 12GB | P1 | 27 | +18% | [RTX 4070 Super -ti](https://www.ebay.com/sch/27386/i.html?_nkw=RTX+4070+Super+-ti&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |
| RTX 4070 Ti 12GB | P1 | 26 | +15% | [RTX 4070 Ti -super](https://www.ebay.com/sch/27386/i.html?_nkw=RTX+4070+Ti+-super&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |
| RX 7800 XT 16GB | P1 | 25 | −9% | [RX 7800 XT](https://www.ebay.com/sch/27386/i.html?_nkw=RX+7800+XT&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |
| GTX 1080 8GB | P1 | 19 | +19% | [GTX 1080 -ti](https://www.ebay.com/sch/27386/i.html?_nkw=GTX+1080+-ti&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |
| GTX 1660 Ti 6GB | P1 | 26 | +8% | [GTX 1660 Ti](https://www.ebay.com/sch/27386/i.html?_nkw=GTX+1660+Ti&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |
| RTX 3070 Ti 8GB | P1 | 21 | +6% | [RTX 3070 Ti](https://www.ebay.com/sch/27386/i.html?_nkw=RTX+3070+Ti&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |
| RTX 2080 Super 8GB | P1 | 20 | +11% | [RTX 2080 Super](https://www.ebay.com/sch/27386/i.html?_nkw=RTX+2080+Super&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |
| GTX 1080 Ti 11GB | P1 | 14 | +17% | [GTX 1080 Ti](https://www.ebay.com/sch/27386/i.html?_nkw=GTX+1080+Ti&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |
| RTX 3080 Ti 12GB | P2 | 26 | −2% | [RTX 3080 Ti](https://www.ebay.com/sch/27386/i.html?_nkw=RTX+3080+Ti&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |
| RTX 4070 Ti Super 16GB | P2 | 13 | +18% | [RTX 4070 Ti Super](https://www.ebay.com/sch/27386/i.html?_nkw=RTX+4070+Ti+Super&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |
| RTX 4060 Ti 8GB | P2 | 24 | +5% | [RTX 4060 Ti 8GB](https://www.ebay.com/sch/27386/i.html?_nkw=RTX+4060+Ti+8GB&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |
| RX 7900 XTX 24GB | P2 | 18 | −9% | [RX 7900 XTX](https://www.ebay.com/sch/27386/i.html?_nkw=RX+7900+XTX&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |
| GTX 1650 4GB | P2 | 9 | +19% | [GTX 1650 -super](https://www.ebay.com/sch/27386/i.html?_nkw=GTX+1650+-super&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |
| RTX 4080 Super 16GB | P2 | 9 | +21% | [RTX 4080 Super](https://www.ebay.com/sch/27386/i.html?_nkw=RTX+4080+Super&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |
| RX 7600 8GB | P2 | 10 | −7% | [RX 7600 -xt](https://www.ebay.com/sch/27386/i.html?_nkw=RX+7600+-xt&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |

### CPU

| model_query | priority | Jawa PCs | now | search |
|---|---|---|---|---|
| Ryzen 5 2600 | P1 | 32 | +10% | [Ryzen 5 2600 -2600X](https://www.ebay.com/sch/164/i.html?_nkw=Ryzen+5+2600+-2600X&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |
| Ryzen 5 7500F | P1 | 19 | +19% | [Ryzen 5 7500F](https://www.ebay.com/sch/164/i.html?_nkw=Ryzen+5+7500F&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |
| Ryzen 7 9700X | P1 | 24 | −7% | [Ryzen 7 9700X](https://www.ebay.com/sch/164/i.html?_nkw=Ryzen+7+9700X&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |
| Ryzen 9 7900X | P1 | 23 | −7% | [Ryzen 9 7900X -7900X3D](https://www.ebay.com/sch/164/i.html?_nkw=Ryzen+9+7900X+-7900X3D&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |
| Ryzen 7 5700X3D | P1 | 12 | +11% | [Ryzen 7 5700X3D](https://www.ebay.com/sch/164/i.html?_nkw=Ryzen+7+5700X3D&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |
| Ryzen 7 7700 | P1 | 28 | +2% | [Ryzen 7 7700 -7700X](https://www.ebay.com/sch/164/i.html?_nkw=Ryzen+7+7700+-7700X&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |
| Ryzen 7 5800X3D | P2 | 14 | −10% | [Ryzen 7 5800X3D](https://www.ebay.com/sch/164/i.html?_nkw=Ryzen+7+5800X3D&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |
| Ryzen 9 5900X | P2 | 12 | +10% | [Ryzen 9 5900X -5900XT](https://www.ebay.com/sch/164/i.html?_nkw=Ryzen+9+5900X+-5900XT&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |
| Ryzen 5 4500 | P2 | 13 | +14% | [Ryzen 5 4500](https://www.ebay.com/sch/164/i.html?_nkw=Ryzen+5+4500&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |
| i7-7700 | P2 | 15 | +9% | [i7-7700 -7700K](https://www.ebay.com/sch/164/i.html?_nkw=i7-7700+-7700K&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |
| i7-8700 | P2 | 7 | +7% | [i7-8700 -8700K](https://www.ebay.com/sch/164/i.html?_nkw=i7-8700+-8700K&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |
| i5-12600KF | P2 | 11 | +9% | [i5-12600KF](https://www.ebay.com/sch/164/i.html?_nkw=i5-12600KF&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |
| i7-13700KF | P2 | 9 | +16% | [i7-13700KF](https://www.ebay.com/sch/164/i.html?_nkw=i7-13700KF&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |

## Whole PCs: eBay dev set (to collect, 2026-11-24)

About 50 used gaming PCs sold on eBay, to check whether the Jawa-trained models (stacked
models especially) still work on eBay prices, and to calibrate the prebuilt discount. Kept apart from
the test set by sale date:

- **Dev set**: sold **on or before 2026-11-24** (frozen; nothing newer gets added), saved to `data/dev_ebay/ebay_dev_pcs.csv`
- **Test set**: sold **2026-11-25 or later**, saved to `data/test_ebay/ebay_test_pcs.csv`, used once.
  Skip any listing whose `Link` is already in `ebay_dev_pcs.csv` or `ebay_dev_pcs_review.csv`

Use the same generic searches and skip rules for both, so the dev set looks like the test set. The
prebuilt-brand searches below are **dev set only** (to get enough prebuilts to calibrate on); the test
set uses the generic searches alone, keeping the market's natural mix.

### How to fill it in

1. Copy `data/test_ebay/ebay_test_pcs_TEMPLATE.csv` to `data/dev_ebay/ebay_dev_pcs.csv` and delete the example row.
2. Go down each search result page in order and enter every listing that qualifies. Don't hand-pick
   the "nice" ones, since that biases the set. The same PC can show up in several searches; check `Link` for duplicates.
3. `Price_USD` = the sold item price, **without shipping** (same as the eBay part data).
4. Fill in `Title` as listed. It's used to detect prebuilts (Dell/HP/Alienware…) and small form factor PCs.
5. Score it with `cd src && ../.venv/bin/python predict_new_pcs.py ../data/dev_ebay/ebay_dev_pcs.csv`.

**Skip** a listing if any of these is true:
- A struck-through price with "Best offer accepted" (the real price is hidden)
- For parts / not working / no GPU (integrated graphics only) / missing CPU, GPU, RAM or storage info in the title, specs or description
- Comes with a monitor, or several PCs in one listing (keyboard/mouse is fine)
- Multi-variation listing with a price range

### Searches (category: PC Desktops & All-In-Ones)

Generic searches, the main source (about 40 PCs):

| search |
|---|
| [gaming pc rtx](https://www.ebay.com/sch/179/i.html?_nkw=gaming+pc+rtx&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |
| [gaming pc radeon](https://www.ebay.com/sch/179/i.html?_nkw=gaming+pc+radeon&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |
| [gaming pc gtx](https://www.ebay.com/sch/179/i.html?_nkw=gaming+pc+gtx&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |

Extra generic searches, **test set only** (added 2026-12-03 because the 3 above gave only ~87 usable PCs
sold 11/25 or later):

| search |
|---|
| [gaming pc](https://www.ebay.com/sch/179/i.html?_nkw=gaming+pc&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |
| [gaming computer](https://www.ebay.com/sch/179/i.html?_nkw=gaming+computer&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |
| [gaming desktop](https://www.ebay.com/sch/179/i.html?_nkw=gaming+desktop&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |
| [custom gaming pc](https://www.ebay.com/sch/179/i.html?_nkw=custom+gaming+pc&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |

Prebuilt brands, only until the set has **at least 10 prebuilts** (Jawa has just 37, so this is the
part of the market we know least about):

| search |
|---|
| [alienware aurora](https://www.ebay.com/sch/179/i.html?_nkw=alienware+aurora&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |
| [hp omen desktop](https://www.ebay.com/sch/179/i.html?_nkw=hp+omen+desktop&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |
| [lenovo legion tower](https://www.ebay.com/sch/179/i.html?_nkw=lenovo+legion+tower&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |
| [dell xps desktop](https://www.ebay.com/sch/179/i.html?_nkw=dell+xps+desktop&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |
| [cyberpowerpc](https://www.ebay.com/sch/179/i.html?_nkw=cyberpowerpc&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |
| [ibuypower](https://www.ebay.com/sch/179/i.html?_nkw=ibuypower&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |
| [skytech](https://www.ebay.com/sch/179/i.html?_nkw=skytech&LH_Sold=1&LH_Complete=1&LH_ItemCondition=3000&LH_PrefLoc=1&_ipg=240&_sop=13) |
