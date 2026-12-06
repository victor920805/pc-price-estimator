# Used Gaming PC Price Estimator

CS 441 final project: predict a fair used-market price for a desktop gaming PC
from its component specs, by estimating each of the 4 main components
(GPU, CPU, RAM, Storage) separately and summing them, plus a learned constant
for everything else (motherboard, case, cooling, PSU).

See `PLAN.md` for the full build plan, open risks, and rationale.

**Web app:** https://victor920805.github.io/pc-price-estimator/ -- enter a PC's CPU, GPU, RAM and storage to get a
suggested used price from the final eBay-calibrated model. It's a static page in `docs/` (GitHub Pages); its
numbers come from `docs/model.json`, written by `src/export_web_model.py`, and match `predict_new_pcs.py`'s
`pred_ebay_pooled` exactly on the 109-PC test set.

## Folder contents

```
data/                    - original eBay part data (v1) + original Jawa.gg whole-PC data
  parts_all.csv             eBay sold listings: CPU/GPU/RAM/SSD (15/15/5/7 models)
  jawa_train.csv            Jawa.gg whole-PC listings (train split) -- superseded by data_v2
  jawa_val.csv               "   "   "   "   "   "   "   (val split)   -- superseded by data_v2

data_v2/                 - expanded eBay data + real PassMark scores (current version)
  parts_new.csv              eBay sold listings: 9 more CPU / 8 more GPU models (no overlap with parts_all.csv)
  jawa_train_passmark.csv    same whole-PC listings as data/jawa_train.csv, but with real
                             PassMark_CPU_Score / PassMark_GPU_Score columns instead of Jawa's
                             own internal score
  jawa_val_passmark.csv      same, val split

data/test_ebay/          - official eBay test set goes here (PCs sold 2026-11-25 or later; not collected yet)
  ebay_test_pcs_TEMPLATE.csv  column template (1 example row -- delete it) incl. the required Sold_Date

data/processed_v2/       - cleaned, feature-engineered train/val splits (built by src/build_train_val_v2.py)
  {cpu,gpu,ram,ssd}_train.csv / _val.csv
  score_lookup.csv           model name -> PassMark score lookup table used to build the `score` feature

src/
  build_train_val.py        v1 pipeline (merges nothing, uses Jawa's own score) -- kept for reference
  build_train_val_v2.py     current pipeline: merges parts_all.csv + parts_new.csv, joins real
                             PassMark scores, splits train/val BY MODEL (not randomly) so validation
                             tests generalization to models never seen in training
  train_models.py           trains baseline / Ridge / gradient-boosting models per part, evaluates
                             MAPE/RMSE on the held-out-model validation set
  stats_utils.py            paired significance tests (Wilcoxon signed-rank + paired t-test)
  estimate_whole_pc.py       sums the 4 best per-part models into a whole-PC price estimate, learns
                             the secondary-parts constant (global and per-condition), and evaluates
                             against real Jawa sale prices
  direct_whole_pc.py        bonus: direct whole-PC models (Ridge / gradient boosting / hybrid) trained
                             on Jawa, compared against the parts-sum method
  predict_new_pcs.py        entry point for pricing new PCs (the December eBay test set): fills PassMark
                             scores, maps eBay condition wording, outputs all methods, scores them if
                             Price_USD is present

results/
  part_model_eval.csv       MAPE/RMSE per part per model (baseline / Ridge / gradient boosting)
  significance_tests.csv    paired tests: Ridge / boosting vs baseline, Ridge vs boosting, per part
  secondary_constants.csv   learned secondary-parts constant per condition bucket (+ global)
  whole_pc_summary.csv      whole-PC MAPE/RMSE: global vs per-condition constant
  whole_pc_eval.csv         per-PC predictions and error on the Jawa validation set
  direct_vs_parts_sum.csv   bonus comparison: direct / hybrid whole-PC models vs parts sum
  calculator_compare/       our model vs two online PC value calculators on the test set (own README)

PLAN.md                  - full build plan and rationale (in Chinese)
README.md                - this file
```

## How to reproduce

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cd src
../.venv/bin/python build_train_val_v2.py   # builds data/processed_v2/*
../.venv/bin/python train_models.py         # per-part models + significance tests -> results/part_model_eval.csv, significance_tests.csv
../.venv/bin/python estimate_whole_pc.py    # whole-PC estimate + evaluation -> results/whole_pc_*.csv, secondary_constants.csv
../.venv/bin/python direct_whole_pc.py      # bonus direct-model comparison -> results/direct_vs_parts_sum.csv
../.venv/bin/python cv_eval.py              # grouped CV, parts + whole PC -> results/cv_part_models.csv, cv_whole_pc.csv
python3 ../parse_ebay_pc_html.py ../data_v2/ebay_pcs_sold ../data/dev_ebay/ebay_dev_pcs.csv ../data/dev_ebay/ebay_dev_pcs_review.csv
../.venv/bin/python ebay_model.py           # eBay-calibrated model, CV on the eBay dev set -> results/ebay_dev_eval.csv
# Price the official eBay test set (PCs sold 2026-11-25 or later)
../.venv/bin/python predict_new_pcs.py ../data/test_ebay/ebay_test_pcs.csv   # -> results/test_predictions.csv
../.venv/bin/python export_web_model.py   # final model -> docs/model.json for the web app
```

Requires: pandas, numpy, scikit-learn, scipy (pinned in `requirements.txt`). On macOS with numpy 2.0,
sklearn's Ridge prints harmless `RuntimeWarning: ... encountered in matmul` lines (a known
numpy/Accelerate false alarm; results are unaffected) -- add `-W ignore` to silence them. (No xgboost on this machine -- the "gradient boosting"
model uses sklearn's `HistGradientBoostingRegressor` instead; swap it in later if needed.)

## Data sources

- **eBay sold listings** (`data/parts_all.csv` + `data_v2/parts_new.csv`): used, US-only, actually
  **sold** (not asking-price) listings for individual GPU/CPU/RAM/SSD parts, scraped from eBay's
  sold-listing history. Combined: 24 CPU models, 23 GPU models, 5 RAM models, 7 SSD models,
  32,823 rows total.
- **Jawa.gg whole-PC listings** (`data_v2/jawa_train_passmark.csv` / `jawa_val_passmark.csv`):
  pre-built desktop listings with full specs. Used for two things:
  1. A model-name -> PassMark score lookup table (see "PassMark score feature" below).
  2. End-to-end validation of the whole-PC pipeline, filtered to `Status == 'sold'` only (`available`
     rows are seller asking prices, not real transactions, so they're excluded).
- **Official eBay test set** (per the project proposal): ~100 real sold whole-PC listings, to be
  sold **2026-11-25 or later** (after every date in our training data), collected once the model is
  frozen. Collected 2026-12-03 and scored once -- see "Final eBay test set" below.

## The coverage-gap problem, and the fix

The original eBay data only covered 15 CPU / 15 GPU models, but real PCs use far more (the Jawa
data alone has 184 distinct CPUs and 99 distinct GPUs). Training on model name alone (one-hot)
would mean the model can't price anything outside those 15/15 models -- exactly the failure mode
the course reviewer flagged in the proposal feedback.

**Fix: train on a PassMark performance score instead of (or in addition to) model name.**
`PassMark_CPU_Score` / `PassMark_GPU_Score` are real, public PassMark benchmark scores (not Jawa's
undocumented internal score, which was used only as a placeholder early on and has since been
replaced everywhere). Since PassMark covers virtually every CPU/GPU ever released, a model trained
on score should generalize to parts it never saw a specific listing for.

`parts_new.csv` added 9 more CPU models and 8 more GPU models (zero overlap with the original 15/15),
all of which matched a PassMark score cleanly, further shrinking the coverage gap.

## Train/val split strategy

Validation is split **by model, not randomly by row** -- a handful of models are held out of
training entirely, so the validation score measures generalization to a model the training data
never saw at all (not just a new listing of a model it already knows). This directly tests whether
the score-based feature actually works as a substitute for memorizing model names.

## Per-part model results (`results/part_model_eval.csv`)

MAPE on the held-out-model validation set:

| Part | Baseline (median lookup) | Ridge regression | Gradient boosting | **Best** |
|------|---------------------------|-------------------|---------------------|----------|
| CPU  | 34.55% | **17.51%** | 25.81% | Ridge |
| GPU  | 63.80% | **19.83%** | 29.39% | Ridge |
| RAM  | 31.98% | **21.01%** | 31.37% | Ridge |
| SSD  | 66.59% | **14.23%** | 27.12% | Ridge |

The baseline (median price per model) fails badly on every part, by construction: it has no way to
price a model it never saw, so it falls back to the overall median. This is the direct, measurable
version of the generalization problem the reviewer raised -- and the gap between baseline and
Ridge/boosting is the evidence that the score-based features actually solve it.

**GPU-specific tuning**: GPU started at 36.85% MAPE (gradient boosting) and was improved to 19.83%
(Ridge) by: (1) fitting Ridge on log(price) instead of raw price -- GPU price scales more
multiplicatively with performance tier than CPU/RAM/SSD do, where log-price actually made things
worse; (2) adding a `format` feature (auction / best_offer / buy_it_now); (3) tuning the gradient
boosting hyperparameters via GroupKFold cross-validation (grouped by model, so each fold tests on
models unseen by that fold -- the same generalization test as the held-out val split, used here to
avoid picking hyperparameters that just happen to flatter the one held-out val set). A `brand`
(AIB vendor) feature was also tried but overfits -- it has 100-240 distinct values against only
1.5k-12k rows per part -- so it was left out.

### Paired significance tests (`results/significance_tests.csv`)

Every model is scored on the same validation rows, so each comparison is a paired test on per-row
absolute percentage error (one-sided Wilcoxon signed-rank as the main test, since APE is skewed;
paired t-test alongside):

| Part | Ridge vs baseline | Boosting vs baseline | Ridge vs boosting |
|------|-------------------|----------------------|-------------------|
| CPU  | -17.0 pts, p < 1e-100 | -8.7 pts, p < 1e-100 | Ridge better, p < 1e-100 |
| GPU  | -44.0 pts, p < 1e-200 | -34.4 pts, p < 1e-150 | Ridge better, p < 1e-200 |
| RAM  | -11.0 pts, p = 3e-13 | -0.6 pts, Wilcoxon p = 0.015 / t-test p = 0.38 | Ridge better, p < 1e-20 |
| SSD  | -52.4 pts, p ≈ 0 | -39.5 pts, p ≈ 0 | Ridge better, p < 1e-200 |

Ridge beats the baseline significantly on every part. Boosting beats it everywhere except RAM, where
the gain is tiny and not robust (the t-test isn't significant). **Caveat**: listings of the same model
aren't independent, so row-level p-values are optimistic. The file also counts how many held-out models
each method wins on (Ridge beats baseline on 4/5 CPU models and 4/5 GPU models). RAM and SSD have only
1 held-out model each, so model-level evidence there is thin.

## Whole-PC estimate (`results/whole_pc_eval.csv`)

Pipeline: predict GPU/CPU/RAM/SSD price separately (best model per part, trained on all available
eBay data; hard drives are priced at $0, since the storage model only knows SSDs), sum them, add a learned constant for secondary parts (motherboard/case/cooling/PSU),
then compare against real Jawa sold prices.

Secondary-parts constant = median(actual sold price - sum of 4 part predictions) on Jawa **train**
(sold only). Two versions:

| Constant | Values | Jawa val MAPE | RMSE |
|----------|--------|---------------|------|
| Global (original) | $282.49 for every PC | 13.50% | $271.31 |
| **Per condition (current default)** | bnib $300 / bnob $288 / used $286 / used-good $225; others (e.g. refurbished, <30 rows) fall back to global | **13.30%** | **$268.40** |

The per-condition version mainly fixes `used-good` PCs (val MAPE 15.2% → 12.4%), which the global
constant over-priced. Overall the gain is small and **not statistically significant** (paired Wilcoxon
p = 0.31, t-test p = 0.13). It's kept as the default because it fixes a known bias and doesn't hurt
the other buckets meaningfully (bnib 16.0% → 16.3%, the rest roughly unchanged).

This meets the proposal's "within ~20% is useful" target **on Jawa only**. On real eBay sales it
doesn't transfer: see "eBay dev set" below.

## Bonus: direct whole-PC model vs parts sum (`results/direct_vs_parts_sum.csv`)

Per the reviewer's suggestion, `direct_whole_pc.py` trains models that predict the whole-PC price
straight from whole-PC specs (log CPU/GPU PassMark, log RAM/storage GB, DDR gen, storage interface,
condition, CPU/GPU brand; log-price target). They're trained on Jawa train (sold), with hyperparameters
picked by 5-fold CV on train only, and evaluated on the same 292 Jawa val PCs (so the test is paired):

| Method | Jawa val MAPE | RMSE | vs parts sum (paired Wilcoxon) |
|--------|---------------|------|--------------------------------|
| Parts sum + per-condition constant | 13.30% | $268 | -- |
| Direct Ridge | 12.72% | $282 | -0.6 pts, p = 0.19 (n.s.) |
| Hybrid (Ridge on log parts sum + specs) | 12.45% | $267 | -0.9 pts, p = 0.04 |
| **Direct gradient boosting** | **10.46%** | **$200** | -2.8 pts, p = 1e-4 |

On Jawa data, the direct boosting model is clearly the most accurate. **But this comparison favors
the direct models**: they're trained and tested on Jawa.gg prices (the same market), while the parts-sum
method learns part prices from eBay and takes only one constant per condition from Jawa. The official
test set is eBay whole-PC sales, a different market from Jawa. So the real question, which model
transfers better to eBay, can only be answered on eBay data (next section). Also, the Jawa train/val split
is random by PC, so 99% of val GPU models are in train; split by GPU model instead (`cv_eval.py`), direct
boosting drops from 10.4% to 13.3% MAPE and its lead over parts sum shrinks to ~0.9 pts.

## eBay dev set and the eBay-calibrated model (`results/ebay_dev_eval.csv`)

`parse_ebay_pc_html.py` turns saved eBay sold whole-PC search pages (`data_v2/ebay_pcs_sold/`, searches
listed in `ebay_sold_urls.md`) into `data/dev_ebay/ebay_dev_pcs.csv`: 310 used PCs sold up to 2026-11-24
whose title gives CPU, GPU, RAM and storage (101 of them from the generic "gaming pc" searches the
test set will use; the rest from prebuilt-brand searches). Listings it can't fully parse go to
`ebay_dev_pcs_review.csv` with a link, for filling in by hand. The test set stays separate
(sold 2026-11-25 or later, so no PC overlaps the dev set or the part data, which ends 2026-11-22).

**The Jawa-calibrated pipeline overprices eBay PCs badly**: median +29%, 42% MAPE. eBay PCs, prebuilts
especially, sell for much less than the same parts would on Jawa, and the flat ~$285 secondary-parts
constant is more than a cheap old PC sells for in total.

`ebay_model.py` fixes this: Ridge on log(price) over the four log part estimates (grouped-CV-best part
models) plus prebuilt / HDD flags, trained on Jawa and eBay dev PCs together with a market flag and a
market x log(parts sum) term, so Jawa supplies how parts combine and eBay sets the price level and slope.
5-fold CV on the eBay dev set, grouped by GPU model:

| Method | eBay MAPE | median APE | within 20% | generic-search PCs MAPE |
|--------|-----------|------------|------------|--------------------------|
| Parts sum + Jawa constant | 42.3% | 29.7% | 32% | 50.6% |
| **eBay-calibrated pooled Ridge** | **20.0%** | **14.2%** | **62%** | **23.1%** |

(paired Wilcoxon p ≈ 0). Its errors have no systematic lean by price tier (median signed error within
±2% in every price quintile) or by prebuilt vs custom. `predict_new_pcs.py` outputs it as `pred_ebay_pooled`,
trained on Jawa plus every dev PC not in the input file.

## Final eBay test set (`results/test_predictions_summary.csv`)

`data/test_ebay/ebay_test_pcs.csv`: **109 used US gaming PCs sold on eBay 2026-11-25 to 2026-12-03**, after
every date in the training data, none of them in the dev set. Sources: the 3 generic searches in
`ebay_sold_urls.md` plus "gaming pc", "gaming computer", "gaming desktop" and "custom gaming pc" (raw pages in
`data_v2/ebay_pcs_test*/`). Same skip rules as the dev set. 73 PCs have full specs in the title; for 36 the
missing specs were read from the listing's item specifics or title (`filled_from_listing` says which).
Listings that still lacked specs are in `ebay_test_pcs_review.csv`. Scored once with `predict_new_pcs.py`:

| Method | MAPE | Median APE | Within 20% | Median bias |
|---|---|---|---|---|
| **eBay-calibrated pooled Ridge** | **19.8%** | 14.5% | 66% | -10% |
| Direct gradient boosting (Jawa) | 27.3% | 19.1% | 55% | +17% |
| Hybrid (Ridge on parts sum + specs) | 27.8% | 19.3% | 51% | +15% |
| Direct Ridge (Jawa) | 28.4% | 20.1% | 50% | +15% |
| Parts sum + per-condition constant | 32.1% | 22.8% | 42% | +21% |

The eBay-calibrated model holds its dev-set score (19.5% -> 19.8%) and beats the next best method by 7.5
points (paired Wilcoxon p = 0.0006). It scores about the same on title-complete PCs (19.5%) and on PCs with
specs filled from the listing (20.4%). Unlike on the dev set (median bias +1%), it now underprices the typical
PC by about 10%, so prices may have risen since the training data or the test mix differs.

### Test set with full specs (`results/test_predictions_complete_summary.csv`)

`data/test_ebay/ebay_test_pcs_complete.csv`: **127 PCs sold 2026-11-25 to 2026-12-03 with every spec known, RAM
type included**, rebuilt from all 7 searches (`data_v2/ebay_pcs_test4/`) with missing specs read from each
listing's item specifics. Sellers state the RAM type for only 44 of them (eBay's item specifics almost never
do), so for 83 it comes from the CPU's socket (`ram_type_source`): AM4 and Intel 6th-11th gen take DDR4, AM5
and Core Ultra take DDR5. That rule matched all 44 seller-stated types; Intel 12th-14th gen PCs without a
stated type are left out, since their boards come in both.

| Method | MAPE | Median APE | Within 20% | Within 10% |
|---|---|---|---|---|
| **eBay-calibrated pooled Ridge** | **19.0%** (95% bootstrap CI 15.8-22.3%) | 13.6% | 68% | 34% |
| Direct gradient boosting (Jawa) | 29.0% | 19.2% | 52% | 26% |
| Direct Ridge (Jawa) | 29.7% | 22.6% | 45% | 28% |
| Hybrid (Ridge on parts sum + specs) | 29.9% | 21.4% | 48% | 25% |
| Parts sum + per-condition constant | 34.6% | 24.2% | 40% | 20% |

The eBay-calibrated model beats the next best by 10.1 points (paired Wilcoxon p = 3e-6), and scores about the
same with seller-stated (17.8%) and socket-derived (19.5%) RAM types. Knowing the RAM type helps: on the 65
PCs that had no RAM type in the 109-PC test, its error drops from 20.5% to 19.2%.

## Comparison with online PC value calculators (`results/calculator_compare/`)

On the same 127 test PCs, our model's 19.0% MAPE beats both free calculators people would otherwise use:
**EveryCalculators** (used-desktop calculator) **27.5%** and **PC Game Check** (PC Value Calculator) **46.9%**.
Both are significantly worse (paired bootstrap, 95% intervals of their MAPE minus ours: +5.4 to +11.3 and
+22.7 to +32.6 points). Both sites are fixed depreciation formulas run in the browser, with no market data;
we reproduced them in Python and checked the reproduction against the live sites on all 381 runs. PC Game Check
underprices by 44% on average, and only 7% of PCs sold within its claimed ±15%. Method, assumptions and
per-price-band results: `results/calculator_compare/README.md`.

## Known limitations / open issues

1. ~~PC condition is ignored~~ **Addressed**: the secondary-parts constant is now learned per Jawa condition
   bucket (see above). Part-level `condition` is still hardcoded to `"Pre-Owned"` (the eBay part data has no
   other value), so condition only enters through that constant. The gain is small and not significant.
   For the eBay test set, eBay condition wording (New / Open box / Used / Seller refurbished) is mapped
   onto the Jawa buckets in `predict_new_pcs.py`.
2. **The PassMark lookup only covers CPUs/GPUs seen in Jawa**, so older parts common in eBay prebuilts
   (i7-6700, i7-4770, GTX 960, ...) have no score. Their eBay part rows (e.g. 20 `i5-6500` rows) are
   dropped from training, and whole PCs with them can't be priced well until their scores are added.
3. **Jawa whole-PC data has no sale date column**, so `days_before_ref` (how recently a part sold,
   which matters a lot given how fast GPU/RAM prices move -- flagged explicitly in the proposal
   feedback) can't be computed for it and is hardcoded to 0 (i.e., "as recent as our newest eBay
   data") when evaluating against Jawa. This is a real blind spot in the Jawa-based evaluation above.
   **Action item for the team**: when collecting the official ~100-PC eBay test set (sold 2026-11-25 or later),
   record the sale date for each listing (`Sold_Date` column in `data/test_ebay/ebay_test_pcs_TEMPLATE.csv`,
   which `predict_new_pcs.py` uses). Sales newer than our newest eBay part data are clipped to 0 days,
   since the model can't extrapolate price trends into the future.
4. No PC_ID overlap was found between the Jawa train/val splits (checked directly), so there's no
   data leakage there.
