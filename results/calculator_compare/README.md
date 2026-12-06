# Our model vs online PC value calculators

On the same 127 held-out eBay test PCs (`results/test_predictions_complete.csv`, sold 2026-11-25 to
2026-12-03), our eBay-calibrated model has **19.0% MAPE**, against **27.5%** for EveryCalculators' used-desktop
calculator and **46.9%** for PC Game Check's PC Value Calculator. Both calculators are significantly worse
(paired bootstrap over PCs, 2,000 resamples: the 95% interval of their MAPE minus ours excludes 0).

| Estimator | MAE (USD) | MAPE | Median APE | Mean bias | Within ±15% | Spearman | MAPE minus ours, 95% CI |
|---|---|---|---|---|---|---|---|
| **Our model** (reported test predictions) | **211** | **19.0%** | **13.6%** | -2.6% | **54%** | **0.87** | -- |
| EveryCalculators (original price estimated, condition "Good") | 346 | 27.5% | 23.9% | -10.5% | 31% | 0.76 | +5.4 to +11.3 pts |
| PC Game Check, entered from its dropdowns (default "Excellent") | 557 | 46.9% | 51.8% | -43.9% | 7% | 0.63 | +22.7 to +32.6 pts |
| PC Game Check, most generous settings ("Like New", all 3 extras) | 483 | 39.1% | 41.5% | -31.8% | 13% | 0.63 | +15.1 to +24.8 pts |
| PC Game Check formula with each PC's real parts | 562 | 49.2% | 52.0% | -48.6% | 5% | 0.83 | +25.3 to +34.5 pts |

PC Game Check says its estimate "may vary ±15%", but only 7% of these PCs sold within ±15% of it; it
underprices by 44% on average, and more so the more expensive the PC:

| Sold-price third | PCs | Ours | EveryCalculators | PC Game Check |
|---|---|---|---|---|
| $220-$599 | 43 | 21.8% | 26.2% | 29.2% |
| $600-$835 | 42 | 16.5% | 22.0% | 52.9% |
| $850-$7,500 | 42 | 18.5% | 34.2% | 59.0% |

## What the calculators actually compute

Both sites run a fixed formula in the browser; there is no server call and no market data. We read their
JavaScript on 2026-12-06 (`calculateValue()` on PC Game Check, `calculateUsedDesktopPrice()` on
EveryCalculators) and reproduced it line for line in `compare_calculators.py`.

- **[PC Game Check](https://pcgamecheck.com/pc-value)**: each part is worth MSRP × (1 − rate)^(2026 − launch
  year) × condition, never below 20% of MSRP; rates are GPU 22%, CPU 15%, RAM 25%, storage 20% a year; condition
  is 1.0 / 0.9 / 0.8 / 0.65 / 0.5. A case ($100) and PSU ($80) are added by default. The "±15%" range is just
  the total × 0.85 and × 1.15. The menu lists only 33 GPUs (RTX 3060 / RX 6600 XT and up) and 28 CPUs (mostly
  K/X models); both the GPU and the CPU are on it for only 19 of the 127 PCs.
- **[EveryCalculators](https://everycalculators.com/used-desktop-price-calculator.html)**: original price ×
  (1 − r)^age × the mean of four coarse spec multipliers (CPU i3-i9 / Ryzen 3-9, RAM, storage, GPU none / low /
  mid / high) × brand × condition. The estimate is proportional to the original price, which we don't have.

## Method

1. **PC Game Check, dropdowns**: each PC entered as a user would. A part not on the menu becomes the listed
   part closest in performance; a part slower than every listed one becomes the slowest listed part of its
   brand (RTX 3060 / RX 7600, i5-14400 / Ryzen 5 5600X). DDR5 if the title says so or the CPU is AM5 / Core
   Ultra (this gives the same RAM type as the test set's `RAM_Type` column for all 127 PCs). Also run with condition "Good" and with the most generous settings.
2. **PC Game Check, real parts**: the same formula, given each PC's actual GPU/CPU launch MSRP and year, so no
   menu mapping is needed. The conclusion is the same.
3. **EveryCalculators**: original price = GPU + CPU + RAM + storage new prices + $350 (board, PSU, case,
   cooler); age = 2026 − newest part's launch year (at least 1); brand from the title (Alienware = Dell,
   OMEN = HP, otherwise Custom); condition "Good". Over 10 other choices (other parts $0-$700 × "Good" / "Like
   New") its MAPE ranges from 27.5% to 46.2%; the one used above is the best of them
   (`everycalc_sensitivity.csv`).
4. **Browser check**: all 127 PCs were run through each live site's own function in a real browser (381 runs:
   PC Game Check at two conditions + EveryCalculators). All 381 results equal the Python reproduction
   (`browser_inputs_*.json` → `browser_results_*.json`, checked by `test_compare_calculators.py`).

**Level vs ranking**: if each tool is multiplied by the single factor that suits it best on this test set (a
choice that flatters the tool), PC Game Check with real parts needs ×1.91 and reaches 22.3% MAPE,
EveryCalculators 26.9%, ours 18.8%. So PC Game Check ranks PCs reasonably but used whole PCs sell for about
twice its estimate.

## Limitations

- Both tools are rough consumer estimators, not built for eBay whole-PC sold prices; this measures the level of
  existing free tools, nothing more.
- Launch MSRPs/years for parts off the PC Game Check menu are approximate (table in `compare_calculators.py`).
  They affect only the "real parts" and EveryCalculators rows; the dropdown rows use the site's own prices.
- EveryCalculators' original price is our estimate built from part MSRPs, which gives it information it would
  not normally have; it is still worse.
- Our model's numbers are the frozen test predictions already in the report; nothing was retrained or tuned.

## Files

| File | What it is |
|---|---|
| `compare_calculators.py` | Both formulas, the input mapping, metrics, bootstrap. Run: `python3 compare_calculators.py` |
| `test_compare_calculators.py` | 6 tests, incl. Python = live sites on all 381 runs. Run: `python3 -m pytest -q test_compare_calculators.py` |
| `calculator_estimates.csv` | Per PC: sold price, our prediction, each tool's estimate and inputs |
| `calculator_metrics.csv` | Full metrics table (also for the 19 PCs fully on the PC Game Check menu) |
| `calculator_mape_by_band.csv` | MAPE by sold-price third |
| `everycalc_sensitivity.csv` | EveryCalculators MAPE under other original-price / condition choices |
| `browser_inputs_*.json`, `browser_results_*.json` | What was entered in the live sites, and what they returned |
