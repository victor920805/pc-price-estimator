# Used Gaming PC Price Estimator — Build Plan

## Data (已有)
- `data/parts_all.csv` — eBay 零件成交資料，29,163 筆：CPU(15款)/GPU(15款)/RAM(5款)/SSD(7款)，含 `sold_date`（2026-08-11~11-20）。**train/val 主力資料**。
- `data/jawa_train.csv` (1923) / `data/jawa_val.csv` (481) — Jawa.gg 整機資料，含 Price_USD、四大零件規格、`Jawa_CPU_Score`/`Jawa_GPU_Score`。用來估「主機板/機殼/散熱/電供」的固定加價（方案A），不是正式 test set。
- **Test data**：另外收集，~100 台在 eBay 上已售出的整機（US, used），要等模型做完（12月初）才收集，現在不能碰。

## ⚠️ 關鍵風險：型號覆蓋率
parts_all.csv 只有 15 款 CPU / 15 款 GPU，但 jawa 整機資料裡出現 **184 款 CPU / 99 款 GPU**，幾乎都沒被訓練資料收錄到（例如 RTX 5070、Ryzen 7 9800X3D 這些新型號）。
→ 不能只把型號當分類變數（one-hot）硬查表，否則碰到沒看過的型號就估不出來。
→ 必須加入可泛化的數值特徵（世代、效能分數、時脈、核心數等），讓模型能夠「內插/外推」到沒見過的型號。如果 parts_all 的 `spec` 欄位沒有這些數值，之後可能要用型號名稱正則解析世代/系列作為 fallback 特徵。

## 方案（採用 Feedback 的「方案A」：零件加總法）
1. **Baseline**：每個零件用訓練集裡的中位數價格 + 固定加價（隊友的查表法）。
2. **Ridge 迴歸**：零件規格 one-hot/target encoding + 數值特徵 → 預測該零件價格。
3. **樹模型（必做，非選配）**：原本提案想用 XGBoost，但這台機器沒裝，先用 sklearn 內建的 `HistGradientBoostingRegressor`（效果類似、免安裝；之後要裝 xgboost 可以再換）。
4. 四個零件（GPU/CPU/RAM/SSD）各自訓練上述三種模型，加總得到整機估價；主機板/機殼/散熱/電供用 jawa 資料回推一個「學出來的固定加價」。
5. 評估：MAPE + RMSE，Ridge/樹模型 vs baseline 做 paired significance test。
6. （加分項，Reviewer 建議）額外訓練一版「直接預測整機價格」的模型，跟零件加總法比較誰準。

## 特徵工程重點
- CPU/GPU/RAM/SSD 各自的規格欄位（capacity_gb/ddr/speed_mhz/cas_latency/interface/pcie_gen/health_pct/form_factor…）
- `sold_date` → 轉成相對天數（因為零件行情會隨時間變動，尤其 RAM 最近波動大，老師特別提醒）
- 二手狀態相關：condition, is_oem, has_box, tested, lhr（GPU 挖礦鎖算力版本）, mentions_mining, title_mismatch

## 驗證切分方式
不是隨機切，而是依照提案 4a「按型號切」：每個零件保留幾款完全沒出現在訓練集的型號放進驗證集，用來檢驗模型對「沒看過的型號」的泛化能力（直接對應上面的風險）。

## 進度（2026-11-23）
- ✅ 1–4：Baseline / Ridge / 樹模型 / 零件加總，四個零件都是 Ridge 最好。
- ✅ 5：配對顯著性檢定（Wilcoxon + paired t），見 `results/significance_tests.csv`。Ridge 在四個零件上都顯著勝過 baseline。
- ✅ 固定加價改成依成色分組：Jawa val MAPE 13.50% → 13.30%（含硬碟修正），主要改善 used-good，但整體不顯著（p=0.42）。
- ✅ 6（加分項）：直接預測整機。在 Jawa val 上 gradient boosting 10.46% 最準（顯著），但它是在 Jawa 市場上自訓自測，對 eBay 測試集不一定佔優，要等 12 月測試集才能定論。
- ✅ 12 月測試集準備：`data/test_ebay/ebay_test_pcs_TEMPLATE.csv`（必填 `Sold_Date`）＋ `src/predict_new_pcs.py`（四種方法並列輸出、有實際售價時自動評分）。
- ✅ 按型號分組交叉驗證（`cv_eval.py`）：單次留出低估了零件誤差；Jawa 改按 GPU 分組後，直接 boosting 從 10.4% 變 13.3%。
- ✅ eBay 開發集（2026-11-24 前成交，310 台，`parse_ebay_pc_html.py`）：Jawa 校準的零件加總在 eBay 上 MAPE 42%（系統性高估 ~29%）。
- ✅ eBay 校準模型（`ebay_model.py`，Jawa + eBay 合併訓練、加市場標記）：eBay 開發集 CV MAPE 20.0%，中位誤差 14.2%，62% 在 20% 以內。建議 12 月測試以它為主方法（待隊友確認）。
- ⏳ 剩下：收集 ~100 台 eBay 整機測試資料，跑 `predict_new_pcs.py` 得到正式結果。

## 待確認事項（需跟隊友對）
- 是否要補裝 xgboost，或 sklearn 內建樹模型就夠用送交。（建議不裝：零件層級樹模型全部輸給 Ridge。）
- 最終報告以哪個方法為主：提案的零件加總法，還是在 eBay 測試集上表現較好的那個？
- `parts_all.csv` 的 `spec` 欄位實際內容夠不夠支援「泛化特徵」，不夠的話要再補資料或換 fallback 做法。
- Test data（100台 eBay 整機）誰負責收集、何時開始。
