# CLAUDE.md — forecast-teller 工作規則

台灣流感（主線）、登革熱預警（`dengue_ewarn/`）、腸病毒（`ev_forecast/`）、新冠（`covid_forecast/`）四條工作線，以 Google TimesFM 3.0 零樣本預測，GitHub Pages 發布（`main:/docs`）。
**接手或不確定狀態時，先讀 `HANDOFF.md`**（狀態快照、決定事項、SOP、踩過的坑），再讀 `README.md` 與各 `PLAN.md` 的狀態章節。

## 溝通
- 回覆、文件、commit 說明的敘述用繁體中文；使用者是公衛 / 流病研究者，熟悉監測資料定義。
- 新聞稿或網路文章得到的閾值、規則、個案定義一律標「待確認」並向使用者確認，不直接寫死。

## 環境與執行
- `source .venv/bin/activate`（Python 3.11、`timesfm[mlx]` 3.0.2、MLX 後端，Apple M1 16 GB）。
- 檢查：`python tests/test_basics.py`（無輸出即通過）。
- 流感流程：`scripts/fetch_resp_lab.py` → `scripts/build_panel.py` → `scripts/forecast_now.py --joint nhi_out_ili nhi_er_ili rods_ili --covariates cny holiday` → `scripts/log_forecast.py` → `scripts/evaluate_forecasts.py` → `scripts/build_site.py`；一鍵 `scripts/weekly_update.sh [--push]`。
- 腸病毒：`ev_forecast/scripts/weekly_update.sh [--push]`（開放資料以 `tools/tcdc-opendata/tcdc.py` 下載，為 tcdc-opendata skill 的未修改副本，不要改它，要改就同步上游）。新冠：`covid_forecast/scripts/weekly_update.sh [--push]`（開放資料健保門診、RODS、新冠併發重症同樣以 `tcdc.py` 下載，重症由 `fetch_severe.py` 彙整；NIDSS 門急診由 `fetch_nidss_visits.py` 抓網站；首報值留存於 `covid_forecast/data/*_history.csv`）。登革熱：回測見 `dengue_ewarn/README.md`；即時預警每日 `dengue_ewarn/scripts/daily_update.sh [--push]`（2026-12-01 起資料來自疾管署開放資料個案檔 `od.cdc.gov.tw/eic/Dengue_Daily.csv`，任一 clone 可跑；定義見 `dengue_ewarn/PLAN.md` §15.5）。`dengue_ewarn/data/Dengue_Daily.csv` 是回測用的 archive 快照（含 2008–2020 年座標），不可用現行檔覆蓋。
- 線上網站目前發布 `dph2027-demo-en:/docs`（英文展示版）；各 `weekly_update.sh --push` 最後會跑 `scripts/sync_demo.sh --push` 把英文版預測同步過去。手動同步或檢查：`scripts/sync_demo.sh [--push]`。
- 本機預覽站台：`python3 -m http.server 8765 --directory docs`（或 `.claude/launch.json` 的 `docs-site`），總覽在 `/`、類流感在 `/flu/`。頁面用 fetch，必須走 HTTP。
- 改了網頁要在瀏覽器實際驗證（本機或線上加 `?v=時間戳` 避免快取）。內建瀏覽器對 Chart.js 頁面固定會報 `Cannot convert object to primitive value`，不是頁面錯誤。

## 資料
- `data/` 的流感原始檔是 cp950（Big5）的內部檔，由使用者手動更新，不進 git；`tw_holiday.csv`、`date_week_mapping.csv` 與 `RESP_LAB.csv` 為 UTF-8。`RESP_LAB.csv` 由 `scripts/fetch_resp_lab.py` 從 NIDSS 網站抓，每次抓到的值留存於 `data/resp_lab_history.csv`（進 git）。
- 每週預測值累積在 `outputs/forecast_log/forecast_log.csv`（進 git），不要刪；`evaluate_forecasts.py` 用它評估實際預測表現。
- 疫情週用 `forecast_teller.weeks`；頭尾不完整週由 `panel.detect_edges` 自動剔除，更新後先看 `data_processed/coverage.json`。最新週驟降（< 前 4 週中位數 85%）由 `panel.drop_check` 處理：有假日或停班停課日則保留，否則暫停使用並**找原因**（資料沒傳好、未列入的停診）。颱風等停班停課日不在官方假日表，要加進 `data/closures.csv`（附來源、標待確認），會計入假日天數共變數。
- 實驗室 A/B 型資料來源是「實驗室自動通報系統（LARS）」，不是合約實驗室。
- RODS 急診類流感%的流行閾值 11%（`backtest.DEFAULT_THRESHOLDS`）。腸病毒閾值依年記錄在 `ev_forecast/data/thresholds.csv`。新冠的流行閾值數值未取得，以 `covid_forecast/src/covid_forecast/thresholds.py` 的暫行規則判定（待確認），網頁不畫閾值線。
- 回測只用 2016w01–2025w53，暖機 104 週，h = 1–4，分 COVID 前 / 期 / 後三段（流感、腸病毒）。新冠資料只有 2021w27 起，回測起點 2024w01 起、依年分段。

## 版控
- **只 `git add` 明確路徑，禁止 `git add -A` 或 `git add .`**；commit 前 `git status` 確認沒有其他工作線的檔案混入。
- 原始資料與大型中間檔不進 git（見 `.gitignore`）；新增子專案的 `data/` 要一併加進去。
- 工作直接在 `main` 上進行並 push，push 後確認 GitHub Pages 已更新。
- Commit 訊息結尾加：`Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>`

## 風格
- 圖表依 https://github.com/drhao/epi-dataviz-styleguide ：主色 #739A6D、線 #5D7F58、區間 #B4C9B1、紅色 #BE373C 只用於閾值線、Noto Sans/Serif TC、tabular-nums、僅水平格線、直條圖 Y 軸從零。
- 報告、投影片、網頁的數字從 `outputs/` 與 `docs/{flu,covid,ev}/data/*.json`、`docs/dengue/*.json` 讀取，不手打。
- 網站以疾病分類：`docs/index.html` 總覽，`docs/{flu,covid,ev,dengue}/` 各放預測（登革熱為預警）、回測、報告、方法頁。**導覽列只改 `docs/assets/nav.js`**，不要在個別頁面寫導覽；產生的頁面用 `forecast_teller.site_common.page_head`。改了 CSS/JS 要調 `site_common.ASSET_V` 與手寫頁的 `?v=`。
- 英文版在 `docs/en/`（路徑同中文版）：產生程式的文字一律寫 `L("中文", "English")`（`forecast_teller.i18n`），中文版建完再以 `FT_LANG=en` 跑同一支 `build_site.py`；手寫頁（總覽、`index.html`、`backtest.html`）中英兩份要一起改。登革熱英文頁直接讀 `docs/dengue/*.json`。
- TimesFM 3.0 權重為非商業授權；談正式部署時要提醒改用 2.5 或另談授權。
