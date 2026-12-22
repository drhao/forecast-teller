# forecast-teller 交接文件（HANDOFF）

更新日期：2026-10-01（HEAD 見 §12，工作樹乾淨，分支 `main`）。
目的：換 Claude 帳號 / Team 之後，新 session 讀完本文件就能無縫接續。所有要點都以 repo 內的檔案為準；本文件只做索引、狀態快照與決定事項的整理。

---

## 0. 新 session 開場（先讀這一節）

**建議的第一句話**（貼到新 session）：

> 請先讀 HANDOFF.md 與 CLAUDE.md，跑一次 §0 的接手檢查，回報目前狀態後等我指示。

**接手檢查**（約 1 分鐘）：

```bash
cd /Users/drhao/Documents/GitHub/forecast-teller
git fetch && git status -sb && git log --oneline | head -5   # 應為 clean 且不落後 origin（有兩個 clone 在用，先 pull；HEAD c1de6cd 或之後）
source .venv/bin/activate && python tests/test_basics.py   # 無輸出即通過
ls data/*.csv | wc -l                               # 11 個原始檔（不在 git 內，必須在本機）
python3 -c "import json;print(json.load(open('data_processed/coverage.json'))['nhi']['last_complete'])"  # 目前 202639
ls -lT data/RODS_RS.csv data/NHI_PROCESSED_48X.csv   # 內部檔日期要比 coverage 新，否則不要重建流感面板（會倒退）
python scripts/evaluate_forecasts.py --quiet && head -3 outputs/forecast_log/evaluation_summary.csv  # 預測紀錄與評估可跑
launchctl list | grep forecast-teller; tail -3 ~/Library/Logs/forecast-teller-dengue-daily.log  # 登革熱每日排程（只在裝了的那台）
```

**閱讀順序**：本文件 → `CLAUDE.md`（工作規則）→ `README.md` → `PLAN_timesfm3_flu.md` §11–§12 → `ev_forecast/PLAN.md` §10–§12 → `dengue_ewarn/PLAN.md` §7–§11。

**目前沒有進行中的半成品。** 三條工作線都已實作、回測、上線；每週更新已跑到 2026-10-09（流感、腸病毒資料至 202639）。**有兩個 clone 在輪流工作**（兩個 Claude 帳號 / 機器），內部資料檔不在 git，只在使用者放檔的那台上；接手時先 `git pull`，再確認本機 `data/` 的檔案日期比 `coverage.json` 新，否則流感面板不要重建（見 §9）。最可能的下一件事是下一次每週更新（§9）或 §10 的待辦。

---

## 1. 專案全貌

同一個 repo、同一個虛擬環境、共用核心模組 `src/forecast_teller/`，三條工作線：

| 工作線 | 目錄 | 內容 | 狀態 | 線上頁面 |
|---|---|---|---|---|
| 流感主線 | 根目錄（`src/`、`scripts/`、`docs/`） | 以 TimesFM 3.0 零樣本預測全國類流感門診、急診、RODS 急診類流感%、重症；2016–2025 回測；每週預測 dashboard、回測 dashboard、一頁報告、投影片 | 完成並上線（2026-09-17 起） | https://drhao.github.io/forecast-teller/ 、`/backtest.html`、`/report.html` |
| 登革熱預警 | `dengue_ewarn/` | CHG 情境一驗證：台南、高雄 74 鄉鎮每日病例的 7 日累計分布預測 → 14 天內突破 EWARN 閾值的機率、前置時間、假警報、機率校準、兩級門檻工作量 | 第一版 2026-09-17 上線；第二版（事件定義統一、面板 2008 起、74 區 × 9 年）與第三版（全台 274 鄉鎮 × 12 年、區域 × 事件型態分層）2026-10-01 完成並合併回 `main`，站台以第三版為主；**2026-10-11 起每日即時預警**（NIDSS 網站快照 → asof_adj → 14 天突破機率，`daily_update.sh`） | https://drhao.github.io/forecast-teller/dengue/ |
| 腸病毒預測 | `ev_forecast/` | 開放資料（健保門診 + RODS 急診）的腸病毒每週預測與回測，流行閾值依年設定 | 完成並上線（2026-09-19） | https://drhao.github.io/forecast-teller/ev/ 、`/ev/backtest.html`、`/ev/report.html` |
| 新冠預測 | `covid_forecast/` | NIDSS 健保門急診（疾管署新聞稿指標）+ 開放資料門診/住院/RODS/重症的新冠每週預測與 2024–2026 回測；流行閾值待確認，暫行規則標示流行期 | 2026-10-13 建立並上線 | https://drhao.github.io/forecast-teller/covid/ 、`/covid/backtest.html`、`/covid/report.html` |

- GitHub：公開 repo `drhao/forecast-teller`，GitHub Pages 來源 `main` 分支的 `/docs`，push 後約 1–2 分鐘自動部署。
- 模型：`timesfm` 3.0.2，checkpoint `google/timesfm-3.0-pytorch`（330M 參數，9 個分位數 0.1–0.9），MLX 後端。**權重授權為非商業、非生產用途**；若要正式部署需改 TimesFM 2.5（Apache-2.0）或另談授權。
- 使用者是公衛 / 流病背景，用繁體中文溝通，熟悉監測資料的操作定義；回覆請用繁體中文。

---

## 2. 環境

| 項目 | 內容 |
|---|---|
| 機器 | Apple M1、16 GB、macOS；Python 3.11.6（Homebrew）；無 uv / conda |
| 虛擬環境 | `.venv/`（不進 git）。重建：`python3 -m venv .venv && source .venv/bin/activate && pip install "timesfm[mlx]" pandas pyarrow matplotlib statsforecast tabulate python-pptx pymupdf` |
| 已裝版本 | timesfm 3.0.2、mlx 0.32.2、numpy 2.4.6、pandas 2.3.3、pyarrow 25.0.1、matplotlib 3.11.2、statsforecast 2.1.1、python-pptx 1.0.2、pymupdf 1.28.2、scipy 1.17.1 |
| 模型快取 | `~/.cache/huggingface/hub/models--google--timesfm-3.0-pytorch`（1.2 GB）。換機器時第一次載入會自動下載 |
| PyTorch 後端 | 選配：`pip install "timesfm[torch]"`，`TimesFM3Model(backend="torch")` |
| 本機預覽 | `.claude/launch.json` 有 `docs-site`（`python3 -m http.server 8765 --directory docs`）；頁面用 fetch 讀 JSON，必須走 HTTP |
| 疾管署開放資料 TLS | `od.cdc.gov.tw` 憑證鏈缺 TWCA 中繼憑證，`curl` 會報 `unable to get local issuer certificate`。腸病毒與新冠自 2026-12-04 改用 `tools/tcdc-opendata/tcdc.py`（tcdc-opendata skill 的下載腳本）下載，不需自備憑證；兩份 `twca_intermediate.pem` 已移除 |
| 投影片 QA | 用 PowerPoint 匯出 PDF 再以 PyMuPDF 轉圖檢查。AppleScript 直接 `open` 檔案會逾時或報 -9074（2026-10-02），改成 `open -a "Microsoft PowerPoint" 檔案` 讓系統開檔，輪詢 `get name of every presentation` 等它載入，再 `tell application id "com.microsoft.Powerpoint"` 以 HFS 路徑 `save ... as save as PDF`；開檔前先 `close every presentation saving no` |

---

## 3. Repo 結構與版控範圍

```
forecast-teller/
├── CLAUDE.md                 新 session 自動載入的工作規則（本次交接新增）
├── HANDOFF.md                本文件
├── README.md                 使用方式、流程、Pages 連結
├── PLAN_timesfm3_flu.md      流感主線規劃 + §11 實作狀態 + §12 回測結果 + §13 dashboard
├── pyproject.toml            套件定義（src layout）
├── .claude/launch.json       docs 預覽伺服器
├── data/                     流感原始 CSV（不進 git，只有 tw_holiday.csv、date_week_mapping.csv 入版控）
├── data_processed/           面板（parquet 不進 git；national_weekly.csv、coverage.json、qa_report.md 入版控）
├── src/forecast_teller/      核心模組（三條工作線共用）
├── scripts/                  流感主線 CLI
├── tests/test_basics.py      基本檢查（無 pytest 依賴）
├── outputs/                  回測 summary / REPORT.md / 圖 / 即時預測 / 投影片（parquet 與 pdf 不進 git）
├── docs/                     GitHub Pages 靜態站（index、backtest、report、assets、data/*.json、dengue/、ev/）
├── dengue_ewarn/             登革熱子專案（自有 src/scripts/data/data_processed/outputs、PLAN.md、README.md）
└── ev_forecast/              腸病毒子專案（自有 src/scripts/data/data_processed/outputs、PLAN.md、README.md）
```

**不在 git 內、但本機必須存在的檔案**（換機器時要另外搬）：

| 檔案 | 大小 | 來源 |
|---|---|---|
| `data/NHI_PROCESSED_48X.csv`、`_48X_ER.csv`（類流感門診/住院、急診） | 35 MB、9 MB | 內部健保申報檔（Big5），使用者手動更新 |
| `data/NHI_PROCESSED_487.csv`、`_487_ER.csv`（流感診斷） | 35 MB、9 MB | 同上 |
| `data/RODS_RS.csv`（RODS 急診，醫院層級） | 193 MB（超過 GitHub 單檔上限，這是 data/ 不進版控的原因） | 內部 |
| `data/NIDDS_487A.csv`（流感併發重症，發病週） | 1.4 MB | 內部 |
| `data/INFLUENZA_TYPE_YW.csv`、`INFLUENZA_MON_TYPE_YW.csv`（LARS 型別陽性數、檢驗件數） | 12 MB、5 MB | 內部（實驗室自動通報系統） |
| `data/RESP_LAB.csv`（社區合約實驗室呼吸道病原體 PCR，UTF-8，2025 起） | 小 | 公開：NIDSS 首頁 `Home/Index?op=6`「全國每週呼吸道病原體分子生物學檢出情形」，`scripts/fetch_resp_lab.py` 抓取（累積檔，網站只顯示近兩年）；每次抓取的值另存 `data/resp_lab_history.csv`（進 git） |
| `ev_forecast/data/NHI_EnteroviralInfection.csv`、`RODS_EnteroviralInfection.csv` | 8 MB、2 MB | 開放資料，`ev_forecast/scripts/refresh_data.sh` 可重新下載 |
| `dengue_ewarn/data/Dengue_Daily.csv` | 22 MB | Internet Archive 的 2025-07-29 快照，回測與 KDE 幾何檔用。官方檔 2026-12-01 確認已恢復每日更新，但現行檔把 2008–2020 年的最小統計區座標清空，所以這份快照不可被覆蓋 |
| `dengue_ewarn/data/opendata/Dengue_Daily.csv` | 18 MB | 現行開放資料檔，`fetch_opendata.py` 每日條件式下載，即時預警用（不進 git；meta 與近 180 天歷史進 git） |
| `.venv/`、`~/.cache/huggingface/` | — | 可重建 |

可重建的中間檔：`data_processed/*.parquet`（`scripts/build_panel.py`，11 秒）、`outputs/backtest/*_forecasts.parquet`（各 suite 重跑，分鐘級）、`dengue_ewarn/outputs/backtest/*.parquet` 與 checkpoints（約 20 分鐘）、`ev_forecast/outputs/backtest/*.parquet`。回測的 summary CSV 與 REPORT.md 都在 git 內，不重跑也能看結果。

---

## 4. 資料與陷阱（寫程式前必讀）

### 4.1 流感主線的原始資料

| 來源鍵 | 檔案 | 編碼 | 原始範圍 → 判定完整（2026-10-09 更新） | 注意 |
|---|---|---|---|---|
| `nhi` | NHI_PROCESSED_48X.csv（類流感）、NHI_PROCESSED_487.csv（流感） | cp950 | 200501–202640 → 200502–202639 | 門診 + 住院；`nhi_out_ili`、`nhi_out_total` 等 |
| `nhi_er` | NHI_PROCESSED_48X_ER.csv、NHI_PROCESSED_487_ER.csv | cp950 | 201552–202640 → 201601–202639 | 急診 |
| `rods` | RODS_RS.csv | cp950 | 200901–202640 → 200901–202639 | 醫院層級，`rods_ili`、`rods_total`；`rods_ili_pct` = ili / total × 100 |
| `nidds` | NIDDS_487A.csv | cp950 | 200302–202640 → 200302–202636 | 個案清單、發病週；沒有列的週是真實 0（zero-fill）；回補延遲 → `DEFAULT_LAG["nidds"] = 3`，尾端多刪 3 週 |
| `lab` | INFLUENZA_TYPE_YW.csv（A/B/未分型）、INFLUENZA_MON_TYPE_YW.csv（檢驗件數） | cp950 | 201453–202640 → 201502–202639 | **來源名稱是「實驗室自動通報系統（LARS）」，不是合約實驗室**；合約實驗室資料日後再加 |
| `resp` | RESP_LAB.csv | UTF-8-sig | 202501–202638 → 202502–202637 | 社區合約實驗室多重 PCR，每週約 250 件檢體；**由 `scripts/fetch_resp_lab.py` 從 NIDSS 網站抓**（`hcJson.push` 內嵌資料，未來週是 `undefined` 要換成 `null`）；網站會回補修正過去週，所以整份重抓並以長格式記錄在 `data/resp_lab_history.csv`（`fetched_on` × `yw`）；檔內有預填的空白未來列要丟掉；`resp_*` 欄；`DEFAULT_LAG["resp"] = 1` |
| — | tw_holiday.csv | UTF-8 | 到 2027-12-31 | 2021 與 2023–2025 的節日名稱放在 `holidayCategory` 而非 `name`，春節判斷要同時比對兩欄；2025 年起落在週六日的節日一律標「星期六、星期日」，因為標節日名稱會被算進平日假日天數；2028 以後只有春節日期外推（`covariates.LNY_DATES`，假日天數假設 5 天），**2028 官方行事曆公布後要延伸此檔並重跑**（2027 已於 2026-12-16 加入並重跑） |
| — | date_week_mapping.csv | UTF-8 | — | 日期 ↔ 疫情週對應 |

- 疫情週：台灣疾管署定義，週日起算，部分年份有第 53 週；2009 以前以日曆錨定。工具在 `weeks.py`（`yw_range`、`next_weeks`、`week_start`、`yw_of_date`、`seasonal_phase`）。
- 頭尾不完整週自動偵測：`panel.detect_edges`，邊緣週總量低於鄰近 8 週中位數的 0.6 倍即視為不完整（NIDDS 用 0.5）。2026-10-09 起 `coverage_from_national` 先以日期判斷（`asof` 參數，預設今天）：尚未結束的週一律不算完整，再做比值偵測，因為 LARS 的當週只申報一半就達 0.62 倍而被誤判完整。結果寫在 `data_processed/coverage.json`，每次更新後先看這個檔。
- COVID 期 2020–2022 流感幾乎消失，是結構斷點；2024–2025 為歷史高點季。
- RODS 急診類流感就診百分比的**流行閾值是 11%**（使用者指定；2026-09-17 由 10% 修正），設定在 `backtest.DEFAULT_THRESHOLDS`，網頁用紅色虛線標示。其他目標的閾值預設為回測窗內實際值第 75 百分位。
- 共變數：春節週旗標、每週平日假日天數（最有用）、季節 sin/cos（無幫助）；過去共變數依延遲平移後 bfill/ffill。
- 回測只用 2016–2025 十年資料（使用者 2026-09-17 決定）：2016w01–2025w53 共 522 週，暖機 104 週，起點 415 個，h = 1–4，分 COVID 前（2018–2019）、COVID 期（2020–2022）、COVID 後（2023–2025，決策依據）。

### 4.2 腸病毒（`ev_forecast/`）

- 健保開放資料檔只有門診與住院、沒有急診；RODS 檔只有人次、沒有分母；2026-12-04 起不再借流感面板的 `rods_total` 算急診%，改用健保門診就診率 `ev_out_rate`（每千門診人次，分母為健保門診總就診人次）。`週` 欄是整數，讀檔器會自動轉成 `YYYYWW` 並判斷 UTF-8-sig / cp950。
- 門急診合計 `ev_oe = ev_out + ev_rods`（急診暫以 RODS 代替，使用者 2026-09-19 決定），與新聞稿公布值差距在一成以內（早年偏低、2024 後偏高）。取得健保急診檔後要替換並重跑 `core` suite。
- 流行閾值每年由疾管署手動設定，記錄在 `ev_forecast/data/thresholds.csv`（2016–2025 為 11,000，其中 2017–2022 為推定；2026 為 12,000），**每年要手動更新**。流行期規則暫定「單週達閾值即進入、連續 2 週低於即脫離」（`thresholds.RULE_TEXT`）。
- 腸病毒一年兩波、波形逐年不同，季節性 naive 幾乎無用（WIS 約 naive 的 4 倍）；學校行事曆（暑假 7/1–8/29、寒假、開學前兩週）是腸病毒專屬的已知未來共變數。

### 4.3 登革熱（`dengue_ewarn/`）

- 疾管署「登革熱 1998 年起每日確定病例統計」已於 2026-03 下架，使用 Internet Archive 保存的官方檔（2025-07-29 快照，發病日至 2025-07-23，107,387 筆）。
- 本土病例；面板有兩個範圍：台南 + 高雄 74 鄉鎮（tag `dengue`）與全台 274 鄉鎮（tag `dengue_all`，`build_panel.py --scope all`），都自 **2008-01-01** 起（`data.PANEL_START`，2026-10-01 由 2012 拉回，讓 2010–2012 成為測試年；原始檔對合併前年份已用現行「區」名，不需對照）；以通報日重建「起點當日可得」快照，通報延遲中位數 2 天、第 95 百分位 7 天。
- 閾值 = max(2 × 前 3 週週均值, 3 例)（EWARN 2 倍規則加最小 3 例下限，使用者決定）。
- **事件定義（2026-10-01 統一）**：警示機率用各 context 模式在起點當日可得資料算的閾值（`thr`）；事件（真值）一律用最終資料算的閾值（`thr_final`），三種模式共用同一組事件。第一版各模式各用自己的閾值定義事件，AUC 與 p* 掃描不可比。
- 流行年 / 平靜年由資料判定：該年面板內本土病例 ≥ 1,000（`data.epidemic_years`），目前為 2010、2011、2012、2014、2015、2023。
- 驗證用固定的歷史快照即可（使用者 2026-10-01 說明），資料來源斷線（開放平臺 2026-03 下架、NIDSS 只有全國週計數）暫不處理。
- **2026-12-01：開放資料個案檔恢復**（`od.cdc.gov.tw/eic/Dengue_Daily.csv`，每日 06:46 左右更新，內容到前一天）。即時預警改接它，見 PLAN §15.5；參考使用者的 tcdc-opendata skill（`drhao/tcdc-openchan`）。

### 4.4 新聞稿數字一律「待確認」

使用者 2026-09-19 提醒：新聞稿上看似專業的數字或解讀不一定正確。凡是從新聞取得的閾值、流行期規則、個案定義，都要參數化、標示「待確認」並列在「待你確認」清單，由使用者確認後才當作既定事實。

---

## 5. 流感主線：方法、結果、產出

### 5.1 模組與指令

| 模組 / 腳本 | 用途 |
|---|---|
| `io.py` | cp950 讀檔器、`read_resp_lab`、`read_holidays`、`load_all` |
| `weeks.py`、`panel.py` | 疫情週；面板 `national_weekly.*`、`county_weekly.parquet`、`age_weekly.parquet`、`coverage.json`、`qa_report.md` |
| `covariates.py` | `holiday_weekly`、`seasonal_features`、`future_covariates(kinds=...)` |
| `model_timesfm3.py` | `TimesFM3Model(backend, batch_size).forecast(contexts, horizon, past_future, past_only, log1p, symmetric, positive)` → (median, quantiles) |
| `baselines.py` | snaive、naive、MA3（遞迴）、AutoETS、Theta；分位數 = 點 + 中位數置中的經驗誤差 |
| `metrics.py` | WIS、涵蓋率、MAE、MASE、方向命中、三分類命中、±10% 容忍、閾值命中/誤報 |
| `backtest.py` | `Config` dataclass、`run_config(..., panel=, covariate_fn=)`（子專案掛勾）、`summarize`、`SEGMENTS` |
| `scripts/run_backtest.py` | suites：baselines、ma3、stats、layer1、layer2、layer2b、layer3、layer4、core、resp、resp_smooth |
| `scripts/run_group_backtest.py` | `--by county|age`，逐序列單變量 vs 聯合多變量 |
| `scripts/make_report.py`、`add_hit_rates.py` | `*_REPORT.md`；對既有結果補算命中率 |
| `scripts/fetch_resp_lab.py` | 從 NIDSS 網站抓 RESP_LAB（累積合併 + `data/resp_lab_history.csv`）；`--dry-run` 只比對、`--import 舊檔 日期` 匯入舊匯出檔到 history |
| `src/forecast_teller/nidss.py`（原根目錄 `nidss_cdcwnh.py`，2026-10-13 移入） | NIDSS 健保門急診查詢客戶端（CDCWNH01/02/03/09 表單 POST）；新冠子專案的 `fetch_nidss_visits.py` 用它抓 disease=11 |
| `scripts/forecast_now.py` | 即時預測：`--joint nhi_out_ili nhi_er_ili rods_ili --covariates cny holiday`；單變量 `--targets ...` |
| `scripts/log_forecast.py` | 把 `outputs/latest/latest_forecast*.csv` 累積到 `outputs/forecast_log/forecast_log.csv`（含 `run_at`，同 mode/target/origin/target_yw 以最新取代；另加門急診合計 `nhi_oe_ili`、mode `joint_sum`）；`--from-git` 回填 git 歷史的快照 |
| `scripts/evaluate_forecasts.py` | 把 forecast_log 與 `national_weekly.csv` 實際值對上 → `outputs/forecast_log/evaluation.csv`（逐列 abs_err / ape / in60 / in80 / wis）與 `evaluation_summary.csv`（mode × target × h）；`--since 起點週` 篩選 |
| `scripts/build_site.py` | `outputs/` → `docs/flu/data/{latest,backtest,meta}.json` + `docs/flu/report.html` + `docs/flu/method.html`；`build_narrative`（規則生成的趨勢判讀）、`combine_out_er`（門急診合計圖） |
| `scripts/weekly_update.sh [--push]` | 抓 RESP_LAB → 面板 → 聯合與單變量即時預測 → `log_forecast.py` → `evaluate_forecasts.py` → 站台；`--push` 只 add `docs`、`data_processed/{coverage.json,qa_report.md,national_weekly.csv}`、`outputs/latest`、`outputs/forecast_log`、`data/resp_lab_history.csv` |
| `scripts/make_slide_charts.py`、`build_deck.py` | 流感 6 頁成果投影片（`outputs/slides/forecast-teller_成果報告_2026-09-17.pptx`，PingFang TC）；`make_slide_charts.py` 現在同時產生流感與腸病毒的圖 |
| `scripts/deck_lib.py`、`build_deck_flu_ev.py` | 流感 + 腸病毒 9 頁投影片（封面 + 流感 4 + 腸病毒 4：資料方法 / 回測 / 驗證與命中率 / 最新預測與即時評估），`outputs/slides/forecast-teller_流感與腸病毒成果_<日期>.pptx`；數字全部從 `docs/data`、`docs/ev/data`、`outputs/forecast_log` 讀。流程：`make_slide_charts.py` → `build_deck_flu_ev.py` → PowerPoint 匯出 PDF（§2）→ PyMuPDF 轉圖檢查 |

### 5.2 回測結果（COVID 後 2023–2025，h = 1–4 平均）

| 目標 | 最佳設定 | WIS | 相對 naive | 其他 |
|---|---|---:|---:|---|
| 全國類流感門診人次 `nhi_out_ili` | `tfm_best_mv4_cny_hol`：門診 + 急診 + RODS + 重症四變量聯合 + 春節旗標 + 假日天數 | 6,857 | 0.74（h1–4：−32% / −29% / −23% / −22%） | 80% 涵蓋 0.82、MAPE 10.5%、方向命中 0.68、閾值命中 0.85 / 誤報 0.17 |
| 全國類流感急診人次 `nhi_er_ili` | 同上 | 656 | 0.70 | MAPE 10.4%、涵蓋 0.81、方向命中 0.72 |
| RODS 急診類流感% `rods_ili_pct` | `tfm_expanding_sym`（單變量、對稱平均） | 0.63 pp | 0.88 | 11% 閾值命中 0.82 / 誤報 0.19（naive 0.78 / 0.24） |
| 22 縣市 | 聯合多變量 + 季節/春節 | — | 0.86 | 每縣市皆優於 naive（0.79–0.90） |
| 18 年齡層 | 聯合 + 共變數 | — | 0.83 | COVID 前 0.72 |

層結論：零樣本單變量已比 naive 低 16%、比 AutoETS 低 12%；假日天數是最有用的共變數；季節相位、log1p、對稱平均、滑動視窗無幫助；MA3 比 naive 差 6–13%；季節性 naive 失效（MASE > 1）；RESP_LAB 當共變數反而 +6–9% WIS，所以只用在敘事；LARS 當共變數中性。

### 5.3 最新預測（起點 202639，資料 2026-10-09 更新，另一個 clone 跑的）

| 指標 | 202640 | 202641 | 202642 | 202643 |
|---|---:|---:|---:|---:|
| 門診人次（聯合） | 117,810 | 122,440 | 114,748 | 104,382 |
| 急診人次（聯合） | 12,752 | 12,000 | 11,307 | 10,926 |
| 門急診合計（兩者相加） | 130,562 | 134,440 | 126,055 | 115,308 |
| RODS 急診類流感%（單變量） | 12.1 | 11.6 | 11.4 | 11.5 |
| 重症（起點 202636，目標週 202637–202640） | 140 | 126 | 110 | 98 |

202639 實際：門診 123,245（就診率 2.24%）、急診 13,089、RODS 12.1%（連續 5 週高於 11% 閾值）、重症 202636 為 135 例。模型判讀為高原期、第 2 週前後觸頂後緩降。10/1 擔心的 202638 分母未齊已如預期上修（門診 122,060 → 123,2xx 量級，就診率 2.37% → 2.24%）。這些數字會被下次更新覆蓋；歷次預測都在 `outputs/forecast_log/forecast_log.csv`，與實際值的比對在 `evaluation.csv`。

即時評估：起點 202638 對 202639 的 1 週前誤差門診 1.7%、急診 0.3%、RODS% 0.9%、門急診合計 1.5%，全部在 80% 區間內；起點 202636 的 2 週前門診高估 15%（分母問題）。

### 5.4 網站

- **網站架構（2026-10-19 改版，以疾病分類）**：`docs/index.html` 總覽（四張疾病卡片，讀各自的 `latest.json`）；`docs/flu/`、`docs/covid/`、`docs/ev/` 各有預測 `index.html`、回測 `backtest.html`、報告 `report.html`、方法 `method.html`；`docs/dengue/` 有每日預警 `index.html`、驗證報告 `report.html`（原 04–08 節）、方法 `method.html`（原 01–03 節）。導覽列唯一來源 `docs/assets/nav.js`；產生的頁面用 `src/forecast_teller/site_common.py`。舊網址 `/backtest.html`、`/report.html` 不再存在（使用者決定不留轉址頁）。
- **英文版（2026-12-16，`docs/en/`）**：產生程式裡面向讀者的文字都寫成 `L("中文", "English")`（`src/forecast_teller/i18n.py`），`FT_LANG=en` 時輸出到 `docs/en/<疾病>/`；先跑中文、再跑英文。英文 `backtest.json` 是把已發布的中文版換標籤，登革熱英文頁讀中文版的 `docs/dengue/data.json` 與 `latest.json`，兩個語言的數字因此同源。`nav.js`、`charts.js` 依 `<html lang>` 切換文字。手寫頁（總覽、各疾病 `index.html`、`backtest.html`）中英各一份，改版面或文字時兩份都要改。登革熱每日流程不需英文步驟；重跑回測或改報告文字後執行 `FT_LANG=en python dengue_ewarn/scripts/build_site.py --figures`。
- 2026-12-10 起 GitHub Pages 的來源設為 `dph2027-demo-en:/docs`（英文、無登革熱的展示版），push `main` 本身不會更新線上網站；改回 `main` 由使用者決定。2026-12-21 起以 `scripts/sync_demo.sh --push` 把 `main` 英文版三種疾病的 `data/*.json`、`report.html`、`method.html` 同步到 demo 分支（路徑 `../../assets`→`../assets`，`?v=` 沿用 demo 的），三支 `weekly_update.sh --push` 最後會自動呼叫。demo 自己的總覽、預測頁、回測頁、assets 與版面不動；要改這些要另外跟使用者確認。
- `docs/flu/index.html`：趨勢判讀（`build_narrative` 自動生成）、KPI（含 4 週內超過閾值機率）、門急診合計總覽圖、四張扇形圖、分位數表。
- `docs/flu/backtest.html`：目標切換、分段、可排序排行榜、依 horizon 的 WIS / 方向命中 / 涵蓋 / 閾值命中、1–4 週前預測 vs 實際、各年、縣市與年齡層。
- `docs/flu/report.html`：一頁式解讀與評估報告；`docs/flu/method.html`：預測目標、資料、模型設定、閾值、讀法、限制。
- 風格：`docs/assets/charts.js`（`window.EPI`：fanChart、linesChart、backtestTsChart、hbarChart、refLines）與 `epi.css`，依 https://github.com/drhao/epi-dataviz-styleguide （主色 #739A6D、線 #5D7F58、區間 #B4C9B1、警示紅 #BE373C 僅用於閾值線、Noto Sans/Serif TC、tabular-nums、僅水平格線）。Chart.js 4.4.1 由 cdnjs 載入；資產連結帶 `?v=` 版本號避免快取。
- 瀏覽器檢查時的已知假訊息：內建瀏覽器對任何 Chart.js 頁面都會報 `Cannot convert object to primitive value`，是工具儀器化造成，不是頁面錯誤。

---

## 6. 登革熱子專案 `dengue_ewarn/`

- 流程：`build_panel.py` → `run_backtest.py --years 2010 2011 2012 2014 2015 2016 2019 2023 2024 --step 2 --modes final asof_adj asof --batch 32 --chunk 1024 --context 730` → `make_report.py --tag dengue` → `calibrate.py` → `build_site.py`（→ `docs/dengue/index.html`）。回測約 50 分鐘，有 checkpoint 可續跑（改面板或事件定義要先刪 `outputs/backtest/*_checkpoints/`）。第三輪（全台 274 鄉鎮）的指令見 `dengue_ewarn/README.md`，所有腳本都吃 `--tag` / `--panel`。
- 機器會在長跑時睡眠：第二輪最後一個模式年花了 2.3 小時（其他 2 分鐘）。長回測前先用 keep-awake（Claude app 的 `request_keep_awake`），或在系統設定關閉睡眠。
- 使用者決定（2026-09-17）：用確定病例、鄉鎮層級、EWARN 閾值加 3 例下限、先不比 TimesFM 2.5、假警報成本以工作量 / 取捨曲線 / 配對比較呈現。
- 主要結果（第二版，2026-10-01，74 區 × 9 年，事件定義統一）：asof_adj 模式 AUC 0.84（naive 0.65；2026-10-14 平均秩重算，原報 0.89 / 0.77）；p* = 0.5 時敏感度 0.35、每 100 鄉鎮週假警報 1.6、前置中位數 4 天（CUSUM 0 天、EWMA 2 天）；完整度校正是關鍵（不校正 AUC 0.86、前置幾乎消失）。共同年份的 WIS 與第一版完全相同。分層：下限群聚（非流行區的第一個群聚，170 個）模型 p* = 0.3 偵測 0.37、前置 3 天，CUSUM 0.28、0 天，EWMA 0；流行中加速（143 個）模型 0.64、9 天。詳見 PLAN §12.1。
- 校準結論：原始機率已校準（ECE 0.013、Brier 0.049），留一年交叉驗證的等張 / Platt 重校準反而變差（各季事件率 0–19% 差太多），**部署用原始機率，只做校準監測**。
- 兩級門檻建議（2026-12-01 以每日預警用的集成機率 `ensp_tfm_kde_mix_fix` 在全台 274 鄉鎮重算，仍是注意 0.3 / 警示 0.4：20 站每週 0.34 張查證單、0.15 張假、警示敏感度 0.45、PPV 0.55；台南高雄 0.92 張、0.34 張假；見 PLAN_erakde §12.1，站台驗證報告第 06 節已改用集成表並附分層）。以下為第二版 TimesFM 數字：注意 0.3 / 警示 0.4–0.5；20 站轄區每週約 1.6 個注意標示、0.85–1.14 張查證單（0.30–0.46 張假警報），前置 4 天。站台規則「假警報單 ≤ 0.5 張中敏感度最高」在第二版選到 0.4（0.46 張，剛好在界內）。
- 第三版（2026-10-01，tag `dengue_all`，站台以此為主）：全台 274 鄉鎮 × 12 年（加 2013、2018、2020）、模式 final + asof_adj；103,024 鄉鎮週、441 個事件。AUC asof_adj 0.843（2026-10-14 平均秩重算，原報 0.894）；其他縣市的「第一個群聚」（91 個事件）模型 p* = 0.3 偵測 0.33、前置 3 天，CUSUM 0.35、0 天，EWMA 0；假警報 0.5 / 100 鄉鎮週但 PPV 只有 0.16（事件極稀）。台南高雄分層數字與第二版一致。20 站轄區每週查證單 0.26–0.35 張（全台平均；流行區用第二版的數字）。詳見 PLAN §13.1。
- 第四版實驗（2026-10-02，PLAN §14）：用 Gamma–Poisson 貝氏 nowcast（`data.nowcast_gamma_poisson`，模式 `asof_nc{β}[x2]`、`asof_ncr{β}`）取代比例法，五個變體在 74 區上**全部輸給 `asof_adj`**（同假警報率下兩個分層的敏感度與事件偵測都較低）；原因是先驗外漏到沒通報的日子，以及「剛通報 1 例」本身就是訊號、不該被平滑。主模式維持 `asof_adj`，nowcast 線結案。注意 `make_report.py` / `site.py` 改用 `data.forecast_files` 比對檔名（`dengue_*` 曾誤抓 `dengue_all_*`）。
- 白話解讀（2026-10-01，PLAN §13.2、站台第 05 節、`scripts/make_practical.py`）的兩個關鍵發現：(1) 平靜區的「偵測」幾乎都是完整度校正把剛通報的 1 例放大成 4–5 例，模型與「最近 7 天通報 ≥ k 例」的規則家族落在同一條取捨曲線上（規則 ≥ 1 抓 56% / 提前 5 天 / 假警報 1.6 per 100；模型 p* = 0.3 抓 33% / 3 天 / 0.5；以已通報數排序的 AUC 0.81 對模型 0.78），模型沒有加到「剛通報幾例」以外的資訊，也沒有超越現行每例疫調的做法；(2) 其他縣市 48% 的第一個群聚在突破前兩週已通報數為 0（整批補登），任何模型都看不到。模型的價值在流行期（升級前 6–9 天、PPV 近八成）。下一版要把點估計的完整度校正換成帶不確定性的 nowcast。
- 事件序列介面先導（2026-12-21，PLAN §17，`scripts/event_interval_pilot.py`，tag `dengue_evt`）：依 arXiv:2612.29573 把鄉鎮病例日表示成「病例數 + 間隔」，用 TimesFM 3.0 預測下一個病例日多久出現。**負面結果**：群聚起點（7 日累計首次達 3 例，定義待確認）所有方法都沒有鑑別力，Brier 比一律報基準率差；整體不比「依階段 × 上一個間隔的經驗查表」好。現行流程不變。使用者指示保留做法，日後有真正的群聚事件資料、或改問「群聚結束了沒」時再試（PLAN §17.1 列了六個方向）。
- 第一版、第二版、第三版的輸出並存：`outputs/backtest/dengue_*`（第二版，74 區，三種模式）與 `dengue_all_*`（第三版）；站台 `build_site.py --tag dengue_all --panel dengue_all`，asof 消融的數字引用 `dengue_alert_sweep.csv`。
- 即時預警（2026-10-11，PLAN §15）：`fetch_nidss.py` 從 NIDSS 法定傳染病查詢頁（表單 POST + `hcJson`）抓台南 37 + 高雄 38 + 屏東 33 共 108 鄉鎮的本土確定病例，發病日序列當 as-of 快照、通報日序列作紀錄；`forecast_now.py` 沿用 asof_adj（完整度取個案檔延遲分布最後 730 天，下限 0.2）、閾值 max(2 × 前 3 週週均值, 3)、TimesFM 14 天、p 以分位數內插；標示 0.3 注意 / 0.4 警示。第一次執行：近 14 天本土確定 0、檢驗中 118，75 區 p 全為 0.02；加屏東後見 PLAN §15.3。NIDSS 縣市層級篩選無效（回傳區域合計），只能用鄉鎮層級。歷史快照只存最近 180 天確定 / 檢驗中的列（`nidss_history.csv`）。
- 未做（PLAN §10 末尾、§15.4）：多變量聯合 + 鄰區共變數、Farrington flexible 基準、週層級腹瀉 / 腸病毒 / 類流感症候群套用同流程、「群聚起始」事件定義；用每日快照重估完整度、即時預測的事後評估腳本。只在使用者要求時再做。

---

## 7. 腸病毒子專案 `ev_forecast/`

- 流程：`scripts/refresh_data.sh` → `build_panel.py`（只用開放資料）→ `run_backtest.py --suite ...` → `forecast_now.py --joint ev_oe ev_out ev_rods --covariates school holiday` 與 `--targets ev_out_rate` → `build_site.py`；一鍵 `scripts/weekly_update.sh [--push]`（會自己下載開放資料）。
- 回測（COVID 後，門急診合計）：最佳為三變量聯合（合計 + 門診 + RODS）+ 學校行事曆 + 假日，WIS 1,105、相對 naive 0.81（h1–4：0.79 / 0.80 / 0.82 / 0.83）、MAPE 15.3%、方向命中 0.71、11,000 閾值命中 0.84 / 誤報 0.08；80% 涵蓋 0.75（偏窄）。零樣本無共變數 0.85；AutoETS 0.95；MA3 1.18；季節性 naive 3.96。
- 最新預測（起點 202639，2026-10-09 更新）：門急診合計 10,077 → 10,216 → 10,394 → 10,514，達 2026 閾值 12,000 的機率約 0.05 → 0.1 → 0.2 → 0.25。202639 實際 10,073（-0.4%）；202638 回補後由 9,945 上修為 10,112。即時評估：起點 202638 的 1 週前誤差 3.1%（區間內）；起點 202636 預測升到 12,866，實際 3 週後 10,073，高估 23%（區間外），模型對轉折反應慢。`ev_rods_pct` 的起點仍 202638，因為本機流感面板的 RODS 分母只到 202638（見 §9 兩個 clone 的說明）。
- 預測紀錄與評估同主線：`scripts/log_forecast.py --project ev_forecast`、`scripts/evaluate_forecasts.py --project ev_forecast`，檔案在 `ev_forecast/outputs/forecast_log/`（已回填 2026-09-19 的起點 202636 快照）。
- 未做（PLAN §12.4）：取得健保急診檔後替換 RODS；加入重症、型別、停課共變數；區間校正（涵蓋率拉回 0.80）；年齡層與縣市聯合回測；每週保存開放資料快照估回補係數。

---

## 8. 使用者決定事項與工作規則（必讀）

### 8.1 決定事項（依日期）

| 日期 | 決定 |
|---|---|
| 2026-09-17 | 回測只用 2016–2025 十年資料 |
| 2026-09-17 | 評估加入命中率（方向、三分類、±10%、閾值命中/誤報）與 MAPE；基準加 MA3（前 3 週平均，h ≥ 2 遞迴） |
| 2026-09-17 | 回測頁放 1–4 週前預測 vs 實際四張圖；加全國類流感急診人次（健保）為預測目標 |
| 2026-09-17 | 圖表風格依 epi-dataviz-styleguide；兩個 dashboard + 一頁報告，GitHub Pages 發布 |
| 2026-09-17 | 每週預測頁開頭要有自動生成的趨勢判讀 |
| 2026-09-17 | 實驗室資料來源名稱為「實驗室自動通報系統（LARS）」；合約實驗室資料日後再加 |
| 2026-09-17 | 報告加「使用的資料」；RESP_LAB 納入近兩年評估（結論：不當共變數） |
| 2026-09-17 | RODS 流行閾值 11%（非 10%），網頁標注 |
| 2026-09-17 | 登革熱：確定病例、鄉鎮、EWARN + 3 例下限、不比 2.5 |
| 2026-09-17 | 誤收的登革熱檔案移出版控（已完成；歷史 commit 未清除） |
| 2026-09-18 | 每週頁加「全國門急診類流感人次」合計圖（門診 + 急診預測相加） |
| 2026-09-19 | 腸病毒：閾值依年記錄於 thresholds.csv；流行期規則暫定；急診以 RODS 代替；獨立子專案資料夾 |
| 2026-09-19 | 新聞稿數字需向使用者確認 |
| 2026-10-01 | RESP_LAB 改由 `fetch_resp_lab.py` 從 NIDSS 網站抓；每次抓到的值留存於 `data/resp_lab_history.csv`（網站只顯示近兩年，舊時點的值日後找不到） |
| 2026-10-01 | 每週預測值累積到 `outputs/forecast_log/forecast_log.csv`，供日後評估實際預測表現（`evaluate_forecasts.py`） |
| 2026-10-11 | 登革熱即時預警：衛生局收到日 = 通報日；鄉鎮依感染地、缺則居住地（網站只有居住地，差異可忽略，已記錄）；先做 74（實際 75）區，當天再加屏東 33 鄉鎮共 108；每日跑 |
| 2026-10-01 | 登革熱第二版在 `dengue` 分支做（主線每週更新在 `main`），完成後再合併 |
| 2026-10-01 | 登革熱：事件定義統一為最終資料閾值；面板起點拉到 2008；驗證只用固定的歷史快照，不處理資料來源斷線 |
| 2026-10-14 | 三條每週預測頁加「未來 4 週內超過（或降到以下）閾值的機率」：`src/forecast_teller/threshold_probs.py`，以各週機率的極值近似（假設各週誤差同向）為主值、各週獨立為上界，兩者都顯示；流感用 RODS 11%、腸病毒用當年閾值、新冠用暫行進入／脫離水準（標「暫行」） |
| 2026-10-19 | 網站改以疾病分類（總覽 + 類流感 / 新冠 / 腸病毒 / 登革熱，各有預測或預警、回測、報告、方法）；類流感搬到 `/flu/`；登革熱拆成預警、驗證報告、方法三頁；不留舊網址轉址頁 |
| 2026-12-04 | 腸病毒的「急診腸病毒%」（分母為內部 RODS_RS.csv）改為開放資料的「健保門診腸病毒就診率」（每千門診人次，`ev_out_rate`），腸病毒只用開放資料、任一 clone 可跑；ev_rods_pct 從未回測；新指標以 `run_backtest.py --suite rate --target ev_out_rate` 回測（415 起點），COVID 後最佳為每週流程使用的學校行事曆 + 假日（WIS 為 naive 的 0.89）；forecast_log 保留舊列。`build_site` 改為逐目標沿用已發布的回測結果（本機缺該目標 parquet 時） |
| 2026-12-04 | 新冠也改用 tcdc-opendata 下載開放資料（健保門診、RODS）；重症改由開放資料 `aagstable-weekly-19sc` 彙整（與 NIDSS 逐週相同）。主指標 NIDSS 門急診（含健保急診）開放資料沒有，仍抓 NIDSS 網站；急診新冠% 的分母與 RESP_LAB 仍取自流感面板 |
| 2026-12-04 | 新冠的「急診新冠%」（分母為內部 RODS_RS.csv 的急診總人次）改為開放資料的「健保門診新冠就診率」（每千門診人次，`covid_out_rate`）；RODS 完整週改以健保門診的完整週判定。新冠只剩 RESP_LAB（敘事用，可缺）取自流感面板，任一 clone 可跑。新指標以 `run_backtest.py --suite rate --target covid_out_rate` 回測（起點 202401–202643，149 個）：全期最佳 TimesFM + 假日（WIS 為 naive 的 0.66），每週流程用的 + 春節 + 假日為 0.66、ETS 0.96；80% 涵蓋率 0.89。forecast_log 保留舊列 |
| 2026-12-16 | 在 `main` 另做英文版（`docs/en/`，四種疾病、與中文版同結構），不動 `dph2027-demo-en` 分支；架構見 §5.4 |
| 2026-12-21 | demo 分支改為每週同步 `main` 英文版的預測資料與報告／方法頁（`scripts/sync_demo.sh`），版面不動 |
| 2026-12-22 | 事件序列介面（arXiv:2612.29573）在登革熱鄉鎮層級的先導為負面結果，記於 `dengue_ewarn/PLAN.md` §17；做法與腳本保留，日後可回來再試（群聚事件監測：已出現 3 例後下一例多久出現） |
| 2026-12-16 | 完整週判定兩處修正：(1) 流感內部檔以檔案日期（`panel.extraction_dates`）判斷，擷取時尚未結束的週一律不算完整（12-11 週五擷取的檔案，LARS 202649 只有 68% 卻通過 0.6 比值檢查，被當成整週寫進網頁）；(2) 新冠重症尾端改為「已結束的最後一週 − 3 週」，不再做比值檢查（下降波被誤判為不完整，序列卡在 202635；`severe_history.csv` 顯示發病 3 週後幾乎不再變動）。兩者都只影響敘事，不影響預測值 |
| 2026-12-04 | 腸病毒改用 tcdc-opendata skill（https://github.com/drhao/tcdc-openchan）的下載腳本接開放資料；腳本以未修改副本放在 `tools/tcdc-opendata/`（附授權條款與版本），skill 更新時一併同步 |
| 2026-10-27 | 健保等來源的最新週若驟降：有假日或已知停班停課 → 保留；沒有已知原因 → 暫停使用並查原因（資料傳輸等），不以「等滿幾天」處理；颱風停班停課日記於 `data/closures.csv` 並計入假日天數共變數 |

### 8.2 工作規則

1. **git 只暫存明確路徑，禁止 `git add -A` / `git add .`**。曾經把平行進行中的登革熱檔案掃進 commit（aa5d214、04a6a1b），事後才用 `git rm --cached` 移除。commit 前先 `git status` 確認沒有別的工作線的檔案。
2. 原始資料不進 git（`.gitignore` 已設）。新增資料檔先確認大小與授權；新子專案的 `data/` 也要加到 `.gitignore`。
3. 所有工作直接在 `main` 上進行並 push（使用者的習慣）；使用者曾被建議改用 feature branch + PR，尚未採用。
4. 回覆與文件用繁體中文；程式註解可中英混用。
5. 站台改版後必須在瀏覽器實際驗證（本機 `http.server` 或線上加 `?v=時間戳`），再回報。
6. 流感原始資料是使用者手動放進 `data/` 的內部檔，不要用 `scripts/refresh_data.sh` 的開放資料檔直接覆蓋（欄位格式不同）。
7. 投影片、報告、網頁的數字一律從 `outputs/` 與 `docs/{flu,covid,ev}/data/*.json` 讀取，不手打。
8. 記憶檔（`~/.claude/projects/-Users-drhao-Documents-GitHub-forecast-teller/memory/`）與本文件若有衝突，以本文件與 repo 內 PLAN 為準。

---

## 9. 每週更新 SOP

**流感（內部資料）**

1. 使用者把更新後的內部 CSV 放進 `data/`（NHI、RODS、NIDDS、LARS，檔名不變），必要時延伸 `data/tw_holiday.csv`。RESP_LAB 不用手動放，下一步會從 NIDSS 網站抓。
2. `scripts/weekly_update.sh --push`：`fetch_resp_lab.py`（抓取失敗不中斷，沿用現有檔）→ 面板 → 聯合預測（門診 + 急診 + RODS，春節 + 假日）→ 單變量預測（門診、RODS%、急診、重症）→ `log_forecast.py`（預測存檔）→ `evaluate_forecasts.py`（與實際值比對）→ `build_site.py` → commit 明確路徑 → push。
3. 檢查：`data_processed/coverage.json` 的 `last_complete`（NIDDS 通常落後 3 週）、`qa_report.md`、`fetch_resp_lab.py` 印出的回補修正、每週頁的趨勢判讀文字是否合理、線上頁面（約 1–2 分鐘後）。健保門診總就診人次若比前週掉一成以上（如 202638：5.15M 對 5.84M），多半是申報未齊而非真實變化，就診率會偏高，下週會上修。
4. 預測評估：`python scripts/evaluate_forecasts.py`（或 `--since 202636`）看歷次即時預測的 MAPE、涵蓋率、WIS。注意 forecast_log 裡起點 202603–202607 的列來自 2026-09-17 初始 commit 用舊資料擷取跑的預測（不是當週即時做的），而且 202607 是春節週，解讀時要分開看；真正的即時預測從起點 202636 起。
5. 若要同步更新投影片：`python scripts/make_slide_charts.py && python scripts/build_deck.py`。

**兩個 clone 的注意事項（2026-10-09）**：內部檔不在 git，哪台放了新檔就在哪台跑流感更新；另一台 `git pull` 後 `data_processed/coverage.json`、`national_weekly.csv` 會是新的，但本機 `data/*.csv` 與 `data_processed/*.parquet` 仍是舊的，**不要在那台重建流感面板**（會把 coverage 倒退）。腸病毒與新冠可以在任一台跑（開放資料自動下載；2026-12-04 起兩者都不再用流感面板的 RODS 分母）。新冠只剩 RESP_LAB 的 SARS-CoV-2 欄位取自本機流感 parquet，只用於敘事，缺了也能跑。

**腸病毒（開放資料）**：`ev_forecast/scripts/weekly_update.sh --push`（自行下載、面板、預測、`log_forecast.py --project ev_forecast`、`evaluate_forecasts.py --project ev_forecast`、站台、commit `docs/ev` 與 `ev_forecast/{data_processed/coverage.json, data_processed/national_weekly.csv, outputs/latest, outputs/forecast_log}`）。每年初確認 `thresholds.csv` 是否要加新年度的閾值。

**登革熱（每日）**：`dengue_ewarn/scripts/daily_update.sh --push`（下載疾管署開放資料個案檔（條件式請求，約 18 MB；2026-12-01 前為 NIDSS 網站 108 鄉鎮約 13 分鐘）→ 全台 274 鄉鎮 → `forecast_now.py`（TimesFM + 鄰近 KDE 集成） → `build_site.py` → commit `docs/dengue/{latest.json,index.html}`、`dengue_ewarn/data/opendata_{meta.json,history.csv}`、`outputs/latest/dengue_{alerts,village_hotspots}.csv`、`outputs/forecast_log/dengue_{forecast,village}_log.csv`）。資料來自網站，任一 clone 可跑；launchd 排程 `dengue_ewarn/launchd/com.drhao.forecast-teller.dengue-daily.plist`（本機每天 08:30）。資料定義（衛生局收到日 = 通報日、依居住地、發病日序列作 as-of 快照、感染地規則無法套用的原因）見 `dengue_ewarn/PLAN.md` §15.1。

---

## 10. 待辦與候選下一步（都尚未開始，依使用者指示）

- 登革熱 KDE 家族（ERAKDE）：規劃與先導結果見 `dengue_ewarn/PLAN_erakde.md`（2026-10-13）。先導（74 區 × 2015 / 2023，tag `dengue_kde`）：流行城市裡尚未升級的區，KDE 在同假警報率下優於 TimesFM；TimesFM 與 kde_mix 的機率平均在兩層都最好（AUC 已於 2026-10-14 以平均秩重算）。第二階段（全台 274 鄉鎮 × 12 年，tag `dengue_kde_all`，§10.5）確認：TimesFM 與固定 2 km KDE 混合版的機率平均（`ensp_tfm_kde_mix_fix`）在四層中三層 AUC 最高、同假警報率下敏感度全面不輸現行，列為即時預警候選主模型；RVKDE 自適應帶寬一律較差。即時版只能用鄉鎮層級輸入（個案檔已下架，NIDSS 只有鄉鎮 × 日計數）：以鄉鎮歷史病例座標的加權平均點 + 2 km 核（`kde_mix_fix_town`）重跑全台回測，與個案層級的差異 AUC ≤ 0.01（§10.6，tag `dengue_kde_town`），可直接部署但要在站台說明。村里層級熱點回測（§11，2026-10-14，tag `village`）：事件 = 未來 14 天新增 ≥ 2 例，全部 7,780 村里，KDE AUC 0.97、0 例分層 0.95，每日前 30 名精確率 0.41；即時版需個案座標，目前只能回測。**AUC 修正（2026-10-14）**：`alerts.auc` 原本對同分不取平均秩，機率下限 0.02 造成大量同分而使 AUC 偏高（TimesFM 全台 asof_adj 0.894 → 正確 0.843）；敏感度、假警報、前置時間不受影響。PLAN_erakde §10 的 AUC 已更正；PLAN.md §12–14 與站台的 AUC 待 `dengue_all`（兩模式）與 `dengue`（74 區）重跑後重產報告更正。**2026-12-01 每日村里熱點上線**（PLAN_erakde §11.5）：預警頁第 02 節列出未來 14 天新增 ≥ 2 例機率最高的村里（`kde_rv_mix`，前 30 名且 P ≥ 0.05），村里清單 `data/villages.csv` 進 git，log 在 `outputs/forecast_log/dengue_village_log.csv`。**2026-12-01 改接開放資料**（PLAN §15.5）：即時預警的資料來源由 NIDSS 網站爬取改為疾管署開放資料個案檔，範圍擴為全台 274 鄉鎮，完整度由同一檔案計算（不再需要 npz），KDE 改用個案座標（`ensp_tfm_kde_mix_fix`）；兩個來源在 2026-11-09 的資料與預測完全一致。第三階段已完成（2026-10-14，PLAN_erakde §12、PLAN §15）：`forecast_now.py` 的標示改依 TimesFM 與鄰近 KDE（`kde_mix_fix_town`）的機率平均，log 與站台保留兩個分量；幾何檔 `data/kde_geometry.csv` 進 git。待辦：集成版兩級門檻表、KDE 總量改縣市別。論文全文（「Elevated」定義）仍待使用者取得。個案檔已在這台機器（archive.org 快照）；個案檔自帶統計區座標，不需要界圖。

- 新冠（`covid_forecast/PLAN.md` §13）：向疾管署確認流行閾值數值與流行期規則；每週首報快照累積後估回補係數；6 區與年齡層聯合回測；RESP SARS-CoV-2 與重症作過去共變數（資料自 2025 / 2024w34 起，context 太短尚未測）；舊定義重症（2023/3/20–2024/8/31）回溯；變異株資料結構化。

- 流感：集成（TimesFM + ETS）、微調（3.0 無官方腳本且授權受限）、健保申報回補 nowcast、合約實驗室資料加入、把「門診 + 急診合計」直接當一個序列預測以取代分位數相加、2027 假日檔延伸、流感版 `refresh_data.sh` 套用 TWCA 憑證修法。
- 腸病毒：§7 的未做清單。
- 登革熱：§6 的未做清單；事件序列介面（`dengue_ewarn/PLAN.md` §17.1）待有群聚事件資料再試。
- 版控：改用 feature branch + PR 流程；是否清除歷史 commit 中的登革熱暫存檔（需 rewrite history，未做）。
- 授權：正式部署前評估 TimesFM 2.5。

---

## 11. 踩過的坑（避免重複）

- **`.venv` 消失**（2026-12-15）：依 §2 的指令重建，timesfm 釘 3.0.2；重建後先在更新資料前重跑 `forecast_now.py`，與 git 內的 `outputs/latest/latest_forecast.csv` 比對應完全相同，再更新。
- `tw_holiday.csv` 的春節名稱在不同年份放在不同欄位 → 同時比對 `name` 與 `holidayCategory`（有測試）。
- `holiday_weekly` 在歷史週與預測週重疊時出現重複索引 → 先去重。
- 年齡層面板缺格造成 NaN → 所有聚合格子補 0。
- `read_resp_lab` 的 `pd.NA` 轉 float 失敗 → 用 `np.nan`，並丟掉預填的空白未來列。
- 多目標 summary 樞紐表重複索引 → 只取 `target == primary`。
- RESP suite 的多變量設定因 NIDDS 尾端缺 3 週失敗 → resp suite 的聯合設定不含重症；`_past_only_matrix` 加 `.ffill()`。
- 基準模型的中位數被經驗誤差分位數位移 → `_from_errors(center=True)`。
- zsh 把 `$F='grep ...'` 當指令 → 不要用變數包指令。
- 正規表示式批次改 HTML 時掉了 `historyWeeks: weeks` → 改完要在瀏覽器驗證按鈕。
- PowerPoint AppleScript：`tell application "Keynote"` 會打到別的 app；PowerPoint 需用 bundle id、HFS 路徑、先關閉所有簡報，否則匯出舊內容；表格框線在 `a:tcPr` 要先放 `a:lnL/R/T/B` 再放填色。
- 瀏覽器快取舊 CSS/HTML → 資產連結加 `?v=`。
- LARS 當週只申報一半就通過 0.6 倍門檻被當成完整週（202640，2026-10-09）→ `coverage_from_national` 先用日期排除尚未結束的週。
- 新 clone 沒有 `outputs/backtest/*.parquet`，`build_site.py` 原本會中斷 → 改為沿用 `docs/flu/data/backtest.json` 並印提示（腸病毒同）。
- 兩個 clone 各自有舊版內部檔；在資料較舊的那台重建流感面板會把 coverage 倒退 → 先比對 `data/` 檔案日期與 `coverage.json`。
- 一次 push 因 DNS 失敗 → 重試即可。
- 2026-10-27：健保 202642 門診總就診人次只有前 4 週中位數的 85%（北部縣市約 76–80%），急診持平。原因是 10/23 薔琵颱風多數縣市停班停課、門診停診，不是資料沒傳好。曾誤加「週結束滿 4 天才算完整」的規則，使用者指正：週二擷取的資料本就應可用，大幅下降要找原因 → 改為 `panel.drop_check`：最新週總量低於前 4 週中位數 85% 時，若該週有假日或 `data/closures.csv` 列的停班停課日則保留（假日天數共變數已納入），否則暫停使用並在 build_panel 的 stderr 與 qa_report 提示查原因。颱風停班停課日不在官方假日表裡，**之後遇到颱風要手動加進 `data/closures.csv`**（附新聞來源、標待確認）。

---

## 12. 交接時的狀態快照（2026-10-11）

- 快照日期 2026-10-11，HEAD `c1de6cd`。10/1 之後的 commit：登革熱第二、三版與白話解讀（`8be45a8`、`ca21d5a`、`4d9e7ff`）、第四版 nowcast 負面結果（`2c91e9e`）、流感 + 腸病毒 9 頁投影片（`308b5c4`，`scripts/build_deck_flu_ev.py`）、另一個 clone 的流感每週更新 10/9（`a1d3753`，資料至 202639，加 `asof` 日期判斷與 build_site 缺 parquet 的 fallback）、本機的腸病毒每週更新 10/9（`cdbd25e`）、登革熱即時預警上線 10/11（`c1de6cd`）。remote `origin` = https://github.com/drhao/forecast-teller.git 。
- **登革熱每日預警自動跑**：launchd `com.drhao.forecast-teller.dengue-daily`（2026-12-03 重新安裝在 Mac mini，每小時檢查一次（12-04 起；原為每天 09:00，當天遇睡眠沒跑；已設 `pmset repeat wake` 每天 08:55 喚醒），在排程專用 clone `~/forecast-teller-cron`（自有 `.venv`，不要手動改檔）跑 `dengue_ewarn/scripts/daily_update.sh --push`；不能放 ~/Documents，macOS 隱私權保護會擋 launchd 啟動的 shell（Operation not permitted）。該 clone 沒有回測 parquet，所以每天只更新 latest.json 等資料檔，驗證報告與方法頁不重建；log 在 `~/Library/Logs/forecast-teller-dengue-daily.log`；模板 `dengue_ewarn/launchd/`）。11 月實際只推了 11-21、11-23、11-29 三次，原因是機器睡眠（Mac mini 閒置 1 分鐘就睡，launchd 醒來才補跑一次）；要準時須 `sudo pmset repeat wake`。腳本自 12-03 起先 pull、起點已發布就跳過、要 commit 的檔案有未 commit 修改時不 commit、push 被拒會 rebase 重試，所以多台 clone 同時排程也不會重複 commit。第一次執行 2026-10-11：75 區 p 全 0.02、無標示（平靜年）。
- （2026-10-11 快照；10-19 網站改版後的路徑見 §5.4）線上七個頁面：`/`、`/backtest.html`、`/report.html`、`/dengue/`（頂部「00 最新預警」讀 `docs/dengue/latest.json`，起點 2026-10-11）、`/ev/`、`/ev/backtest.html`、`/ev/report.html`；`docs/data/latest.json` 起點 202639、含 `combined`；`docs/ev/data/latest.json` 起點 202639（`ev_rods_pct` 202638）。
- 資料：流感各來源完整至 202639（NIDDS 202636、RESP 202637）；腸病毒至 202639；登革熱至 2025-07-23。本機（find.ebilink 帳號那台）的 `data/` 內部檔是 9/30 版（原始到 202639），10/9 的流感更新是在另一個 clone 用更新的檔跑的。
- 登革熱第二、三版（2026-10-01）在 `dengue` 分支完成後合併回 `main`，見 `dengue_ewarn/PLAN.md` §12–13；站台 `docs/dengue/` 以第三版（全台 274 鄉鎮，tag `dengue_all`）為主；第一版的 outputs 備份在該 session 的 scratchpad，不在 repo。
- `outputs/forecast_log/forecast_log.csv` 有 8 個起點（202603–202639）共 128 列，`ev_forecast/outputs/forecast_log/forecast_log.csv` 有 3 個起點（202636–202639）共 56 列，`dengue_ewarn/outputs/forecast_log/dengue_forecast_log.csv` 有 1 個起點（2026-10-11）共 375 列；`data/resp_lab_history.csv` 有 2026-09-17、10-01、10-09 三次抓取（網站至 202638）；`dengue_ewarn/data/nidss_history.csv` 有 2026-10-11 一次（153 列）。
- 未追蹤 / 未納入流程：流感版 `scripts/refresh_data.sh` 仍未套 TWCA 憑證修法（內部檔由使用者手動更新，所以暫時不需要）。
- 新冠子專案（2026-10-13 建立）：`covid_forecast/outputs/forecast_log/forecast_log.csv` 有起點 202639（門診、RODS 聯合）與 202640（門急診等單變量）共 24 列；`covid_forecast/data/nidss_visits_history.csv`、`severe_history.csv` 各有 2026-10-13 一次抓取。
- 虛擬環境可用，模型快取在本機。
- 本機還有 Claude session 紀錄（§附錄 B），換帳號後舊 session 看不到，但檔案仍在。

---

## 附錄 A：Claude 記憶檔（同機器會自動沿用；換機器或記憶遺失時依此重建）

位置：`~/.claude/projects/-Users-drhao-Documents-GitHub-forecast-teller/memory/`，目錄依專案路徑而定，與帳號無關。若新 session 的記憶目錄是空的，請依下面三個檔案的要點重建（`MEMORY.md` 為索引）。

- `project-timesfm3-flu-forecasting.md`（type: project）：本文件 §1–§7 的濃縮版，含三條工作線的狀態、最佳設定、資料事實、授權注意、發布資訊。
- `feedback-verify-news-claims.md`（type: feedback）：§4.4 的規則與緣由（2026-09-19 使用者的提醒）。
- `user-profile.md`（type: user，本次新增）：使用者為公衛 / 流病研究者，GitHub 帳號 drhao，用繁體中文，Apple M1 16 GB，熟悉監測資料定義，偏好直接在 main 上工作並即時上線。

## 附錄 B：session 紀錄位置（僅同一台機器）

`~/.claude/projects/-Users-drhao-Documents-GitHub-forecast-teller/*.jsonl`：
`72197ff3-…`（流感主線，本文件的來源 session）、`c61b7a15-…`（登革熱子專案）、`0ab1b5ee-…`（腸病毒子專案）、`520b13b1-…`（2026-09-16 的早期短 session）。新帳號不會載入這些檔案，只作查證用。
