#!/usr/bin/env bash
# 新冠每週更新：下載開放資料（健保門診、RODS、重症；tools/tcdc-opendata/tcdc.py）→ 抓 NIDSS 門急診 → 彙整重症 → 面板 → 即時預測 → 記錄預測 → 評估歷次預測 → 重建 docs/covid/ 與英文版 docs/en/covid/。
# --push 後也會把英文版同步到 DPH 2027 demo 分支（scripts/sync_demo.sh）。
# 用法：covid_forecast/scripts/weekly_update.sh [--push]（--push 只 add 明確路徑）
# RESP_LAB 的 SARS-CoV-2 陽性數取自主專案面板 data_processed/national_weekly.parquet（沒有也能跑，只少病原體組成那一句）；先跑流感的 weekly_update.sh 可取得最新值。
set -euo pipefail
cd "$(dirname "$0")/.."
PY=../.venv/bin/python
export PYTHONWARNINGS=ignore
scripts/refresh_data.sh
$PY scripts/fetch_nidss_visits.py | tail -2
$PY scripts/fetch_severe.py | tail -1
$PY scripts/build_panel.py | head -2
$PY scripts/forecast_now.py --targets covid_oe covid_out_rate covid_inp covid_oe_alt --covariates cny holiday | grep -v HF_TOKEN
$PY scripts/forecast_now.py --joint covid_out covid_rods --covariates cny holiday | grep -v HF_TOKEN
$PY ../scripts/log_forecast.py --project covid_forecast
$PY ../scripts/evaluate_forecasts.py --project covid_forecast --quiet
$PY scripts/build_site.py
FT_LANG=en $PY scripts/build_site.py      # 英文版 docs/en/covid/（回測數字取自剛產生的中文版 JSON）
if [[ "${1:-}" == "--push" ]]; then
  (cd .. && git add docs/covid docs/en/covid covid_forecast/data_processed/coverage.json covid_forecast/data_processed/national_weekly.csv \
                    covid_forecast/outputs/latest covid_forecast/outputs/forecast_log \
                    covid_forecast/data/nidss_visits_history.csv covid_forecast/data/severe_history.csv \
    && git commit -m "新冠每週更新 $(date +%F)

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>" || echo "nothing to commit"; git push)
  (cd .. && scripts/sync_demo.sh --push) || echo "demo 同步失敗，請手動跑 scripts/sync_demo.sh --push"
fi
echo "done. preview: python3 -m http.server 8765 --directory ../docs  →  http://localhost:8765/covid/"
