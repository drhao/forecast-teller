#!/usr/bin/env bash
# 腸病毒每週更新：下載開放資料 → 面板 → 即時預測 → 記錄預測 → 評估歷次預測 → 重建 docs/ev/ 與英文版 docs/en/ev/。
# --push 後也會把英文版同步到 DPH 2027 demo 分支（scripts/sync_demo.sh）。
# 用法：ev_forecast/scripts/weekly_update.sh [--push]（--push 只 add 明確路徑）
# 只用開放資料（tools/tcdc-opendata/tcdc.py 下載），任一 clone 可跑；假日與停班停課取自主專案 data/tw_holiday.csv、data/closures.csv。
set -euo pipefail
cd "$(dirname "$0")/.."
PY=../.venv/bin/python
export PYTHONWARNINGS=ignore
scripts/refresh_data.sh
$PY scripts/build_panel.py | head -3
$PY scripts/forecast_now.py --joint ev_oe ev_out ev_rods --covariates school holiday | grep -v HF_TOKEN
$PY scripts/forecast_now.py --targets ev_out_rate --covariates school holiday | grep -v HF_TOKEN
$PY ../scripts/log_forecast.py --project ev_forecast
$PY ../scripts/evaluate_forecasts.py --project ev_forecast --quiet
$PY scripts/build_site.py
FT_LANG=en $PY scripts/build_site.py      # 英文版 docs/en/ev/（回測數字取自剛產生的中文版 JSON）
if [[ "${1:-}" == "--push" ]]; then
  (cd .. && git add docs/ev docs/en/ev ev_forecast/data_processed/coverage.json ev_forecast/data_processed/national_weekly.csv \
                    ev_forecast/outputs/latest ev_forecast/outputs/forecast_log \
    && git commit -m "腸病毒每週更新 $(date +%F)

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>" || echo "nothing to commit"; git push)
  (cd .. && scripts/sync_demo.sh --push) || echo "demo 同步失敗，請手動跑 scripts/sync_demo.sh --push"
fi
echo "done. preview: python3 -m http.server 8765 --directory ../docs  →  http://localhost:8765/ev/"
