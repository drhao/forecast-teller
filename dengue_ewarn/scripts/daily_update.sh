#!/usr/bin/env bash
# 登革熱每日預警：下載疾管署開放資料個案檔 → 鄉鎮突破機率（TimesFM 3.0 + 鄰近 KDE，asof_adj）與村里熱點 → 重建 docs/dengue/（預警、驗證報告、方法三頁）→ [--push]
# 用法：dengue_ewarn/scripts/daily_update.sh [--push]
# 範圍：全台 2008 年起有本土病例的鄉鎮（約 274 區）。資料：od.cdc.gov.tw/eic/Dengue_Daily.csv（約 18 MB，條件式請求，沒變就不重抓）；
# 檔案每日早上 06:30–07:00 更新、內容到前一天，排程請設在 07:30 之後。
# 2026-12-01 前用 NIDSS 網站（108 鄉鎮，約 13 分鐘）；要用舊來源：scripts/fetch_nidss.py && scripts/forecast_now.py --source nidss。
# 可在任一 clone 跑；重建站台需要本機有 outputs/backtest/*.parquet，沒有就只更新 latest.json。
set -euo pipefail
cd "$(dirname "$0")/.."
PY=../.venv/bin/python
export PYTHONWARNINGS=ignore
$PY scripts/fetch_opendata.py
$PY scripts/forecast_now.py | grep -v HF_TOKEN
if ls outputs/backtest/dengue_all_*_forecasts.parquet >/dev/null 2>&1; then
  $PY scripts/build_site.py --tag dengue_all --panel dengue_all | tail -1
else
  echo "缺 outputs/backtest parquet，跳過 build_site（docs/dengue/latest.json 已更新，index.html 讀取時會自行載入）"
fi
if [[ "${1:-}" == "--push" ]]; then
  (cd .. && git add docs/dengue/latest.json docs/dengue/index.html docs/dengue/report.html docs/dengue/method.html docs/dengue/data.json \
                    dengue_ewarn/data/opendata_meta.json dengue_ewarn/data/opendata_history.csv \
                    dengue_ewarn/outputs/latest/dengue_alerts.csv dengue_ewarn/outputs/forecast_log/dengue_forecast_log.csv \
                    dengue_ewarn/outputs/latest/dengue_village_hotspots.csv dengue_ewarn/outputs/forecast_log/dengue_village_log.csv \
    && git commit -m "登革熱每日預警 $(date +%F)

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>" || echo "nothing to commit"; git push)
fi
echo "done. preview: python3 -m http.server 8765 --directory ../docs  →  http://localhost:8765/dengue/"
