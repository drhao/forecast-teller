#!/usr/bin/env bash
# 登革熱每日預警：下載疾管署開放資料個案檔 → 鄉鎮突破機率（TimesFM 3.0 + 鄰近 KDE，asof_adj）與村里熱點 → 重建 docs/dengue/（預警、驗證報告、方法三頁）→ [--push]
# 用法：dengue_ewarn/scripts/daily_update.sh [--push] [--force]
# 範圍：全台 2008 年起有本土病例的鄉鎮（約 274 區）。資料：od.cdc.gov.tw/eic/Dengue_Daily.csv（約 18 MB，條件式請求，沒變就不重抓）；
# 檔案每日早上 06:30–07:00 更新、內容到前一天，排程請設在 07:30 之後。
# 2026-12-01 前用 NIDSS 網站（108 鄉鎮，約 13 分鐘）；要用舊來源：scripts/fetch_nidss.py && scripts/forecast_now.py --source nidss。
# 可在任一 clone 跑；重建站台需要本機有 outputs/backtest/*.parquet，沒有就只更新 latest.json。
# --push 時的防護（2026-12-03，兩台機器都排程也安全）：
#   1. 先 git pull --ff-only；若 docs/dengue/latest.json 的起點已等於今天開放資料的起點（別的 clone 已推過），跳過（--force 照跑）。
#   2. 要 commit 的檔案在執行前就有未 commit 的修改（有人正在這個 checkout 工作）→ 照跑但不 commit、不 push。
#   3. push 被拒（遠端有新 commit）→ git pull --rebase 後再 push 一次；仍失敗就留在本機，印錯誤。
set -euo pipefail
cd "$(dirname "$0")/.."
PY=../.venv/bin/python
export PYTHONWARNINGS=ignore
PUSH=0; FORCE=0
for a in "$@"; do case "$a" in --push) PUSH=1 ;; --force) FORCE=1 ;; esac; done
FILES=(docs/dengue/latest.json docs/dengue/index.html docs/dengue/report.html docs/dengue/method.html docs/dengue/data.json
       dengue_ewarn/data/opendata_meta.json dengue_ewarn/data/opendata_history.csv
       dengue_ewarn/outputs/latest/dengue_alerts.csv dengue_ewarn/outputs/forecast_log/dengue_forecast_log.csv
       dengue_ewarn/outputs/latest/dengue_village_hotspots.csv dengue_ewarn/outputs/forecast_log/dengue_village_log.csv)
echo "== $(date '+%F %T') 登革熱每日預警 =="
if [[ $PUSH == 1 ]]; then
  if [[ -n "$(cd .. && git status --porcelain -- "${FILES[@]}")" ]]; then
    echo "注意：要 commit 的檔案已有未 commit 的修改，這次只更新、不 commit / push：" >&2
    (cd .. && git status --porcelain -- "${FILES[@]}") >&2
    PUSH=0
  else
    (cd .. && git pull --ff-only -q origin main) || echo "git pull --ff-only 失敗（本機與遠端分岔？），繼續用本機版本" >&2
  fi
fi
$PY scripts/fetch_opendata.py
if [[ $PUSH == 1 && $FORCE == 0 ]]; then
  want=$($PY -c "import json;print(json.load(open('data/opendata_meta.json'))['origin'])")
  have=$($PY -c "import json;print(json.load(open('../docs/dengue/latest.json')).get('origin',''))" 2>/dev/null || true)
  if [[ "$want" == "$have" ]]; then
    echo "起點 $want 已發布（latest.json），跳過。要重跑用 --force。"
    (cd .. && git checkout -q -- dengue_ewarn/data/opendata_meta.json dengue_ewarn/data/opendata_history.csv 2>/dev/null || true)
    exit 0
  fi
fi
$PY scripts/forecast_now.py | grep -v HF_TOKEN
if ls outputs/backtest/dengue_all_*_forecasts.parquet >/dev/null 2>&1; then
  $PY scripts/build_site.py --tag dengue_all --panel dengue_all 2>/dev/null | tail -1
else
  echo "缺 outputs/backtest parquet，跳過 build_site（docs/dengue/latest.json 已更新，index.html 讀取時會自行載入）"
fi
if [[ $PUSH == 1 ]]; then
  cd ..
  git add -- "${FILES[@]}"
  if git diff --cached --quiet; then
    echo "nothing to commit"
  else
    git commit -q -m "登革熱每日預警 $(date +%F)

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>"
    if ! git push -q; then
      echo "push 被拒，pull --rebase 後重試" >&2
      if git pull --rebase -q origin main && git push -q; then echo "push ok（rebase 後）"
      else git rebase --abort 2>/dev/null || true; echo "錯誤：push 失敗，commit 留在本機，需手動處理" >&2; exit 1; fi
    fi
    echo "pushed $(git log -1 --format=%h)"
  fi
  cd dengue_ewarn
fi
echo "done. preview: python3 -m http.server 8765 --directory ../docs  →  http://localhost:8765/dengue/"
