#!/usr/bin/env bash
# Download the COVID-19 open-data files (疾管署開放資料) into covid_forecast/data/ with the tcdc-opendata skill script
# (tools/tcdc-opendata/tcdc.py, unmodified copy of https://github.com/drhao/tcdc-openchan). The script keeps a cache and
# sends a conditional request, so an unchanged file is not downloaded again; it also handles the server's certificate chain.
#   hi-visit-covid-19      健保門診及住院就診人次統計-COVID-19（「門診」不含急診）
#   rods-covid-19          急診傳染病監測統計-COVID-19（RODS，沒有分母）
#   aagstable-weekly-19sc  地區年齡性別統計表-新冠併發重症-依發病日統計（週；scripts/fetch_severe.py 彙整成全國每週）
# Writes data/NHI_COVID-19.csv, data/RODS_COVID-19.csv, data/Weekly_Age_County_Gender_19SC.csv and data/opendata_meta.json
# (dataset, URL, file last-modified, period), which build_panel copies into coverage.json.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-../.venv/bin/python}"
TCDC=../tools/tcdc-opendata/tcdc.py
$PY -I "$TCDC" fetch hi-visit-covid-19 rods-covid-19 aagstable-weekly-19sc \
    --json --cache-dir data/opendata_cache > data/opendata_meta.jsonl
$PY - <<'EOF'
import json, shutil
from pathlib import Path
rows = [json.loads(l) for l in Path("data/opendata_meta.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
bad = [r for r in rows if r.get("error") or r.get("empty")]
if bad:
    raise SystemExit(f"open-data fetch failed: {bad}")
meta = []
for r in rows:
    dst = Path("data") / Path(r["path"]).name
    shutil.copyfile(r["path"], dst)
    meta.append({k: r.get(k) for k in ("dataset", "url", "last_modified", "stale", "rows", "period")})
    print(f"{r['dataset']}: {r['cache']} | file last-modified {r['last_modified']} | {r['rows']:,} rows | {r['period']} → {dst}")
Path("data/opendata_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
Path("data/opendata_meta.jsonl").unlink()
EOF
