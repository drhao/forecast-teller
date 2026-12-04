#!/usr/bin/env bash
# Download the enterovirus open-data files (疾管署開放資料) into ev_forecast/data/ with the tcdc-opendata skill script
# (tools/tcdc-opendata/tcdc.py, unmodified copy of https://github.com/drhao/tcdc-openchan). The script keeps a cache and
# sends a conditional request, so an unchanged file is not downloaded again; it also handles the server's certificate chain.
#   hi-outpatient-emergency-visit-enteroviral-infection  健保門診及住院就診人次統計-腸病毒（「門診」不含急診）
#   rods-enteroviral-infection                           急診傳染病監測統計-腸病毒（RODS，沒有分母）
# Writes data/NHI_EnteroviralInfection.csv, data/RODS_EnteroviralInfection.csv and data/opendata_meta.json
# (dataset, URL, file last-modified, period), which build_panel copies into coverage.json.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-../.venv/bin/python}"
TCDC=../tools/tcdc-opendata/tcdc.py
$PY -I "$TCDC" fetch hi-outpatient-emergency-visit-enteroviral-infection rods-enteroviral-infection \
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
