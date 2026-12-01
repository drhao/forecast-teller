#!/usr/bin/env python
"""
fetch_opendata.py — 下載疾管署開放資料「登革熱1998年起每日確定病例統計」作為即時預警的資料（2026-12-01 起取代 fetch_nidss.py）。

  python scripts/fetch_opendata.py            # 條件式請求：檔案沒變就不重抓（約 18 MB）
  python scripts/fetch_opendata.py --force    # 強制重抓

輸出：
  data/opendata/Dengue_Daily.csv   原始檔（不進 git）
  data/opendata_meta.json          網址、ETag、檔案更新時間（台灣時間）、列數、發病日 / 通報日上限、起點（進 git）
  data/opendata_history.csv        每次抓取最近 180 天的鄉鎮 × 發病日本土確定病例數，同一起點重抓取代（進 git，追蹤回補）
起點 = 檔案更新日（台灣時間）的前一天。檔案超過 2 天沒更新會印警告（不中斷，預警照跑但起點會停在舊日期）。
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dengue_ewarn.opendata import HISTORY, LIVE_CSV, META, TW, append_history, fetch, history_rows, load_live  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    meta = fetch(force=args.force)
    origin = pd.Timestamp(meta["origin"])
    ll = load_live(LIVE_CSV)
    n_hist = append_history(history_rows(ll, origin, meta["fetched_at"][:10]))
    loc = ll[(~ll.imported) & (ll.onset > origin - pd.Timedelta(days=14))]
    print(f"{meta['status']}：{meta['url']}（檔案更新 {meta['file_last_modified']}，{meta['bytes']/1e6:.1f} MB，{meta['rows']:,} 列）")
    print(f"起點 {meta['origin']}；發病日至 {meta['onset_max']}、通報日至 {meta['report_max']}；近 14 天本土確定 {int(loc.n.sum())} 例"
          + (f"（{', '.join(f'{k} {v}' for k, v in loc.groupby('county').n.sum().sort_values(ascending=False).items())}）" if len(loc) else ""))
    age = (dt.datetime.now(TW).date() - pd.Timestamp(meta["file_last_modified"][:10]).date()).days if meta.get("file_last_modified") else None
    if age is not None and age > 2:
        print(f"警告：檔案已 {age} 天沒有更新（{meta['file_last_modified']}），預警起點停在 {meta['origin']}。", file=sys.stderr)
    if meta["rows_reported_after_origin"]:
        print(f"注意：有 {meta['rows_reported_after_origin']} 列通報日晚於起點 {meta['origin']}（檔案更新時間與內容不同步？）", file=sys.stderr)
    print(f"寫入 {META}、{HISTORY}（{n_hist} 列）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
