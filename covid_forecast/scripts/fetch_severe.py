#!/usr/bin/env python
"""
fetch_severe.py — 由疾管署開放資料「地區年齡性別統計表-新冠併發重症-依發病日統計(以週為單位)」
（aagstable-weekly-19sc，scripts/refresh_data.sh 以 tcdc-opendata 下載到 data/Weekly_Age_County_Gender_19SC.csv）
彙整全國每週確定病例數（發病週，含境外移入），寫入 data/severe_weekly.csv（yw, severe），並把近 12 週的值
附加到 data/severe_history.csv（進 git，首報值，供估計回補）。

2026-12-04 前改自 NIDSS 網站（https://nidss.cdc.gov.tw/nndss/disease?id=19SC）的趨勢圖；兩者 2024w34–2026w47 共 120 週逐週相同。
2024/9/1（2024w34 發病）起才有新定義的個案（舊定義 19CVS 未納入）；病例表只有病例數 ≥ 1 的列，沒有病例的週補 0，
期間至檔案更新日所在的週。

用法：python scripts/fetch_severe.py [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from covid_forecast import DATA_DIR  # noqa: E402
from forecast_teller.weeks import yw_of_date, yw_range  # noqa: E402

SRC = DATA_DIR / "Weekly_Age_County_Gender_19SC.csv"
META = DATA_DIR / "opendata_meta.json"
OUT = DATA_DIR / "severe_weekly.csv"
HISTORY = DATA_DIR / "severe_history.csv"
FIRST = "202401"
HISTORY_WEEKS = 12


def weekly_series(path: Path = SRC) -> pd.Series:
    df = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    df["yw"] = df["發病年份"].str.strip() + df["發病週別"].str.strip().str.zfill(2)
    s = pd.to_numeric(df["確定病例數"]).groupby(df["yw"]).sum()
    meta = json.loads(META.read_text(encoding="utf-8")) if META.exists() else []
    lm = next((m["last_modified"] for m in meta if m["dataset"] == "aagstable-weekly-19sc"), None)
    last = yw_of_date(pd.Timestamp(lm[:10])) if lm else max(s.index)
    return s.reindex(yw_range(FIRST, max(last, max(s.index))), fill_value=0).rename("severe").astype(float)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    s = weekly_series()
    print(f"新冠併發重症（開放資料，依發病週）：{s.index[0]}–{s.index[-1]}，共 {len(s)} 週；最近 6 週 {s.tail(6).astype(int).to_dict()}")
    old = pd.read_csv(OUT, dtype={"yw": str}, encoding="utf-8-sig").set_index("yw")["severe"] if OUT.exists() else pd.Series(dtype=float)
    merged = pd.concat([old[~old.index.isin(s.index)], s]).sort_index()
    if args.dry_run:
        return 0
    merged.rename("severe").astype(int).to_csv(OUT, index_label="yw", encoding="utf-8-sig")
    today = date.today().isoformat()
    new = s.tail(HISTORY_WEEKS).astype(int).rename("severe").reset_index().rename(columns={"index": "yw"})
    new.insert(0, "fetched_on", today)
    hist = pd.read_csv(HISTORY, dtype={"yw": str}, encoding="utf-8-sig") if HISTORY.exists() else pd.DataFrame(columns=new.columns)
    hist = hist[hist.fetched_on != today]
    hist = pd.concat([f for f in (hist, new) if len(f)], ignore_index=True).sort_values(["fetched_on", "yw"])
    hist.to_csv(HISTORY, index=False, encoding="utf-8-sig")
    print(f"已寫入 {OUT}（{len(merged)} 週）；{len(new)} 列（fetched_on={today}）附加到 {HISTORY}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
