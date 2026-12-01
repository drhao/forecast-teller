"""疾管署開放資料「登革熱1998年起每日確定病例統計」：即時預警的資料來源（2026-12-01 起，取代 NIDSS 網站爬取）。

資料集 `dengue-daily-determined-cases-1998`（https://data.cdc.gov.tw/dataset/dengue-daily-determined-cases-1998，CC0），
檔案 https://od.cdc.gov.tw/eic/Dengue_Daily.csv，每日約台灣時間 06:30–07:00 更新，內容含到前一天已研判的確定病例。
做法參考 tcdc-opendata skill（https://github.com/drhao/tcdc-openchan）：用 CSV 不用 JSON、以 ETag 做條件式請求、
全部欄位先當字串讀、新鮮度看檔案 Last-Modified 而非目錄、本土 = `是否境外移入 == "否"`、縣市名「臺」→「台」。

與 NIDSS 快照的一致性（PLAN §15.5）：2026-11-09 的 NIDSS 快照與開放資料在台南 + 高雄 + 屏東 2023 年起 3,906 個
鄉鎮 × 發病日格子完全相同。開放資料檔本身即「起點當日已確定」的快照，不需再以通報日或研判日篩選。

注意：現行檔案把 2008–2020 年病例的最小統計區座標清空（2022 年起仍有），回測與 KDE 幾何檔仍用
data/Dengue_Daily.csv（Internet Archive 2025-07-29 快照），兩個檔不可互相覆蓋。
"""
from __future__ import annotations

import datetime as dt
import email.utils
import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from . import DATA_DIR
from .data import DMAX, completeness, load_line_list, township_panel

DATASET = "dengue-daily-determined-cases-1998"
DATASET_PAGE = f"https://data.cdc.gov.tw/dataset/{DATASET}"
URL = "https://od.cdc.gov.tw/eic/Dengue_Daily.csv"
LICENSE = "公眾領域貢獻宣告（CC0）"
LIVE_DIR = DATA_DIR / "opendata"                 # 18 MB 原始檔，不進 git
LIVE_CSV = LIVE_DIR / "Dengue_Daily.csv"
META = DATA_DIR / "opendata_meta.json"           # 進 git
HISTORY = DATA_DIR / "opendata_history.csv"      # 進 git：每次抓取最近 180 天的鄉鎮 × 發病日本土確定病例數
TW = dt.timezone(dt.timedelta(hours=8))
MIN_COMPLETENESS_CASES = 1000                    # 完整度窗口至少要有的病例數，不足就往前延長一年


def _http_date_to_tw(s: str | None) -> str | None:
    if not s:
        return None
    return email.utils.parsedate_to_datetime(s).astimezone(TW).strftime("%Y-%m-%dT%H:%M%z")


def fetch(force: bool = False, timeout: int = 120) -> dict:
    """Conditional GET（If-None-Match / If-Modified-Since）；檔案沒變就不重抓。回傳 meta（也寫入 META）。"""
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    old = json.loads(META.read_text(encoding="utf-8")) if META.exists() else {}
    headers = {"User-Agent": "forecast-teller dengue_ewarn (+https://github.com/drhao/forecast-teller)"}
    if not force and LIVE_CSV.exists() and old.get("etag"):
        headers["If-None-Match"] = old["etag"]
    if not force and LIVE_CSV.exists() and old.get("http_last_modified"):
        headers["If-Modified-Since"] = old["http_last_modified"]
    req = urllib.request.Request(URL, headers=headers)
    status = "downloaded"
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read(); hdr = r.headers
        tmp = LIVE_CSV.with_suffix(".tmp"); tmp.write_bytes(body); tmp.replace(LIVE_CSV)
    except urllib.error.HTTPError as e:
        if e.code != 304:
            raise
        status = "not modified"; hdr = e.headers
    raw = LIVE_CSV.read_bytes()
    meta = {
        "dataset": DATASET, "dataset_page": DATASET_PAGE, "url": URL, "license": LICENSE,
        "fetched_at": dt.datetime.now(TW).strftime("%Y-%m-%dT%H:%M%z"), "status": status,
        "etag": hdr.get("ETag") or old.get("etag"),
        "http_last_modified": hdr.get("Last-Modified") or old.get("http_last_modified"),
        "file_last_modified": _http_date_to_tw(hdr.get("Last-Modified")) or old.get("file_last_modified"),
        "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(),
    }
    meta.update(summarize(LIVE_CSV, meta["file_last_modified"]))
    META.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return meta


def origin_of(file_last_modified: str | None, report_max: pd.Timestamp) -> pd.Timestamp:
    """起點 = 檔案更新日（台灣時間）的前一天：每日檔在早上更新，內容到前一天為止。
    沒有更新時間時退回最大通報日。"""
    if file_last_modified:
        return pd.Timestamp(file_last_modified[:10]) - pd.Timedelta(days=1)
    return pd.Timestamp(report_max.date())


def summarize(path: Path, file_last_modified: str | None) -> dict:
    ll = load_line_list(path)
    loc = ll[~ll.imported]
    origin = origin_of(file_last_modified, ll.report.max())
    late = int((ll.report > origin).sum())
    return {"rows": int(len(ll)), "local_cases": int(loc.n.sum()), "onset_max": str(ll.onset.max().date()),
            "report_max": str(ll.report.max().date()), "origin": str(origin.date()), "rows_reported_after_origin": late}


def load_live(path: Path = LIVE_CSV) -> pd.DataFrame:
    """data.load_line_list 的欄位 + 座標（最小統計區中心點）與居住村里代碼。"""
    raw = pd.read_csv(path, encoding="utf-8-sig", dtype=str, low_memory=False)
    ll = load_line_list(path)
    r = raw.loc[ll.index]
    ll["lon"] = pd.to_numeric(r["最小統計區中心點X"], errors="coerce")
    ll["lat"] = pd.to_numeric(r["最小統計區中心點Y"], errors="coerce")
    ll["village_code"] = r["居住村里代碼"]
    ll["village_name"] = r["居住村里"]
    return ll


def live_panel(ll: pd.DataFrame, origin: pd.Timestamp) -> tuple[pd.DataFrame, np.ndarray]:
    """全台有本土病例的鄉鎮 × 日（2008-01-01 → origin），與回測面板 dengue_all 相同的定義。"""
    ll = ll[ll.onset <= origin]
    return township_panel(ll, cities=None, end=str(origin.date()))


def choose_completeness(hist: np.ndarray, d: int, floor: float = 0.2, min_cases: int = MIN_COMPLETENESS_CASES) -> dict:
    """完整度 c[k]：預設窗口 730 天（與回測相同），窗口內病例不足 min_cases 時每次往前延長 365 天。
    同時回傳最近 730 天的曲線（樣本小，只供監測延遲是否改變，不用於校正）。"""
    def n_in(lb):
        lo, hi = max(0, d - lb - DMAX), max(1, d - DMAX)
        return int(hist[:, lo:hi, :].sum())
    lb = 730
    while n_in(lb) < min_cases and d - lb - DMAX > 0:
        lb += 365
    c = np.maximum(completeness(hist, d, lookback=lb), floor)
    recent = np.maximum(completeness(hist, d, lookback=730), floor)
    return {"c": c, "lookback": lb, "n_cases": n_in(lb), "recent_c": recent, "recent_n": n_in(730)}


def history_rows(ll: pd.DataFrame, origin: pd.Timestamp, fetched_on: str, window_days: int = 180) -> pd.DataFrame:
    """最近 window_days 天（發病日）有本土確定病例的鄉鎮 × 發病日；回補變動都在這段。"""
    loc = ll[(~ll.imported) & (ll.onset > origin - pd.Timedelta(days=window_days)) & (ll.onset <= origin)]
    g = loc.groupby(["county", "township", loc.onset.dt.strftime("%Y-%m-%d")]).n.sum().reset_index()
    g.columns = ["county", "town", "onset", "confirmed"]
    g.insert(0, "origin", str(origin.date())); g.insert(0, "fetched_on", fetched_on)
    return g


def append_history(rows: pd.DataFrame) -> int:
    """同一個起點重抓取代舊列；回傳 history 總列數。"""
    if HISTORY.exists():
        old = pd.read_csv(HISTORY, dtype=str)
        old = old[old.origin != rows.origin.iloc[0]] if len(rows) else old
        rows = pd.concat([old, rows.astype(str)], ignore_index=True)
    rows.to_csv(HISTORY, index=False, encoding="utf-8-sig")
    return len(rows)
