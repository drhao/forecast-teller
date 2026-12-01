"""每日村里熱點（PLAN_erakde §11.5，2026-12-01 起）：以開放資料個案檔，估計每個村里「起點後 14 天內新增本土確定病例 ≥ 2 例」的機率。

事件定義、分母、模型都與村里回測（PLAN_erakde §11，tag `village`）相同：
  事件   = 起點 d 之後 14 天內（d+1..d+14 發病）該村里本土確定病例 ≥ 2；起點當日與之前的病例不計入（使用者 2026-10-14 定義，研究用）
  分母   = 國土測繪中心村里界全部有名稱的村里（data/villages.csv，7,780 個；build_villages.py 自界圖產生）
  模型   = kde_rv_mix：RVKDE 自適應帶寬（k = 10，σ ∈ [0.2, 5] km）的 KDE 占比 × 全域總量趨勢投影，與村里自身近 14 天各半，
           負二項（φ = 2）下 P(≥ 2)。回測中它的每日前 30 名精確率最高（台南高雄 0.41）。
病例歸村里：個案檔自填的縣市 + 鄉鎮 + 村里名在現行村里存在時用名稱（與回測相同），否則用最小統計區中心點找同鄉鎮最近的村里
中心點（即時版沒有界圖，以最近中心點近似點落多邊形），兩者都沒有的不列入。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from . import DATA_DIR
from .kde import to_km
from .village import MODELS, VillageData, VillageForecaster

VILLAGES_CSV = DATA_DIR / "villages.csv"
MODEL = "kde_rv_mix"
LIST_K = 30          # 每日清單長度（與回測的每日前 30 名一致）
LIST_MIN_P = 0.05    # 清單只列 p ≥ 此值的村里（平靜期不列雜訊）
LOG_MIN_P = 0.01     # log 只存 p ≥ 此值或近 14 天有病例的村里


def load_villages(path: Path = VILLAGES_CSV) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"villcode": str}, encoding="utf-8-sig")


def assign(ll: pd.DataFrame, vil: pd.DataFrame) -> tuple[pd.Series, dict]:
    """每列病例的 villcode（對不到為 NaN）與歸屬方式的統計。ll 需有 county、township、village_name、lon、lat。"""
    key_v = vil.county + vil.town + vil.village
    by_name = dict(zip(key_v, vil.villcode))
    name_key = ll.county.fillna("") + ll.township.fillna("") + ll.village_name.fillna("")
    code = name_key.map(by_name)
    stats = {"by_name": int(code.notna().sum())}
    # 名稱對不到：同鄉鎮最近的村里中心點
    miss = code.isna() & ll.lon.notna() & ll.lat.notna()
    if miss.any():
        x, y = to_km(ll.lon[miss].to_numpy(), ll.lat[miss].to_numpy())
        town_key = (vil.county + "|" + vil.town).to_numpy()
        trees = {}
        out = []
        for xi, yi, tk in zip(x, y, (ll.county[miss] + "|" + ll.township[miss]).to_numpy()):
            sel = np.flatnonzero(town_key == tk)
            if len(sel) == 0:
                sel = np.arange(len(vil))            # 鄉鎮名對不到：全台最近
            if tk not in trees:
                trees[tk] = (cKDTree(np.column_stack([vil.x_km.to_numpy()[sel], vil.y_km.to_numpy()[sel]])), sel)
            tree, s = trees[tk]
            out.append(vil.villcode.iloc[s[tree.query([xi, yi])[1]]])
        code.loc[miss] = out
    stats["by_nearest_centroid"] = int(miss.sum())
    stats["unassigned"] = int(code.isna().sum())
    return code, stats


def hotspots(ll: pd.DataFrame, origin: pd.Timestamp, days: pd.DatetimeIndex, hist: np.ndarray, c: np.ndarray,
             vil: pd.DataFrame | None = None, window_days: int = 400) -> tuple[pd.DataFrame, dict]:
    """每個村里的 P(未來 14 天新增 ≥ 2 例)、近 14 天已通報例數（未校正）與最近發病日。

    days / hist：開放資料鄉鎮面板（opendata.live_panel）的日期與延遲直方圖，c：forecast_now 選定的完整度曲線
    （與鄉鎮預警用同一條，不用 VillageData 預設的 730 天窗口）。"""
    vil = load_villages() if vil is None else vil
    loc = ll[(~ll.imported) & (ll.onset <= origin) & (ll.onset > origin - pd.Timedelta(days=window_days))].copy()
    code, stats = assign(loc, vil)
    loc["villcode"] = code
    recent = (origin - loc.onset).dt.days < 60
    stats_recent = {"cases_60d": int(loc.n[recent].sum()),
                    "unassigned_60d": int(loc.n[recent & loc.villcode.isna()].sum()),
                    "by_nearest_centroid_60d": int(loc.n[recent & loc.villcode.notna()
                                                        & ~(loc.county + loc.township + loc.village_name.fillna("")).isin(set(vil.county + vil.town + vil.village))].sum())}
    cases = loc.dropna(subset=["villcode"])[["onset", "report", "n", "villcode"]]
    D = VillageData(vil, cases, days, hist)
    d = len(days) - 1
    D._c_cache[d] = c                                   # 與鄉鎮預警同一條完整度
    known = D.known(d, "asof_adj")
    fc = VillageForecaster(D, MODELS[MODEL])
    p = fc.score(fc.mu(d, "asof_adj", known))
    m, w, age = known
    raw14 = np.bincount(D.v[m][age < 14], weights=D.n[m][age < 14], minlength=D.V)
    last = pd.Series(D.t_on).groupby(D.v).max()
    last_onset = np.full(D.V, None, dtype=object)
    last_onset[last.index.to_numpy()] = [str((days[0] + pd.Timedelta(days=int(t))).date()) for t in last.to_numpy()]
    tab = pd.DataFrame({"villcode": D.vil.villcode, "county": D.vil.county, "town": D.vil.town, "village": D.vil.village,
                        "cases14": raw14.astype(int), "last_onset": last_onset, "p_ge2_14d": np.round(p, 4)})
    tab = tab.sort_values(["p_ge2_14d", "cases14"], ascending=False).reset_index(drop=True)
    tab.insert(0, "rank", np.arange(1, len(tab) + 1))
    return tab, {**stats, **stats_recent, "n_villages": int(D.V), "model": MODEL}
