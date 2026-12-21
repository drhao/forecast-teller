#!/usr/bin/env python
"""Build the influenza (類流感) pages of the GitHub Pages site (docs/flu/) from pipeline outputs.

Writes docs/flu/data/{meta,latest,backtest}.json, docs/flu/report.html and docs/flu/method.html (numbers filled in).
The dashboards docs/flu/index.html and docs/flu/backtest.html are static and read the JSON. Navigation comes
from docs/assets/nav.js; the overview page docs/index.html reads every disease's latest.json.
Run again with FT_LANG=en (after the Chinese build) for the English copies under docs/en/flu/.
"""
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from forecast_teller import OUTPUT_DIR, PROCESSED_DIR, ROOT  # noqa: E402
from forecast_teller.backtest import DEFAULT_THRESHOLDS, SEGMENTS, segment_of, threshold_note  # noqa: E402
from forecast_teller.outlook import path_shape, shape_text, headline_outlook
from forecast_teller.threshold_probs import drop_raw, flag_threshold, raw_forecast, threshold_outlook  # noqa: E402
from forecast_teller.i18n import EN, L, closure_name, county, days, holiday_name, ordinal  # noqa: E402
from forecast_teller.site_common import THRESHOLD_PROB_LINE, method_page, page_head, reading_items, relabel_backtest, site_root, table, ul  # noqa: E402

RTHR = DEFAULT_THRESHOLDS["rods_ili_pct"]
from forecast_teller.covariates import holiday_weekly  # noqa: E402
from forecast_teller.panel import load_long, load_national  # noqa: E402
from forecast_teller.weeks import week_start  # noqa: E402

SITE_ROOT = site_root(ROOT); DOCS = SITE_ROOT / "flu"; DATA = DOCS / "data"; BT = OUTPUT_DIR / "backtest"; LATEST = OUTPUT_DIR / "latest"

IND = {
    "nhi_out_ili": {"label": L("全國類流感門診就診人次", 'National ILI outpatient visits'), "short": L("類流感門診", 'ILI outpatient'), "unit": L("人次", 'visits'), "decimals": 0, "source": L("健保申報（疾管署資料開放平台）", 'NHI claims (Taiwan CDC Open Data Portal)')},
    "rods_ili_pct": {"label": L("RODS 急診類流感就診百分比", 'RODS ED ILI visit percentage'), "short": L("急診類流感%", 'ED ILI%'), "unit": "%", "decimals": 1, "source": L("即時疫情監視系統 RODS", 'Real-time Outbreak and Disease Surveillance (RODS)')},
    "nhi_er_ili": {"label": L("全國類流感急診就診人次", 'National ILI ED visits'), "short": L("類流感急診", 'ILI ED'), "unit": L("人次", 'visits'), "decimals": 0, "source": L("健保申報", 'NHI claims')},
    "nidds_severe": {"label": L("流感併發重症週病例數（發病週）", 'Weekly severe complicated influenza cases (by onset week)'), "short": L("流感併發重症", 'Severe complicated influenza'), "unit": L("例", 'cases'), "decimals": 0, "source": L("法定傳染病通報 NIDDS", 'Notifiable disease reporting (NIDDS)')},  # lab indicators come from LARS (實驗室自動通報系統), not contract labs
    "rods_ili": {"label": L("RODS 急診類流感就診人次", 'RODS ED ILI visits'), "short": L("RODS 急診人次", 'RODS ED visits'), "unit": L("人次", 'visits'), "decimals": 0, "source": "RODS"},
}
SOURCES = [("nhi", L("健保申報 門診/住院", 'NHI claims, outpatient/inpatient'), L("類流感（ICD 48X）與流感及其所致肺炎（487）就診人次、健保就診總人次", 'Visits for ILI (ICD 48X) and influenza with pneumonia (487); total NHI visits'), L("週 × 門診/住院 × 19 年齡層 × 22 縣市", 'Week × outpatient/inpatient × 19 age groups × 22 counties/cities')),
           ("nhi_er", L("健保申報 急診", 'NHI claims, ED'), L("同上，急診", 'As above, ED'), L("週 × 年齡層 × 縣市", 'Week × age group × county/city')),
           ("rods", L("即時疫情監視及預警系統（RODS）", 'Real-time Outbreak and Disease Surveillance (RODS)'), L("急診類流感就診人次、急診總人次", 'ED ILI visits, total ED visits'), L("週 × 年齡層 × 234 家醫院", 'Week × age group × 234 hospitals')),
           ("nidds", L("法定傳染病通報（NIDDS）", 'Notifiable disease reporting (NIDDS)'), L("流感併發重症確定病例（發病週）", 'Confirmed severe complicated influenza cases (by onset week)'), L("週 × 縣市 × 鄉鎮 × 性別 × 年齡層", 'Week × county/city × township × sex × age group')),
           ("lab", L("實驗室自動通報系統（LARS）", 'Laboratory Automated Reporting System (LARS)'), L("流感 A / B / 未分型陽性數、檢驗件數（陽性率）", 'Influenza A / B / unsubtyped positives and tests (positivity)'), L("週 × 縣市 × 醫院", 'Week × county/city × hospital')),
           ("resp", L("社區合約實驗室 呼吸道病原體 PCR（RESP_LAB）", 'Contracted community laboratories, respiratory pathogen PCR (RESP_LAB)'), L("流感、RSV、SARS-CoV-2、hMPV、副流感、鼻病毒、腺病毒、黴漿菌陽性數、總陽性率", 'Positives for influenza, RSV, SARS-CoV-2, hMPV, parainfluenza, rhinovirus, adenovirus and Mycoplasma; overall positivity'), L("週（全國）", 'Week (national)'))]
CONFIG_LABELS = {
    "snaive": L("季節性 naive（去年同週）", 'Seasonal naive (same week last year)'), "naive": "last-value naive", "ma3": L("MA3（前 3 週移動平均）", 'MA3 (3-week moving average)'), "ets": "AutoETS", "theta": "Theta",
    "tfm_expanding": L("TimesFM zero-shot（無共變數）", 'TimesFM zero-shot (no covariates)'), "tfm_expanding_log1p": L("TimesFM（log1p）", 'TimesFM (log1p)'), "tfm_expanding_sym": L("TimesFM（對稱平均）", 'TimesFM (symmetric averaging)'),
    "tfm_slide260": L("TimesFM（滑動 260 週）", 'TimesFM (sliding 260 weeks)'), "tfm_slide156": L("TimesFM（滑動 156 週）", 'TimesFM (sliding 156 weeks)'),
    "tfm_cov_season": L("TimesFM + 季節相位", 'TimesFM + seasonal phase'), "tfm_cov_cny": L("TimesFM + 春節旗標", 'TimesFM + LNY flag'), "tfm_cov_season_cny": L("TimesFM + 季節 + 春節", 'TimesFM + season + LNY'),
    "tfm_cov_season_cny_hol": L("TimesFM + 季節 + 春節 + 假日", 'TimesFM + season + LNY + holidays'), "tfm_cov_season_cny_log1p": L("TimesFM + 季節 + 春節（log1p）", 'TimesFM + season + LNY (log1p)'),
    "tfm_cov_hol": L("TimesFM + 假日天數", 'TimesFM + holiday days'), "tfm_cov_cny_hol": L("TimesFM + 春節 + 假日（最佳單變量）", 'TimesFM + LNY + holidays (best univariate)'), "tfm_cov_season_hol": L("TimesFM + 季節 + 假日", 'TimesFM + season + holidays'),
    "tfm_cov_season_cny_hol_sym": L("TimesFM + 季節 + 春節 + 假日（對稱平均）", 'TimesFM + season + LNY + holidays (symmetric averaging)'), "tfm_cov_season_cny_hol_slide260": L("TimesFM + 季節 + 春節 + 假日（滑動 260）", 'TimesFM + season + LNY + holidays (sliding 260 weeks)'),
    "tfm_po_lab": L("TimesFM + 實驗室 A/B（過去共變數）", 'TimesFM + lab A/B (past covariate)'), "tfm_po_labpos": L("TimesFM + 實驗室陽性率（過去共變數）", 'TimesFM + lab positivity (past covariate)'), "tfm_po_rods": L("TimesFM + RODS 急診%（過去共變數）", 'TimesFM + RODS ED% (past covariate)'),
    "tfm_po_all_lag1": L("TimesFM + 全部過去共變數（延遲 1 週）", 'TimesFM + all past covariates (1-week lag)'), "tfm_po_all_lag2": L("TimesFM + 全部過去共變數（延遲 2 週）", 'TimesFM + all past covariates (2-week lag)'),
    "tfm_mv_out_er_rods": L("三變量聯合 + 季節 + 春節", 'Three-variable joint + season + LNY'), "tfm_mv_out_er_rods_sev": L("四變量聯合 + 季節 + 春節", 'Four-variable joint + season + LNY'), "tfm_mv_out_er_rods_nocov": L("三變量聯合（無共變數）", 'Three-variable joint (no covariates)'),
    "tfm_best_mv4_hol": L("四變量聯合 + 季節 + 春節 + 假日", 'Four-variable joint + season + LNY + holidays'), "tfm_best_mv3_hol": L("三變量聯合 + 季節 + 春節 + 假日", 'Three-variable joint + season + LNY + holidays'),
    "tfm_best_mv4_cny_hol": L("四變量聯合 + 春節 + 假日（最佳）", 'Four-variable joint + LNY + holidays (best)'), "tfm_best_po_rods_hol": L("TimesFM + RODS 過去共變數 + 季節 + 春節 + 假日", 'TimesFM + RODS past covariate + season + LNY + holidays'),
    "tfm_best_mv4_hol_slide260": L("四變量聯合 + 季節 + 春節 + 假日（滑動 260）", 'Four-variable joint + season + LNY + holidays (sliding 260 weeks)'),
}
GROUP_LABELS = {"naive": L("逐序列 last-value naive", 'Per-series last-value naive'), "ma3": L("逐序列 MA3（前 3 週移動平均）", 'Per-series MA3 (3-week moving average)'), "uni_nocov": L("逐序列 TimesFM（無共變數）", 'Per-series TimesFM (no covariates)'), "mv_nocov": L("聯合多變量（無共變數）", 'Joint multivariate (no covariates)'), "mv_cov": L("聯合多變量 + 季節 + 春節", 'Joint multivariate + season + LNY')}
SEG_LABELS = {"post_covid": L("COVID 後（2023–2025）", 'Post-COVID (2023–2025)'), "pre_covid": L("COVID 前（2018–2019）", 'Pre-COVID (2018–2019)'), "covid": L("COVID 期（2020–2022）", 'COVID period (2020–2022)'), "all": L("全期（2018–2025）", 'Full period (2018–2025)')}
GROUPS = {"county": L("22 縣市", '22 counties/cities'), "age": L("18 年齡層", '18 age groups')}
BASELINES = {"snaive", "naive", "ma3", "ets", "theta"}
TAGS = {"nhi_out_ili": ["nhi_out_ili_baselines", "nhi_out_ili_layer1", "nhi_out_ili_layer2", "nhi_out_ili_layer2b", "nhi_out_ili_layer3", "nhi_out_ili_layer4", "nhi_out_ili_stats"],
        "nhi_er_ili": ["nhi_er_ili_baselines", "nhi_er_ili_core", "nhi_er_ili_stats"],
        "rods_ili_pct": ["rods_ili_pct_baselines", "rods_ili_pct_layer1", "rods_ili_pct_stats"]}


def r(x, nd=3):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) or pd.isna(x) else round(float(x), nd)


def ds(yw: str) -> str:
    return str(week_start(str(yw)).date())


# ----------------------------------------------------------------------------- latest
def build_latest(nat: pd.DataFrame) -> dict:
    joint = pd.read_csv(LATEST / "latest_forecast_joint.csv", dtype={"origin_yw": str, "target_yw": str})
    uni = pd.read_csv(LATEST / "latest_forecast.csv", dtype={"origin_yw": str, "target_yw": str})
    panels = [("nhi_out_ili", joint, L("聯合三變量（門診 + 急診 + RODS）+ 春節旗標 + 假日天數", 'Three-variable joint (outpatient + ED + RODS) + LNY flag + holiday days')),
              ("rods_ili_pct", uni, L("單變量 + 春節旗標 + 假日天數", 'Univariate + LNY flag + holiday days')),
              ("nhi_er_ili", joint, L("聯合三變量（門診 + 急診 + RODS）+ 春節旗標 + 假日天數", 'Three-variable joint (outpatient + ED + RODS) + LNY flag + holiday days')),
              ("nidds_severe", uni, L("單變量 + 春節旗標 + 假日天數", 'Univariate + LNY flag + holiday days'))]
    out = []
    for key, src, cfg in panels:
        rows = src[src.target == key].sort_values("h")
        origin = str(rows.origin_yw.iloc[0])
        hist = nat[key].dropna()
        hist = hist.iloc[-130:]
        tw = [str(w) for w in rows.target_yw]
        hw = holiday_weekly(list(hist.index) + tw)
        nd = IND[key]["decimals"]
        history = [{"yw": w, "date": ds(w), "y": r(v, nd)} for w, v in hist.items()]
        forecast = []
        for _, x in rows.iterrows():
            w = str(x.target_yw)
            forecast.append({"yw": w, "date": ds(w), "h": int(x.h), "median": r(x["median"], nd),
                             **{f"q{q}": r(x[f"q{q}"], nd) for q in range(10, 100, 10)},
                             "cny": int(hw.loc[w, "cny_week"]), "holiday_days": int(hw.loc[w, "holiday_days"]),
                             "observed": r(nat[key].get(w, np.nan), nd)})
        last_obs_at_origin = r(nat[key].loc[origin], nd)
        extra = {"threshold": RTHR, "threshold_label": L(f"流行閾值 {RTHR:g}%", f"Epidemic threshold {RTHR:g}%")} if key == "rods_ili_pct" else {}
        out.append({"key": key, **IND[key], "config": cfg, "origin_yw": origin, "origin_date": ds(origin),
                    "last_observed": last_obs_at_origin, "history": history, "forecast": forecast,
                    "raw": raw_forecast(rows, nat[key].loc[origin]), **extra})
        if extra:
            flag_threshold(out[-1])
    combined = combine_out_er(out)
    return {"indicators": out, "combined": combined}


def combine_out_er(inds: list[dict]) -> dict | None:
    """門急診合計：門診 + 急診兩個聯合預測相加。中位數相加；分位數同向相加（q10+q10 … q90+q90），
    等同假設兩者完全同向變動，區間偏保守（門診與急診類流感高度同步，實際差異不大）。"""
    o = next((i for i in inds if i["key"] == "nhi_out_ili"), None); e = next((i for i in inds if i["key"] == "nhi_er_ili"), None)
    if not o or not e or o["origin_yw"] != e["origin_yw"]:
        return None
    he = {h["yw"]: h["y"] for h in e["history"]}
    history = [{"yw": h["yw"], "date": h["date"], "y": h["y"] + he[h["yw"]]} for h in o["history"] if h["yw"] in he and h["y"] is not None and he[h["yw"]] is not None]
    forecast = []
    for fo, fe in zip(o["forecast"], e["forecast"]):
        assert fo["yw"] == fe["yw"]
        row = {"yw": fo["yw"], "date": fo["date"], "h": fo["h"], "median": fo["median"] + fe["median"],
               **{f"q{q}": fo[f"q{q}"] + fe[f"q{q}"] for q in range(10, 100, 10)},
               "cny": fo["cny"], "holiday_days": fo["holiday_days"],
               "observed": (fo["observed"] + fe["observed"]) if (fo["observed"] is not None and fe["observed"] is not None) else None}
        forecast.append(row)
    return {"key": "nhi_oe_ili", "label": L("全國門急診類流感就診人次（健保，門診 + 急診）", 'National ILI outpatient + ED visits (NHI)'), "short": L("門急診合計", 'Outpatient + ED'), "unit": L("人次", 'visits'), "decimals": 0,
            "source": L("健保申報（門診與急診加總）", 'NHI claims (outpatient plus ED)'), "config": L("門診與急診兩個聯合預測相加；分位數同向相加（偏保守）", 'Sum of the outpatient and ED joint forecasts; quantiles added level by level (conservative)'),
            "origin_yw": o["origin_yw"], "origin_date": o["origin_date"], "last_observed": o["last_observed"] + e["last_observed"],
            "history": history, "forecast": forecast}


# ----------------------------------------------------------------------------- backtest
def load_forecasts(tags: list[str], target: str) -> pd.DataFrame:
    df = pd.concat([pd.read_parquet(BT / f"{t}_forecasts.parquet") for t in tags], ignore_index=True)
    df = df[df.target == target].drop_duplicates(subset=["config", "origin_yw", "h"]).copy()
    df["segment"] = df.target_year.map(segment_of)
    return df


def build_backtest() -> dict:
    targets = {}
    for target, tags in TAGS.items():
        summ = pd.read_csv(BT / f"{target}_summary_combined.csv")
        summ = summ[summ.target == target]
        fc = load_forecasts(tags, target)
        nd = IND[target]["decimals"]
        segs = {}
        for seg in ["post_covid", "pre_covid", "covid", "all"]:
            sub = summ[(summ.segment == seg) & (summ.h <= 4)]
            metrics = ["wis", "mae", "mape", "mase", "cov80", "cov60", "dir_hit", "dir_hit3", "hit_tol10", "thr_hit_rate", "thr_false_alarm", "thr_accuracy"]
            lb = sub.groupby("config")[metrics].mean()
            lb["rel_naive"] = lb["wis"] / lb.loc["naive", "wis"]
            lb["rel_snaive"] = lb["wis"] / lb.loc["snaive", "wis"]
            lb = lb.sort_values("wis")
            rows = [{"config": c, "label": CONFIG_LABELS.get(c, c), "kind": "baseline" if c in BASELINES else "timesfm",
                     **{m: r(v, 4 if m not in ("wis", "mae") else nd + 1) for m, v in row.items()}} for c, row in lb.iterrows()]
            by_h = lambda col: {c: [r(v, 4 if col != "wis" else nd + 1) for v in sub[sub.config == c].sort_values("h")[col]] for c in lb.index}
            segs[seg] = {"label": SEG_LABELS[seg], "leaderboard": rows, "wis_by_h": by_h("wis"), "dir_hit_by_h": by_h("dir_hit"),
                         "thr_hit_by_h": by_h("thr_hit_rate"), "cov80_by_h": by_h("cov80"),
                         "n_origins": int(fc[(fc.segment == seg) if seg != "all" else slice(None)].origin_yw.nunique()) if seg != "all" else int(fc.origin_yw.nunique())}
        best = segs["post_covid"]["leaderboard"][0]["config"]
        # yearly WIS (h=1, h=4) for a focused set of configs
        focus = [c for c in [best, "tfm_cov_cny_hol", "tfm_expanding", "ets", "ma3", "naive", "snaive"] if c in set(fc.config)]
        yearly = {}
        for h in (1, 4):
            t = fc[(fc.h == h) & (fc.config.isin(focus))].groupby(["config", "target_year"])["wis"].mean().unstack("target_year")
            yearly[f"h{h}"] = {c: {str(y): r(v, nd + 1) for y, v in t.loc[c].items()} for c in focus if c in t.index}
        # post-COVID forecast vs actual for best config, each h
        ts = {}
        post = fc[(fc.segment == "post_covid")]
        for h in (1, 2, 3, 4):
            b = post[(post.config == best) & (post.h == h)].sort_values("target_yw")
            n = post[(post.config == "naive") & (post.h == h)].set_index("target_yw")["median"]
            ts[f"h{h}"] = [{"yw": str(x.target_yw), "date": ds(x.target_yw), "y": r(x.y, nd), "median": r(x["median"], nd),
                            "q10": r(x.q10, nd), "q90": r(x.q90, nd), "q20": r(x.q20, nd), "q80": r(x.q80, nd),
                            "naive": r(n.get(x.target_yw, np.nan), nd)} for _, x in b.iterrows()]
        targets[target] = {**IND[target], "threshold": r(summ.thr.iloc[0], nd), "thr_note": threshold_note(target), "best": best, "best_label": CONFIG_LABELS.get(best, best),
                           "segments": segs, "yearly_wis": yearly, "timeseries": ts,
                           "n_origins": int(fc.origin_yw.nunique()), "origin_first": str(fc.origin_yw.min()), "origin_last": str(fc.origin_yw.max())}
    groups = {}
    for by, label in GROUPS.items():
        g = pd.read_parquet(BT / f"{by}_nhi_out_ili_forecasts.parquet")
        g["segment"] = g.target_year.map(segment_of)
        post = g[g.segment == "post_covid"]
        per = post.groupby(["config", by])["wis"].mean().unstack("config")
        rel = per.div(per["naive"], axis=0)
        order = rel["mv_cov"].sort_values().index.tolist()
        seg_tab = {}
        for seg in ["post_covid", "pre_covid", "covid", "all"]:
            s = g if seg == "all" else g[g.segment == seg]
            agg = s.groupby("config").agg(wis_sum=("wis", "sum"), cov80=("cov80", "mean"), dir_hit=("dir_hit", "mean"), dir_hit3=("dir_hit3", "mean"), hit_tol10=("hit_tol10", "mean"))
            agg["rel_naive"] = agg["wis_sum"] / agg.loc["naive", "wis_sum"]
            seg_tab[seg] = [{"config": c, "label": GROUP_LABELS.get(c, c), "rel_naive": r(v.rel_naive, 3), "cov80": r(v.cov80, 3),
                             "dir_hit": r(v.dir_hit, 3), "dir_hit3": r(v.dir_hit3, 3), "hit_tol10": r(v.hit_tol10, 3)} for c, v in agg.sort_values("wis_sum").iterrows()]
        groups[by] = {"label": label, "n_series": int(per.shape[0]), "segments": seg_tab,
                      "per_group_rel": [{"name": county(k), **{c: r(rel.loc[k, c], 3) for c in rel.columns}} for k in order]}
    return {"targets": targets, "groups": groups, "config_labels": CONFIG_LABELS, "seg_labels": SEG_LABELS}


def relabel_groups(groups: dict) -> dict:
    """County / age-group tables of a published backtest.json in the current language."""
    for by, g in groups.items():
        g["label"] = GROUPS[by]
        for rows in g["segments"].values():
            for x in rows:
                x["label"] = GROUP_LABELS.get(x["config"], x["config"])
        for x in g["per_group_rel"]:
            x["name"] = county(x["name"])
    return groups


# ----------------------------------------------------------------------------- narrative
def prob_ge(f: dict, thr: float) -> float:
    """P(y >= thr) from the 9 deciles by linear interpolation of the CDF (clipped to 5–95%)."""
    qs = [f[f"q{k}"] for k in range(10, 100, 10)]; lv = [k / 100 for k in range(10, 100, 10)]
    if thr <= qs[0]:
        return 0.95
    if thr >= qs[-1]:
        return 0.05
    for i in range(8):
        if qs[i] <= thr <= qs[i + 1]:
            frac = (thr - qs[i]) / (qs[i + 1] - qs[i]) if qs[i + 1] > qs[i] else 0.0
            return 1 - (lv[i] + frac * (lv[i + 1] - lv[i]))
    return 0.5


def pct_txt(p: float) -> str:
    return L(f"約 {int(round(p * 20) * 5)}%", f"about {int(round(p * 20) * 5)}%")


def trend_word(pct: float) -> str:
    if pct >= 15: return L("快速上升", 'up sharply')
    if pct >= 5: return L("上升", 'up')
    if pct > -5: return L("大致持平", 'roughly flat')
    if pct > -15: return L("下降", 'down')
    return L("快速下降", 'down sharply')


def consecutive(series: pd.Series, cond) -> int:
    n = 0
    for v in series[::-1]:
        if cond(v):
            n += 1
        else:
            break
    return n


def build_narrative(nat: pd.DataFrame, latest: dict) -> dict:
    from forecast_teller.io import read_holidays
    li = {x["key"]: x for x in latest["indicators"]}
    out, er, rods, sev = li["nhi_out_ili"], li["nhi_er_ili"], li["rods_ili_pct"], li["nidds_severe"]
    origin = out["origin_yw"]; o_date = out["origin_date"]
    s_out = nat["nhi_out_ili"].dropna().loc[:origin]; rate = nat["nhi_out_ili_rate"].dropna().loc[:origin]
    s_er = nat["nhi_er_ili"].dropna().loc[:er["origin_yw"]]; s_rods = nat["rods_ili_pct"].dropna().loc[:rods["origin_yw"]]
    s_sev = nat["nidds_severe"].dropna().loc[:sev["origin_yw"]]
    lab = nat[["lab_flu_a", "lab_flu_b", "lab_pos_rate", "lab_a_share"]].dropna()
    yr, wk = int(origin[:4]), int(origin[4:])
    fmt0 = lambda v: f"{v:,.0f}"
    cur, fut, cav = [], [], []

    # --- current: outpatient
    wow = 100 * (s_out.iloc[-1] / s_out.iloc[-2] - 1); w3 = 100 * (s_out.iloc[-1] / s_out.iloc[-4] - 1)
    rising = consecutive(s_out.diff().dropna(), lambda d: d > 0); falling = consecutive(s_out.diff().dropna(), lambda d: d < 0)
    # Origin week with weekday holidays / closures (e.g. a typhoon day): visit counts drop because clinics close, while the
    # ILI share of all visits does not. Judge the trend (headline stage, week-over-week) on the visit rate in that case.
    prev = s_out.index[-2]
    hw = holiday_weekly([prev, origin])["holiday_days"]
    hol_days, hol_prev = int(hw.loc[origin]), int(hw.loc[prev])
    trend_s = rate if (hol_days or hol_prev) else s_out
    # how the count change relates to clinic days: only blame the holiday when the origin week lost more days than the prior week
    if hol_days > hol_prev:
        hol_why, hol_eff = L(f"{origin} 比前一週多 {hol_days - hol_prev} 天假日或停班停課", f"week {origin} had {days(hol_days - hol_prev, 'more holiday or closure day')} than the previous week"), L("含看診日減少的影響", 'partly reflecting fewer clinic days')
    elif hol_days < hol_prev:
        hol_why, hol_eff = L(f"前一週多 {hol_prev - hol_days} 天假日或停班停課", f"the previous week had {days(hol_prev - hol_days, 'more holiday or closure day')}"), L("含看診日回復的影響", 'partly reflecting the return of clinic days')
    elif hol_days:
        hol_why, hol_eff = L(f"{prev} 與 {origin} 各有 {hol_days} 天假日或停班停課", f"weeks {prev} and {origin} each had {days(hol_days, 'holiday or closure day')}"), ""
    else:
        hol_why, hol_eff = "", ""
    hol_note = L(f"{hol_why}，人次 {wow:+.0f}%", f"{hol_why}; visits {wow:+.0f}%") + (f" {hol_eff}" if hol_eff else "") if hol_why else ""
    t_wow = 100 * (trend_s.iloc[-1] / trend_s.iloc[-2] - 1)
    t_rising = consecutive(trend_s.diff().dropna(), lambda d: d > 0); t_falling = consecutive(trend_s.diff().dropna(), lambda d: d < 0)
    yrs = pd.Series(nat.index.str[:4].astype(int), index=nat.index)
    same = nat[(nat.index.str[4:] == origin[4:]) & yrs.between(yr - 3, yr - 1)]["nhi_out_ili"].dropna()
    hist = s_out.loc["201601":]
    pct_rank = 100 * (hist < s_out.iloc[-1]).mean()
    txt = (L(f"全國類流感門診 {origin}（{o_date} 起）為 {fmt0(s_out.iloc[-1])} 人次、就診率 {rate.iloc[-1]:.2f}%，"
           f"較前一週{trend_word(wow)}（{wow:+.1f}%），較 3 週前 {w3:+.0f}%", f"National ILI outpatient visits in week {origin} (week of {o_date}): {fmt0(s_out.iloc[-1])}, a visit rate of {rate.iloc[-1]:.2f}%; "
           f"{trend_word(wow)} from the previous week ({wow:+.1f}%), {w3:+.0f}% from 3 weeks earlier"))
    if hol_why:
        txt += L(f"（{hol_why}", f" ({hol_why}") + (L(f"，人次變化{hol_eff}", f"; the change in visits {hol_eff.replace('partly reflecting', 'partly reflects')}") if hol_eff else "") + L(f"；就診率較前一週 {t_wow:+.1f}%）", f"; visit rate {t_wow:+.1f}% from the previous week)")
    if rising >= 2: txt += L(f"，已連續 {rising} 週上升", f", and up for {rising} consecutive weeks")
    elif falling >= 2: txt += L(f"，已連續 {falling} 週下降", f", and down for {falling} consecutive weeks")
    txt += L(f"；與前三年同一週相比（平均 {fmt0(same.mean())}）為 {s_out.iloc[-1] / same.mean():.1f} 倍，在 2016 年以來所有週中位於第 {pct_rank:.0f} 百分位。", f"; {s_out.iloc[-1] / same.mean():.1f} times the same week in the previous three years (average {fmt0(same.mean())}), at the {ordinal(pct_rank)} percentile of all weeks since 2016.") if len(same) else L("。", '.')
    cur.append(txt)
    # --- current: RODS vs threshold
    thr = RTHR; above = consecutive(s_rods, lambda v: v >= thr); below = consecutive(s_rods, lambda v: v < thr)
    r_wow = s_rods.iloc[-1] - s_rods.iloc[-2]
    txt = L(f"RODS 急診類流感就診百分比 {s_rods.index[-1]} 為 {s_rods.iloc[-1]:.1f}%（較前一週 {r_wow:+.1f} 個百分點），", f"RODS ED ILI visit percentage in week {s_rods.index[-1]}: {s_rods.iloc[-1]:.1f}% ({r_wow:+.1f} percentage points from the previous week), ")
    txt += L(f"已連續 {above} 週高於流行閾值 {thr:g}%。", f"at or above the {thr:g}% epidemic threshold for {days(above, 'consecutive week')}.") if above else L(f"低於流行閾值 {thr:g}%（已連續 {below} 週）。", f"below the {thr:g}% epidemic threshold (for {days(below, 'consecutive week')}).")
    cur.append(txt)
    # --- current: ER visits
    e_wow = 100 * (s_er.iloc[-1] / s_er.iloc[-2] - 1)
    cur.append(L(f"全國類流感急診 {s_er.index[-1]} 為 {fmt0(s_er.iloc[-1])} 人次，較前一週{trend_word(e_wow)}（{e_wow:+.1f}%）。", f"National ILI ED visits in week {s_er.index[-1]}: {fmt0(s_er.iloc[-1])}, {trend_word(e_wow)} from the previous week ({e_wow:+.1f}%)."))
    # --- current: severe (lagged)
    last4, prev4 = s_sev.iloc[-4:].mean(), s_sev.iloc[-8:-4].mean()
    sv = 100 * (last4 / prev4 - 1) if prev4 > 0 else 0.0
    cur.append(L(f"流感併發重症（發病週，通報延遲約 3 週）最新完整週 {s_sev.index[-1]} 為 {fmt0(s_sev.iloc[-1])} 例，"
               f"近 4 週平均 {last4:.0f} 例，較前 4 週{trend_word(sv)}（{sv:+.0f}%）。", f"Severe complicated influenza (by onset week; reporting lag about 3 weeks): {fmt0(s_sev.iloc[-1])} cases in the latest complete week {s_sev.index[-1]}; "
               f"4-week average {last4:.0f} cases, {trend_word(sv)} from the previous 4 weeks ({sv:+.0f}%)."))
    # --- current: lab
    if len(lab):
        l = lab.iloc[-1]; l4 = lab.iloc[-5] if len(lab) > 5 else lab.iloc[0]
        dom = L("A 型", 'predominantly type A') if l.lab_a_share >= 0.6 else (L("B 型", 'predominantly type B') if l.lab_a_share <= 0.4 else L("A、B 型並存", 'types A and B co-circulating'))
        cur.append(L(f"LARS 實驗室自動通報 {lab.index[-1]} 陽性率 {l.lab_pos_rate:.1f}%（4 週前 {l4.lab_pos_rate:.1f}%），A 型 {fmt0(l.lab_flu_a)} 件、B 型 {fmt0(l.lab_flu_b)} 件，以 {dom} 為主（A 型占 {100 * l.lab_a_share:.0f}%）。", f"LARS laboratory automated reporting, week {lab.index[-1]}: positivity {l.lab_pos_rate:.1f}% ({l4.lab_pos_rate:.1f}% four weeks earlier); {fmt0(l.lab_flu_a)} type A and {fmt0(l.lab_flu_b)} type B, {dom} ({100 * l.lab_a_share:.0f}% type A)."))

    # --- current: community contract-lab respiratory PCR panel (RESP_LAB, from 2025; monitoring only)
    rcols = ["resp_flu", "resp_flu_share", "resp_pos_pct", "resp_rsv", "resp_covid", "resp_total_pos"]
    if all(c in nat.columns for c in rcols):
        resp = nat[rcols].dropna()
        if len(resp):
            rr = resp.iloc[-1]
            cur.append(L(f"社區合約實驗室多重 PCR（RESP_LAB）{resp.index[-1]}：{fmt0(rr.resp_total_pos)} 件陽性檢體中流感占 {100 * rr.resp_flu_share:.0f}%（{fmt0(rr.resp_flu)} 件），"
                       f"RSV {fmt0(rr.resp_rsv)} 件、SARS-CoV-2 {fmt0(rr.resp_covid)} 件，總陽性率 {rr.resp_pos_pct:.0f}%；此資料自 2025 年起，目前作為病原體組成監測，不作為模型共變數。", f"Contracted community laboratory multiplex PCR (RESP_LAB), week {resp.index[-1]}: influenza accounts for {100 * rr.resp_flu_share:.0f}% ({fmt0(rr.resp_flu)}) of {fmt0(rr.resp_total_pos)} positive specimens, "
                       f"RSV {fmt0(rr.resp_rsv)}, SARS-CoV-2 {fmt0(rr.resp_covid)}; overall positivity {rr.resp_pos_pct:.0f}%. These data start in 2025 and are currently used to monitor pathogen composition, not as a model covariate."))

    # --- outlook: outpatient path
    fc = out["forecast"]; meds = [f["median"] for f in fc]; last = out["last_observed"]
    p_up1 = prob_ge(fc[0], last)
    sh = path_shape(last, meds)
    shape = shape_text(sh, fc, meds, fmt0, L("人次", 'visits'))
    fut.append(L(f"門診人次：{shape}。下週高於本週的機率{pct_txt(p_up1)}，第 1 週 80% 區間 {fmt0(fc[0]['q10'])}–{fmt0(fc[0]['q90'])} 人次。", f"Outpatient visits: {shape}. Probability that next week is higher than this week {pct_txt(p_up1)}; week-1 80% interval {fmt0(fc[0]['q10'])}–{fmt0(fc[0]['q90'])} visits."))
    # --- outlook: RODS threshold probability
    rf = rods["forecast"]; probs = [prob_ge(f, thr) for f in rods["raw"]["forecast"]]
    r_path = " → ".join(f"{f['median']:.1f}" for f in rf)
    fut.append(L(f"RODS 急診類流感%：中位數 {r_path}%；"
               f"{'維持在' if s_rods.iloc[-1] >= thr else '達到'}流行閾值 {thr:g}% 以上的機率第 1 週{pct_txt(probs[0])}、第 4 週{pct_txt(probs[3])}。", f"RODS ED ILI%: median {r_path}%; "
               f"probability of {'staying' if s_rods.iloc[-1] >= thr else 'being'} at or above the {thr:g}% epidemic threshold {pct_txt(probs[0])} in week 1 and {pct_txt(probs[3])} in week 4."))
    if latest.get("threshold_outlook"):
        fut.append(latest["threshold_outlook"]["text"])
    # --- outlook: ER
    ef = er["forecast"]; em = [f["median"] for f in ef]; esh = path_shape(er["last_observed"], em)
    e_note = (L(f"高點落在第 {esh['imax'] + 1} 週", f"peaking in week {esh['imax'] + 1}") if esh["kind"] == "peak" else L(f"低點落在第 {esh['imin'] + 1} 週", f"lowest in week {esh['imin'] + 1}") if esh["kind"] == "trough"
              else L(f"{esh['word']}，平均每週 {esh['slope_pct']:+.1f}%", f"{esh['word']}, average {esh['slope_pct']:+.1f}% per week"))
    fut.append(L(f"急診人次：中位數 {' → '.join(fmt0(m) for m in em)}（{e_note}）。", f"ED visits: median {' → '.join(fmt0(m) for m in em)} ({e_note})."))
    # --- outlook: severe
    sf = sev["forecast"]
    fut.append(L(f"重症：起點 {sev['origin_yw']}，未來 4 週中位數 {' → '.join(fmt0(f['median']) for f in sf)} 例（第 4 週 80% 區間 {fmt0(sf[3]['q10'])}–{fmt0(sf[3]['q90'])}）；此序列落後門急診約 2–3 週。", f"Severe cases: origin {sev['origin_yw']}; 4-week median {' → '.join(fmt0(f['median']) for f in sf)} cases (week-4 80% interval {fmt0(sf[3]['q10'])}–{fmt0(sf[3]['q90'])}); this series lags outpatient and ED visits by about 2–3 weeks."))
    # --- outlook: uncertainty
    w4 = (fc[3]["q90"] - fc[3]["q10"]) / meds[3] * 100
    fut.append(L(f"不確定性：門診第 4 週 80% 區間寬度為中位數的 {w4:.0f}%（{fmt0(fc[3]['q10'])}–{fmt0(fc[3]['q90'])}），3–4 週的預測僅供規劃參考。", f"Uncertainty: the week-4 outpatient 80% interval is {w4:.0f}% of the median wide ({fmt0(fc[3]['q10'])}–{fmt0(fc[3]['q90'])}); forecasts 3–4 weeks ahead are for planning only."))

    # --- caveats: holidays in horizon + backtest bias
    h = read_holidays(); h = h[h.isHoliday & (h.holidayCategory != "星期六、星期日")]
    names = {}
    for f in fc:
        ws = pd.Timestamp(f["date"]); sel = h[(h.date >= ws) & (h.date <= ws + pd.Timedelta(days=6))]
        if len(sel):
            names[f["yw"]] = L("、", ', ').join(dict.fromkeys((sel["name"].fillna("") + sel["holidayCategory"].fillna("")).str.replace("nan", "").map(holiday_name).tolist()))
    if names:
        cav.append(L("預測範圍內含平日假日：", 'Weekday holidays within the forecast range: ') + L("；", '; ').join(L(f"{k}（{v}）", f"{k} ({v})") for k, v in names.items()) + L("，門診量會因休診下降、急診相對上升，模型已透過假日天數共變數納入。", '. Outpatient volume drops when clinics close while ED use rises; the model accounts for this through the holiday-days covariate.'))
    # recent weeks with national closures (typhoon days etc., data/closures.csv): the dip is not an epidemic change
    from forecast_teller.io import read_closures
    cl = read_closures(); recent = [w for w in nat.index[nat.index <= out["origin_yw"]][-3:]]
    for w in recent:
        ws = pd.Timestamp(week_start(w)); sel = cl[(cl.date >= ws) & (cl.date <= ws + pd.Timedelta(days=6))]
        for _, c in sel.iterrows():
            head = L(f"{w}（{ws.date()} 起）含 {c['date'].strftime('%m/%d')} {c['name']}（報導為 {int(c['n_counties'])} 縣市），門診少一個看診日、急診照常，", f"Week {w} (week of {ws.date()}) includes {closure_name(c['name'])} on {c['date'].strftime('%m/%d')} (reported for {int(c['n_counties'])} counties/cities): one fewer outpatient clinic day, with EDs open as usual. ")
            tail = (L("該週門診人次下降屬停診造成而非疫情變化；模型已把停班停課日計入假日天數共變數，預期之後回升。", 'The fall in outpatient visits that week reflects closed clinics, not a change in the epidemic; the model counts closure days in the holiday-days covariate and expects visits to rebound. ') if w == out["origin_yw"] else
                    L("該週門診人次偏低屬停診造成，與該週比較時以就診率為準；模型已把停班停課日計入假日天數共變數。", 'Outpatient visits that week are low because clinics closed; compare with that week using the visit rate. The model counts closure days in the holiday-days covariate. '))
            cav.insert(0, head + tail + L("停班停課縣市數依新聞報導，待人事總處資料確認。", 'The number of counties/cities closed is from news reports and awaits confirmation against official records.'))
    cav.append(L("回測（2016–2025）顯示模型在高流行週的中位數偏低 2–8%，上升期解讀請參考區間上緣；1–2 週的預測最可靠。", 'The backtest (2016–2025) shows the model’s median runs 2–8% low in high-activity weeks; during a rise, refer to the upper end of the interval. Forecasts 1–2 weeks ahead are the most reliable.'))
    cav.append(L("健保申報有回補，最近一週的觀測值日後可能上修；本頁所有判讀由程式依規則自動產生。", 'NHI claims are backfilled, so the latest week’s observation may be revised upward; all interpretations on this page are generated automatically by rule-based code.'))

    # --- headline
    lvl = L("高", 'high') if pct_rank >= 90 else (L("偏高", 'elevated') if pct_rank >= 75 else (L("中等", 'moderate') if pct_rank >= 40 else L("低", 'low')))
    if hol_days:   # level from the rate rank too: counts are depressed by the closed clinic days
        r_hist = rate.loc["201601":]; pct_rank = 100 * (r_hist < rate.iloc[-1]).mean()
        lvl = L("高", 'high') if pct_rank >= 90 else (L("偏高", 'elevated') if pct_rank >= 75 else (L("中等", 'moderate') if pct_rank >= 40 else L("低", 'low')))
    stage = (L("上升期", 'rising') if t_rising >= 2 and t_wow >= 5 else (L("下降期", 'declining') if t_falling >= 2 and t_wow <= -5 else L("高原期", 'on a plateau') if lvl in (L("高", 'high'), L("偏高", 'elevated')) else L("平穩期", 'stable') if lvl == L("中等", 'moderate') else L("低度活動", 'quiet')))
    outlook = headline_outlook(sh, fc)
    trend_txt = (L(f"門診類流感就診率較前一週 {t_wow:+.0f}%（{hol_note}）", f"ILI outpatient visit rate {t_wow:+.0f}% from the previous week ({hol_note})") if hol_note else L(f"門診人次較前一週 {wow:+.0f}%", f"outpatient visits {wow:+.0f}% from the previous week"))
    # 「低度活動」只在活動度為低時出現，不再重複寫「活動度低」
    state = (L("處於低度活動", 'is quiet') if stage == L("低度活動", 'quiet')
             else L(f"處於{stage}、活動度{lvl}", f"is {stage} at {'an' if lvl == 'elevated' else 'a'} {lvl} level"))
    headline = (L(f"疫情{state}：{trend_txt}，RODS 急診類流感% {s_rods.iloc[-1]:.1f}%", f"Activity {state}: {trend_txt}, RODS ED ILI% at {s_rods.iloc[-1]:.1f}%")
                + (L("（連續 %d 週高於流行閾值）", ' (at or above the epidemic threshold for %d week(s) in a row)') % above if above else L("（低於流行閾值）", ' (below the epidemic threshold)')) + L(f"；{outlook}，下週續升機率{pct_txt(p_up1)}。", f". {outlook}; probability of a further rise next week {pct_txt(p_up1)}."))
    return {"headline": headline, "current": cur, "outlook": fut, "caveats": cav, "origin_yw": origin, "origin_date": o_date}


# ----------------------------------------------------------------------------- report
def pct_impr(a, b):
    return round(100 * (1 - a / b))


def build_report(bt: dict, latest: dict, meta: dict) -> str:
    t = bt["targets"]["nhi_out_ili"]; post = t["segments"]["post_covid"]; pre = t["segments"]["pre_covid"]
    lb = {x["config"]: x for x in post["leaderboard"]}; lbp = {x["config"]: x for x in pre["leaderboard"]}
    best, zs, naive, ets, sn = lb[t["best"]], lb["tfm_expanding"], lb["naive"], lb["ets"], lb["snaive"]; ma3 = lb["ma3"]
    wh = post["wis_by_h"]; impr = [pct_impr(a, b) for a, b in zip(wh[t["best"]], wh["naive"])]
    impr_zs = [pct_impr(a, b) for a, b in zip(wh[t["best"]], wh["tfm_expanding"])]
    pre_best = pre["leaderboard"][0]
    rods = bt["targets"]["rods_ili_pct"]; rp = {x["config"]: x for x in rods["segments"]["post_covid"]["leaderboard"]}; rbest = rp[rods["best"]]
    er = bt["targets"]["nhi_er_ili"]; ep = {x["config"]: x for x in er["segments"]["post_covid"]["leaderboard"]}; ebest = ep[er["best"]]
    cty = {x["config"]: x for x in bt["groups"]["county"]["segments"]["post_covid"]}; age = {x["config"]: x for x in bt["groups"]["age"]["segments"]["post_covid"]}
    dh = post["dir_hit_by_h"][t["best"]]
    li = {x["key"]: x for x in latest["indicators"]}
    f_out = li["nhi_out_ili"]; f1 = f_out["forecast"]
    gen = meta["generated_at"][:10]
    fmt = lambda v, nd=0: f"{v:,.{nd}f}"
    src_rows = SOURCES
    cov = meta["coverage"]
    data_rows = "".join(L(f"<tr><td>{n}</td><td>{c}</td><td>{g}</td><td class='num'>{cov[k]['first_complete']}–{cov[k]['last_complete']}<br><span style='color:var(--n-500)'>{cov[k]['first_date']} 起至 {cov[k]['last_date']} 當週</span></td></tr>", f"<tr><td>{n}</td><td>{c}</td><td>{g}</td><td class='num'>{cov[k]['first_complete']}–{cov[k]['last_complete']}<br><span style='color:var(--n-500)'>week of {cov[k]['first_date']} to week of {cov[k]['last_date']}</span></td></tr>")
                        for k, n, c, g in src_rows if k in cov)
    html = page_head(L("報告 · 類流感 · 台灣重點傳染病預測", 'Report · Influenza-like illness · Infectious Disease Forecasts for Taiwan'), "flu", "report") + L(f"""<main class="report">
<div class="hero-kicker">EVALUATION REPORT · {gen}</div>
<h1 class="report-title">以 TimesFM 3.0 零樣本預測台灣類流感就診：<em>回測解讀與評估</em></h1>
<p class="lead">資料窗 2016w01–2025w53（522 週），以 2016–2017 為暖機 context，2018w01 起每週一個起點共 {t['n_origins']} 個，預測未來 1–4 週；主要決策依據為 COVID 後（2023–2025）的加權區間分數（WIS）。</p>

<div class="kpi-strip">
  <div class="kpi"><div class="label">最佳設定 WIS（COVID 後，h=1–4）</div><div class="value">{fmt(best['wis'])}</div><div class="sub">{best['label']}</div></div>
  <div class="kpi"><div class="label">相對 last-value naive</div><div class="value">−{round(100*(1-best['rel_naive']))}%</div><div class="sub">1–4 週分別 −{impr[0]}% / −{impr[1]}% / −{impr[2]}% / −{impr[3]}%</div></div>
  <div class="kpi"><div class="label">80% 預測區間涵蓋率</div><div class="value">{best['cov80']:.2f}</div><div class="sub">理想值 0.80；60% 區間 {best['cov60']:.2f}</div></div>
  <div class="kpi"><div class="label">方向命中率（h=1–4）</div><div class="value">{best['dir_hit']:.2f}</div><div class="sub">1 週前 {dh[0]:.2f}，4 週前 {dh[3]:.2f}；naive 退化為 {naive['dir_hit']:.2f}</div></div>
</div>

<section><h2>1. 我們評估了什麼</h2>
<p>目標序列是<strong>全國每週類流感門診就診人次</strong>（健保申報），另以全國類流感急診就診人次、RODS 急診類流感就診百分比、22 縣市與 18 年齡層做延伸驗證。模型是 Google TimesFM 3.0（330M 參數的時間序列基礎模型），<strong>零樣本、未經任何微調</strong>，逐層加入已知未來共變數（春節旗標、平日假日天數、季節相位）、過去共變數（實驗室型別、RODS、重症）與多變量聯合預測。基準模型為 last-value naive、MA3（前 3 週移動平均，2 週以上遞迴代入）、季節性 naive、AutoETS 與 Theta。</p>
<p>評估指標：WIS（由 9 個分位數組成 4 個對稱區間加中位數，越低越好）、MAE、MAPE、MASE、80%/60% 區間涵蓋率、方向命中率、±10% 容忍帶命中率，以及閾值命中率與誤報率（門診人次以第 75 百分位 {fmt(t['threshold'])} 人次為閾值，RODS 急診類流感%以流行閾值 {RTHR:g}% 為閾值）。結果分 COVID 前（2018–2019）、COVID 期（2020–2022）、COVID 後（2023–2025）三段報告，決策看 COVID 後。</p></section>

<section><h2>2. 使用的資料</h2>
<p>五個常規監測來源加上 2025 年起的社區合約實驗室檢測，全部以疾管署疫情週（週日起算）對齊成全國、縣市、年齡層三層週資料面板；回測只用 2016w01–2025w53，即時預測用到各來源最新的完整週。</p>
<table class="tbl compact"><thead><tr><th>來源</th><th>內容</th><th>粒度</th><th>完整週範圍</th></tr></thead><tbody>
{data_rows}
</tbody></table>
<ul class="findings" style="font-size:13.5px">
<li><strong>不完整週自動排除</strong>：各來源最後幾週若低於前 8 週中位數的 60%（重症 50%）視為申報未齊，不進入 context；重症以發病週計，再保守多排除 3 週，RESP_LAB 以檢體收件週計，多排除 1 週。</li>
<li><strong>隱性零值</strong>：NIDDS 為病例列表彙總，沒有病例的週沒有資料列，建面板時補 0。</li>
<li><strong>已知未來共變數</strong>：春節週旗標與每週平日假日天數來自行政機關辦公日曆（`tw_holiday.csv`，至 2027 年底）。</li>
<li><strong>RESP_LAB（社區合約實驗室）</strong>：每週約 250 件檢體的多重 PCR 結果，涵蓋流感、RSV、SARS-CoV-2、hMPV、副流感、鼻病毒、腺病毒、黴漿菌；因 2025 年才開始，不在主回測窗內，另以 2025–2026 年的起點做「過去共變數」實驗（見第 3 節末）。</li>
</ul></section>

<section><h2>3. 主要結果</h2>
<div class="two-col">
<div class="card"><h3>各設定 WIS 依預測週數（COVID 後）</h3><div class="chart-box"><canvas id="c-wis" role="img" aria-label="最佳設定在 1 到 4 週的 WIS 均低於各基準模型"></canvas></div><p class="source">WIS 越低越好；灰色虛線為基準模型。</p></div>
<div class="card"><h3>最佳設定 1 週前預測 vs 實際（2023–2025）</h3><div class="chart-box"><canvas id="c-ts" role="img" aria-label="1 週前預測中位數貼近實際值，80% 區間涵蓋大多數週"></canvas></div><p class="source">虛線為預測中位數，淺綠帶為 80% 預測區間。</p></div>
</div>
<table class="tbl compact"><thead><tr><th>設定</th><th class="num">WIS</th><th class="num">相對 naive</th><th class="num">MAPE %</th><th class="num">MASE</th><th class="num">80% 涵蓋</th><th class="num">方向命中</th><th class="num">閾值命中</th></tr></thead><tbody>
{''.join(f"<tr class='{'best' if x['config']==t['best'] else ''}'><td>{x['label']}</td><td class='num'>{fmt(x['wis'])}</td><td class='num'>{x['rel_naive']:.2f}</td><td class='num'>{x['mape']:.1f}</td><td class='num'>{x['mase']:.2f}</td><td class='num'>{x['cov80']:.2f}</td><td class='num'>{x['dir_hit']:.2f}</td><td class='num'>{x['thr_hit_rate']:.2f}</td></tr>" for x in [best, lb['tfm_cov_cny_hol'], zs, ets, ma3, naive, sn])}
</tbody></table>
<ul class="findings">
<li><strong>零樣本已勝過統計基準。</strong>不加任何共變數的 TimesFM，WIS 比 last-value naive 低 {round(100*(1-zs['rel_naive']))}%、比 MA3（前 3 週移動平均）低 {pct_impr(zs['wis'], ma3['wis'])}%、比 AutoETS 低 {pct_impr(zs['wis'], ets['wis'])}%；季節性 naive 因季節位移與 COVID 斷層幾乎失效（MASE {sn['mase']:.2f}）。</li>
<li><strong>假日天數是最有用的共變數。</strong>加入每週平日假日天數與春節旗標後，1 週前 WIS 再降約 {pct_impr(wh['tfm_cov_cny_hol'][0], wh['tfm_expanding'][0])}%；季節相位 sin/cos、log1p 轉換、對稱平均與滑動視窗都沒有幫助。</li>
<li><strong>多變量聯合預測在較長 horizon 更好。</strong>門診 + 急診 + RODS + 重症四變量聯合加假日共變數是全部 horizon 的最佳設定，相對無共變數 zero-shot 在 1–4 週分別改善 {impr_zs[0]}% / {impr_zs[1]}% / {impr_zs[2]}% / {impr_zs[3]}%。</li>
<li><strong>校準良好。</strong>80% 區間涵蓋率 {best['cov80']:.2f}、60% 涵蓋率 {best['cov60']:.2f}，接近名目值；naive 的區間過窄（{naive['cov80']:.2f}）。</li>
<li><strong>COVID 前也成立。</strong>2018–2019 最佳為 {pre_best['label']}，WIS {fmt(pre_best['wis'])}，相對 naive −{round(100*(1-pre_best['rel_naive']))}%。</li>
<li><strong>延伸驗證。</strong>全國類流感急診就診人次（健保）：最佳設定 {ebest['label']}，WIS {fmt(ebest['wis'])}，相對 naive −{round(100*(1-ebest['rel_naive']))}%，MAPE {ebest['mape']:.1f}%，80% 涵蓋率 {ebest['cov80']:.2f}。RODS 急診類流感%：最佳 WIS {rbest['wis']:.2f} 個百分點，相對 naive −{round(100*(1-rbest['rel_naive']))}%，方向命中率 {rbest['dir_hit']:.2f}，以流行閾值 {RTHR:g}% 計的閾值命中率 {rbest['thr_hit_rate']:.2f}、誤報率 {rbest['thr_false_alarm']:.2f}。22 縣市聯合預測相對逐縣市 naive 為 {cty['mv_cov']['rel_naive']:.2f}，18 年齡層為 {age['mv_cov']['rel_naive']:.2f}。</li>
</ul>
<p class="note"><strong>近兩年加入社區合約實驗室 PCR（RESP_LAB）的實驗。</strong>RESP_LAB 自 2025 年起才有資料，不在主回測窗內，因此另以 2025w09–2026w32 共 78 個起點比較「同一設定加不加 RESP 過去共變數」。結果：以流感陽性數與陽性率（延遲 1 週）為過去共變數，全國類流感門診人次的 1–4 週平均 WIS 比不加共變數的同一設定高 6.5%（7,341 對 6,895），加入所有病原體高 9.2%，3 週平滑或延遲 2 週仍高 6%，併入三變量聯合預測高 2.1%；急診人次高 1.2–2.9%。同一期間 LARS 陽性數作為共變數則大致持平（−0.2% / +1.7%）。原因是該哨點每週約 250 件檢體、流感陽性約 40 件，週間波動大，且與類流感就診的相關為同步而非領先（r ≈ 0.4–0.5）。目前 RESP_LAB 保留在資料面板並用於每週頁的病原體組成判讀，不作為 TimesFM 的共變數；累積兩個以上流感季後再重新評估，或改以其流感占比作為獨立預測目標。</p></section>

<section><h2>4. 怎麼解讀</h2>
<ul class="findings">
<li><strong>1–2 週最可靠。</strong>WIS 隨 horizon 大致線性上升（{fmt(wh[t['best']][0])} → {fmt(wh[t['best']][3])}），方向命中率從 {dh[0]:.2f} 降到 {dh[3]:.2f}。4 週以上的預測應只做規劃參考。</li>
<li><strong>峰值偏保守。</strong>高流行週（實際值在第 75 百分位以上）中位數低估 2–8%（1→4 週）；零樣本模型不知道今年疫苗策略或流行株變化，遇到創新高的季節會慢半拍。</li>
<li><strong>閾值警示可用但需搭配區間。</strong>以第 75 百分位為閾值，1–2 週前的命中率約 0.86–0.90、誤報率約 0.17；建議用「超過閾值的機率」（由 9 個分位數推得）而非中位數單點做警示。</li>
<li><strong>COVID 期的分數不作決策依據。</strong>2020–2022 流感近乎消失，模型在該時期高估 4–12%，但區間涵蓋率仍在 0.75 以上。</li>
</ul></section>

<section><h2>5. 限制與注意事項</h2>
<ul class="findings">
<li>健保申報有回補，最近 1–2 週低報；管線以「低於前 8 週中位數 60%」自動排除不完整週，正式使用時應以首報/終報比值校正。</li>
<li>假日檔到 2027 年底，2028 年起春節週以農曆新年日期外推、平日假日天數假設 5 天；請以官方辦公日曆表延伸後重跑。</li>
<li>TimesFM 3.0 權重授權為非商業、非生產用途；正式上線需改用 2.5（Apache-2.0）或另取授權。</li>
<li>回測資料窗只有十年，最早的起點僅兩季暖機；閾值以整段資料的分位數決定，帶有少量事後資訊。</li>
</ul></section>

<section><h2>6. 建議</h2>
<ul class="findings">
<li>每週固定流程：更新資料 → 建面板 → 以四變量聯合 + 春節 + 假日設定產出 1–4 週預測與分位數 → 發布本站。</li>
<li>發布時同時呈現中位數、80% 區間與「超過閾值的機率」，並註明資料截止週與申報回補風險。</li>
<li>下一步：TimesFM 與 ETS 的簡單集成、健保申報回補校正、季節峰值時間/高度的專門評估，以及微調（2.5 LoRA）是否值得。</li>
</ul></section>

<section><h2>7. 最新預測摘要（起點 {f_out['origin_yw']}，{f_out['origin_date']} 當週）</h2>
<p>全國類流感門診就診人次未來 4 週中位數：{'、'.join(fmt(x['median']) for x in f1)}；第 1 週 80% 區間 {fmt(f1[0]['q10'])}–{fmt(f1[0]['q90'])}{'（春節週）' if f1[0]['cny'] else ''}。完整內容見<a href="index.html">每週預測</a>。</p></section>

<footer class="report-footer">資料：疾病管制署資料開放平台（健保、RODS、NIDDS、實驗室自動通報系統（LARS））。模型：google/timesfm-3.0-pytorch（非商業授權）。產生時間 {meta['generated_at']}。圖表依《疫情資料視覺化指引》v1.1。</footer>
</main>
<script>
document.addEventListener('DOMContentLoaded', async () => {{
  const bt = await (await fetch('data/backtest.json')).json();
  const t = bt.targets['nhi_out_ili']; const seg = t.segments.post_covid;
  const cfgs = [t.best, 'tfm_cov_cny_hol', 'tfm_expanding', 'ets', 'naive', 'snaive'];
  EPI.linesChart(document.getElementById('c-wis'), EPI.byHorizonSeries(seg, cfgs, 'wis_by_h', bt.config_labels), {{yLabel: 'WIS', xLabel: '預測週數（h）', fmt: v => v.toLocaleString('zh-TW', {{maximumFractionDigits: 0}})}});
  EPI.backtestTsChart(document.getElementById('c-ts'), t.timeseries.h1, {{unit: t.unit, decimals: t.decimals}});
}});
</script>
</body></html>""", f"""<main class="report">
<div class="hero-kicker">EVALUATION REPORT · {gen}</div>
<h1 class="report-title">Zero-shot forecasting of influenza-like illness visits in Taiwan with TimesFM 3.0: <em>backtest interpretation and evaluation</em></h1>
<p class="lead">Data window 2016w01–2025w53 (522 weeks), with 2016–2017 as warm-up context and {t['n_origins']} weekly origins from 2018w01, forecasting 1–4 weeks ahead. The main basis for decisions is the weighted interval score (WIS) in the post-COVID period (2023–2025).</p>

<div class="kpi-strip">
  <div class="kpi"><div class="label">Best-setting WIS (post-COVID, h=1–4)</div><div class="value">{fmt(best['wis'])}</div><div class="sub">{best['label']}</div></div>
  <div class="kpi"><div class="label">vs last-value naive</div><div class="value">−{round(100*(1-best['rel_naive']))}%</div><div class="sub">Weeks 1–4: −{impr[0]}% / −{impr[1]}% / −{impr[2]}% / −{impr[3]}%</div></div>
  <div class="kpi"><div class="label">80% prediction interval coverage</div><div class="value">{best['cov80']:.2f}</div><div class="sub">Ideal 0.80; 60% interval {best['cov60']:.2f}</div></div>
  <div class="kpi"><div class="label">Direction hit rate (h=1–4)</div><div class="value">{best['dir_hit']:.2f}</div><div class="sub">{dh[0]:.2f} at 1 week ahead, {dh[3]:.2f} at 4 weeks; naive degenerates to {naive['dir_hit']:.2f}</div></div>
</div>

<section><h2>1. What we evaluated</h2>
<p>The target series is <strong>national weekly influenza-like illness (ILI) outpatient visits</strong> (NHI claims), with extended validation on national ILI ED visits, RODS ED ILI visit percentage, 22 counties/cities and 18 age groups. The model is Google TimesFM 3.0 (a 330M-parameter time-series foundation model), <strong>zero-shot with no fine-tuning</strong>, with known future covariates (Lunar New Year (LNY) flag, weekday holiday days, seasonal phase), past covariates (lab types, RODS, severe cases) and joint multivariate forecasting added layer by layer. Baselines are last-value naive, MA3 (3-week moving average, fed back recursively for 2+ weeks ahead), seasonal naive, AutoETS and Theta.</p>
<p>Metrics: WIS (4 symmetric intervals built from 9 quantiles plus the median; lower is better), MAE, MAPE, MASE, 80%/60% interval coverage, direction hit rate, ±10% tolerance-band hit rate, and threshold hit rate and false-alarm rate (outpatient visits use the 75th percentile, {fmt(t['threshold'])} visits, as the threshold; RODS ED ILI% uses the {RTHR:g}% epidemic threshold). Results are reported for pre-COVID (2018–2019), COVID (2020–2022) and post-COVID (2023–2025) periods, and decisions are based on post-COVID.</p></section>

<section><h2>2. Data used</h2>
<p>Five routine surveillance sources plus contracted community laboratory testing from 2025, all aligned on Taiwan CDC epidemiological weeks (starting Sunday) into a weekly panel at national, county/city and age-group levels; the backtest uses only 2016w01–2025w53, while live forecasts use each source's latest complete week.</p>
<table class="tbl compact"><thead><tr><th>Source</th><th>Content</th><th>Granularity</th><th>Complete-week range</th></tr></thead><tbody>
{data_rows}
</tbody></table>
<ul class="findings" style="font-size:13.5px">
<li><strong>Incomplete weeks excluded automatically</strong>: trailing weeks of each source below 60% (severe cases: 50%) of the median of the previous 8 weeks are treated as incompletely reported and do not enter the context; severe cases are counted by onset week with a further 3 weeks excluded conservatively, and RESP_LAB is counted by specimen-receipt week with 1 extra week excluded.</li>
<li><strong>Implicit zeros</strong>: NIDDS is aggregated from a case list, so weeks without cases have no rows; they are filled with 0 when building the panel.</li>
<li><strong>Known future covariates</strong>: the LNY-week flag and the number of weekday holidays per week come from the government office calendar (`tw_holiday.csv`, through the end of 2027).</li>
<li><strong>RESP_LAB (contracted community laboratories)</strong>: multiplex PCR results on about 250 specimens per week, covering influenza, RSV, SARS-CoV-2, hMPV, parainfluenza, rhinovirus, adenovirus and Mycoplasma; because it started only in 2025, it is outside the main backtest window and was tested separately as a past covariate with 2025–2026 origins (see the end of section 3).</li>
</ul></section>

<section><h2>3. Main results</h2>
<div class="two-col">
<div class="card"><h3>WIS by forecast horizon for each setting (post-COVID)</h3><div class="chart-box"><canvas id="c-wis" role="img" aria-label="The best setting has lower WIS than every baseline at 1 to 4 weeks ahead"></canvas></div><p class="source">Lower WIS is better; grey dashed lines are baseline models.</p></div>
<div class="card"><h3>Best setting, 1-week-ahead forecast vs actual (2023–2025)</h3><div class="chart-box"><canvas id="c-ts" role="img" aria-label="The 1-week-ahead median tracks the actual values closely and the 80% interval covers most weeks"></canvas></div><p class="source">Dashed line = forecast median; light green band = 80% prediction interval.</p></div>
</div>
<table class="tbl compact"><thead><tr><th>Setting</th><th class="num">WIS</th><th class="num">Rel. naive</th><th class="num">MAPE %</th><th class="num">MASE</th><th class="num">80% cov.</th><th class="num">Direction hit</th><th class="num">Threshold hit</th></tr></thead><tbody>
{''.join(f"<tr class='{'best' if x['config']==t['best'] else ''}'><td>{x['label']}</td><td class='num'>{fmt(x['wis'])}</td><td class='num'>{x['rel_naive']:.2f}</td><td class='num'>{x['mape']:.1f}</td><td class='num'>{x['mase']:.2f}</td><td class='num'>{x['cov80']:.2f}</td><td class='num'>{x['dir_hit']:.2f}</td><td class='num'>{x['thr_hit_rate']:.2f}</td></tr>" for x in [best, lb['tfm_cov_cny_hol'], zs, ets, ma3, naive, sn])}
</tbody></table>
<ul class="findings">
<li><strong>Zero-shot already beats the statistical baselines.</strong> TimesFM without any covariates has a WIS {round(100*(1-zs['rel_naive']))}% lower than last-value naive, {pct_impr(zs['wis'], ma3['wis'])}% lower than MA3 (3-week moving average) and {pct_impr(zs['wis'], ets['wis'])}% lower than AutoETS; seasonal naive almost fails because of seasonal shifts and the COVID break (MASE {sn['mase']:.2f}).</li>
<li><strong>Holiday days are the most useful covariate.</strong> Adding weekday holiday days and the LNY flag lowers 1-week-ahead WIS by about another {pct_impr(wh['tfm_cov_cny_hol'][0], wh['tfm_expanding'][0])}%; seasonal phase sin/cos, log1p transforms, symmetric averaging and sliding windows do not help.</li>
<li><strong>Joint multivariate forecasting is better at longer horizons.</strong> The four-variable joint model (outpatient + ED + RODS + severe cases) with holiday covariates is the best setting at every horizon, improving on zero-shot without covariates by {impr_zs[0]}% / {impr_zs[1]}% / {impr_zs[2]}% / {impr_zs[3]}% at 1–4 weeks.</li>
<li><strong>Well calibrated.</strong> 80% interval coverage is {best['cov80']:.2f} and 60% coverage {best['cov60']:.2f}, close to nominal; naive intervals are too narrow ({naive['cov80']:.2f}).</li>
<li><strong>Also holds before COVID.</strong> The best setting for 2018–2019 is “{pre_best['label']}”, with WIS {fmt(pre_best['wis'])}, −{round(100*(1-pre_best['rel_naive']))}% relative to naive.</li>
<li><strong>Extended validation.</strong> National ILI ED visits (NHI): best setting “{ebest['label']}”, WIS {fmt(ebest['wis'])}, −{round(100*(1-ebest['rel_naive']))}% relative to naive, MAPE {ebest['mape']:.1f}%, 80% coverage {ebest['cov80']:.2f}. RODS ED ILI%: best WIS {rbest['wis']:.2f} percentage points, −{round(100*(1-rbest['rel_naive']))}% relative to naive, direction hit rate {rbest['dir_hit']:.2f}, and against the {RTHR:g}% epidemic threshold a threshold hit rate of {rbest['thr_hit_rate']:.2f} and false-alarm rate of {rbest['thr_false_alarm']:.2f}. Joint forecasts for 22 counties/cities score {cty['mv_cov']['rel_naive']:.2f} relative to per-county naive, and {age['mv_cov']['rel_naive']:.2f} for 18 age groups.</li>
</ul>
<p class="note"><strong>Experiment adding contracted community laboratory PCR (RESP_LAB) over the past two years.</strong> RESP_LAB data start only in 2025 and fall outside the main backtest window, so 78 origins from 2025w09 to 2026w32 were used to compare the same setting with and without RESP past covariates. Result: with influenza positives and positivity (1-week lag) as past covariates, the 1–4 week average WIS for national ILI outpatient visits was 6.5% higher than the same setting without covariates (7,341 vs 6,895); adding all pathogens was 9.2% higher, 3-week smoothing or a 2-week lag was still 6% higher, and adding it to the three-variable joint forecast was 2.1% higher; for ED visits it was 1.2–2.9% higher. Over the same period, LARS positives as a covariate were roughly neutral (−0.2% / +1.7%). The reason is that this sentinel tests only about 250 specimens a week with about 40 influenza positives, so week-to-week noise is large, and its correlation with ILI visits is concurrent rather than leading (r ≈ 0.4–0.5). RESP_LAB is currently kept in the data panel and used for the pathogen-composition interpretation on the weekly page, but not as a TimesFM covariate; it will be re-evaluated after two or more influenza seasons have accumulated, or its influenza share used as a separate forecast target.</p></section>

<section><h2>4. How to interpret</h2>
<ul class="findings">
<li><strong>1–2 weeks ahead is most reliable.</strong> WIS rises roughly linearly with horizon ({fmt(wh[t['best']][0])} → {fmt(wh[t['best']][3])}), and the direction hit rate falls from {dh[0]:.2f} to {dh[3]:.2f}. Forecasts 4 or more weeks ahead should be used for planning only.</li>
<li><strong>Peaks are underestimated.</strong> In high-activity weeks (actual values above the 75th percentile) the median is 2–8% low (1→4 weeks); a zero-shot model does not know this year's vaccine strategy or changes in circulating strains, so it lags in record-breaking seasons.</li>
<li><strong>Threshold alerts are usable but should be paired with intervals.</strong> With the 75th percentile as the threshold, the hit rate at 1–2 weeks ahead is about 0.86–0.90 with a false-alarm rate of about 0.17; alerts should use the probability of exceeding the threshold (derived from the 9 quantiles) rather than the median alone.</li>
<li><strong>COVID-period scores are not used for decisions.</strong> Influenza almost disappeared in 2020–2022; the model overestimated by 4–12% in that period, but interval coverage stayed above 0.75.</li>
</ul></section>

<section><h2>5. Limitations and caveats</h2>
<ul class="findings">
<li>NHI claims are backfilled, so the latest 1–2 weeks are under-reported; the pipeline automatically excludes incomplete weeks below 60% of the median of the previous 8 weeks, and operational use should correct with first-report/final-report ratios.</li>
<li>The holiday file runs to the end of 2027; from 2028, the LNY week is extrapolated from the lunar new year date and weekday holiday days are assumed to be 5; extend it with the official office calendar and re-run.</li>
<li>TimesFM 3.0 weights are licensed for non-commercial, non-production use; going live requires switching to 2.5 (Apache-2.0) or obtaining a separate license.</li>
<li>The backtest window covers only ten years, and the earliest origins have only two seasons of warm-up; thresholds are set from quantiles of the whole data window, which carries a small amount of hindsight.</li>
</ul></section>

<section><h2>6. Recommendations</h2>
<ul class="findings">
<li>Fixed weekly pipeline: update data → build panel → produce 1–4 week forecasts and quantiles with the four-variable joint + LNY + holidays setting → publish this site.</li>
<li>When publishing, show the median, the 80% interval and the probability of exceeding the threshold together, and state the data cut-off week and the risk of reporting backfill.</li>
<li>Next steps: a simple TimesFM + ETS ensemble, backfill correction for NHI claims, dedicated evaluation of seasonal peak timing/height, and whether fine-tuning (2.5 LoRA) is worthwhile.</li>
</ul></section>

<section><h2>7. Latest forecast summary (origin {f_out['origin_yw']}, week of {f_out['origin_date']})</h2>
<p>National ILI outpatient visits, 4-week medians: {', '.join(fmt(x['median']) for x in f1)}; week-1 80% interval {fmt(f1[0]['q10'])}–{fmt(f1[0]['q90'])}{' (Lunar New Year week)' if f1[0]['cny'] else ''}. See the <a href="index.html">weekly forecast</a> for full details.</p></section>

<footer class="report-footer">Data: Taiwan CDC Open Data Portal (NHI, RODS, NIDDS, Laboratory Automated Reporting System (LARS)). Model: google/timesfm-3.0-pytorch (non-commercial license). Generated {meta['generated_at']}. Charts follow the Epidemic Data Visualization Guide v1.1.</footer>
</main>
<script>
document.addEventListener('DOMContentLoaded', async () => {{
  const bt = await (await fetch('data/backtest.json')).json();
  const t = bt.targets['nhi_out_ili']; const seg = t.segments.post_covid;
  const cfgs = [t.best, 'tfm_cov_cny_hol', 'tfm_expanding', 'ets', 'naive', 'snaive'];
  EPI.linesChart(document.getElementById('c-wis'), EPI.byHorizonSeries(seg, cfgs, 'wis_by_h', bt.config_labels), {{yLabel: 'WIS', xLabel: 'Forecast horizon (weeks)', fmt: v => v.toLocaleString('en-US', {{maximumFractionDigits: 0}})}});
  EPI.backtestTsChart(document.getElementById('c-ts'), t.timeseries.h1, {{unit: t.unit, decimals: t.decimals}});
}});
</script>
</body></html>""")
    return html


def build_method(bt: dict, latest: dict, meta: dict) -> str:
    """docs/flu/method.html：預測目標、資料、模型設定、閾值、讀法、限制（數字取自 meta / latest / backtest）。"""
    cov = meta["coverage"]; li = {x["key"]: x for x in latest["indicators"]}; comb = latest.get("combined")
    t = bt["targets"]["nhi_out_ili"]; seg = {x["config"]: x for x in t["segments"]["post_covid"]["leaderboard"]}; best = seg[t["best"]]
    rng = lambda k: f"{cov[k]['first_complete']}–{cov[k]['last_complete']}" if k in cov else "—"
    ind_rows = ([[L("<b>門急診合計</b>（總覽主指標）", '<b>Outpatient + ED</b> (main indicator on the overview)'), L("健保類流感門診 + 急診就診人次", 'NHI ILI outpatient + ED visits'), comb["config"] if comb else "—", comb["origin_yw"] if comb else "—"]] if comb else []) + [
        [IND[k]["label"], IND[k]["source"], li[k]["config"], li[k]["origin_yw"]] for k in ["nhi_out_ili", "nhi_er_ili", "rods_ili_pct", "nidds_severe"] if k in li]
    s1 = (table([L("指標", 'Indicator'), L("來源", 'Source'), L("預測設定", 'Forecast setting'), L("最新起點", 'Latest origin')], ind_rows) +
          L('<p class="source">類流感 = 健保申報 ICD 48X（流感樣疾病）就診；門急診合計是首頁與總覽卡片使用的主指標，由門診與急診兩個聯合預測相加。</p>', '<p class="source">ILI = visits with NHI claims code ICD 48X (influenza-like illness). Outpatient + ED is the main indicator used on the forecast page and the overview card; it is the sum of the outpatient and ED joint forecasts. LNY = Lunar New Year; ED = emergency department.</p>'))
    s2 = (table([L("來源", 'Source'), L("內容", 'Content'), L("粒度", 'Granularity'), L("完整週範圍", 'Complete-week range')], [[n, c, g, rng(k)] for k, n, c, g in SOURCES]) + ul([
        L("以疾管署疫情週（週日起算）對齊成全國、縣市、年齡層三層週資料面板；健保、RODS、NIDDS、LARS 為使用者手動提供的內部檔，RESP_LAB 每週自 NIDSS 網站抓取。", 'All sources are aligned on Taiwan CDC epidemiological weeks (starting Sunday) into a weekly panel at national, county/city and age-group levels. NHI, RODS, NIDDS and LARS are internal files supplied manually; RESP_LAB is downloaded weekly from the NIDSS website.'),
        L("<b>不完整週自動排除</b>：本週尚未結束的週一律不用；最後幾週若低於前 8 週中位數的 60%（重症 50%）視為申報未齊。重症以發病週計，再保守多排除 3 週；RESP_LAB 以檢體收件週計，多排除 1 週。", '<b>Incomplete weeks excluded automatically</b>: a week that has not ended is never used; trailing weeks below 60% (severe cases: 50%) of the median of the previous 8 weeks are treated as incompletely reported. Severe cases are counted by onset week and a further 3 weeks are excluded conservatively; RESP_LAB is counted by specimen-receipt week and 1 extra week is excluded.'),
        L("<b>最新週驟降檢查</b>：健保門診、急診與 RODS 的最新週總就診人次若低於前 4 週中位數的 85%，該週有假日或停班停課日（如颱風）時視為真實下降並保留，否則暫停使用並查原因（資料傳輸不完整等）。颱風停班停課日不在官方假日表，另記於 data/closures.csv 並計入假日天數共變數。", '<b>Sudden-drop check for the latest week</b>: if total visits for NHI outpatient, ED or RODS in the latest week fall below 85% of the median of the previous 4 weeks, the drop is treated as real and kept when the week contains a holiday or a work/school closure day (e.g. a typhoon); otherwise the week is held back and the cause investigated (e.g. incomplete data transfer). Typhoon closure days are not in the official holiday calendar; they are recorded separately in data/closures.csv and counted in the holiday-days covariate.'),
        L("<b>隱性零值</b>：NIDDS 為病例列表彙總，沒有病例的週補 0。", '<b>Implicit zeros</b>: NIDDS is aggregated from a case list, so weeks without cases are filled with 0.'),
        L("<b>已知未來共變數</b>：春節週旗標與每週平日假日天數，取自行政機關辦公日曆（tw_holiday.csv），加上颱風等全國性停班停課日（data/closures.csv）。", '<b>Known future covariates</b>: the LNY-week flag and the number of weekday holidays per week, from the government office calendar (tw_holiday.csv), plus nationwide work/school closure days such as typhoons (data/closures.csv).')]))
    s3 = table([L("項目", 'Item'), L("設定", 'Setting')], [
        [L("模型", 'Model'), L("Google TimesFM 3.0（330M 參數時間序列基礎模型），零樣本、未微調；Apple Silicon 以 MLX 後端執行", 'Google TimesFM 3.0 (330M-parameter time-series foundation model), zero-shot, no fine-tuning; run with the MLX backend on Apple Silicon')],
        ["context", L("擴張視窗，自 2016w01 起至各指標最新完整週；聯合預測截到所有成員共同的最新完整週", 'Expanding window from 2016w01 to each indicator’s latest complete week; joint forecasts are truncated to the latest complete week common to all members')],
        [L("預測", 'Forecast'), L("未來 1–4 週，每週輸出中位數與 9 個分位數（q10–q90）", '1–4 weeks ahead; each week outputs the median and 9 quantiles (q10–q90)')],
        [L("每週流程設定", 'Weekly pipeline setting'), L("門診、急診、RODS 三變量聯合 + 春節旗標 + 假日天數；RODS 急診類流感% 與重症為單變量 + 同樣共變數", 'Three-variable joint (outpatient, ED, RODS) + LNY flag + holiday days; RODS ED ILI% and severe cases are univariate with the same covariates')],
        [L("門急診合計", 'Outpatient + ED'), L("門診與急診兩個聯合預測相加；分位數同向相加（q10+q10 … q90+q90），等同假設兩者完全同步，區間偏保守", 'Sum of the outpatient and ED joint forecasts; quantiles added level by level (q10+q10 … q90+q90), which assumes the two move in perfect lockstep, so the interval is conservative')],
        [L("回測最佳設定", 'Best backtest setting'), L(f"{best['label']}（COVID 後 2023–2025 的 WIS 為 last-value naive 的 {best['rel_naive']:.2f}）；每週流程因重症通報落後 3 週，改用不含重症的三變量以保持時效", f"{best['label']} (post-COVID 2023–2025 WIS is {best['rel_naive']:.2f} of last-value naive); because severe-case reporting lags 3 weeks, the weekly pipeline uses the three-variable model without severe cases to stay timely")],
        [L("回測", 'Backtest'), L(f"資料窗 2016w01–2025w53，暖機 104 週，起點 2018w01 起每週一個共 {t['n_origins']} 個，h = 1–4；分 COVID 前／期／後三段", f"Data window 2016w01–2025w53, 104-week warm-up, {t['n_origins']} weekly origins from 2018w01, h = 1–4; split into pre-COVID / COVID / post-COVID periods")],
        [L("基準模型", 'Baseline models'), L("last-value naive、MA3、季節性 naive、AutoETS、Theta", 'last-value naive, MA3, seasonal naive, AutoETS, Theta')]])
    s4 = ul([L(f"<b>RODS 急診類流感就診百分比的流行閾值 {RTHR:g}%</b>（使用者指定，對應疾管署發布流行期的判定）。每週頁與 4 週內超過閾值機率都以此計算；扇形圖上的紅色虛線即此閾值。", f"<b>The epidemic threshold for RODS ED ILI visit percentage is {RTHR:g}%</b> (specified by the project owner, corresponding to Taiwan CDC’s declaration of the epidemic period). The weekly page and the probability of exceeding the threshold within 4 weeks both use it; the red dashed line on the fan charts is this threshold."),
             L("健保門診與急診人次沒有官方閾值；回測的閾值命中率以資料窗內實際值的第 75 百分位計算，只作評估用。", 'NHI outpatient and ED visits have no official threshold; the backtest’s threshold hit rate uses the 75th percentile of observed values in the data window, for evaluation only.')])
    s5 = ul(reading_items(THRESHOLD_PROB_LINE + L(f" 類流感以 RODS 急診類流感% 對 {RTHR:g}% 計算。", f" For ILI, the calculation uses RODS ED ILI% against {RTHR:g}%.")))
    s6 = ul([L("健保申報有回補，最近 1–2 週的觀測值日後可能上修；正式使用時應以首報／終報比值校正。", 'NHI claims are backfilled, so observations for the latest 1–2 weeks may be revised upward; operational use should correct with first-report/final-report ratios.'),
             L("回測顯示高流行週的中位數偏低 2–8%；零樣本模型不知道當季疫苗策略或流行株變化，遇到創新高的季節會慢半拍，上升期請參考區間上緣。", 'The backtest shows the median runs 2–8% low in high-activity weeks; a zero-shot model does not know the season’s vaccine strategy or changes in circulating strains, so it lags in record-breaking seasons. During a rise, refer to the upper end of the interval.'),
             L("回測只用 2016–2025 十年資料；閾值命中率所用的第 75 百分位帶有少量事後資訊。", 'The backtest uses only ten years of data (2016–2025); the 75th percentile used for the threshold hit rate carries a small amount of hindsight.'),
             L("假日表需每年延伸；未延伸的年份春節週以農曆新年日期外推。", 'The holiday calendar must be extended each year; for years not yet covered, the LNY week is extrapolated from the lunar new year date.'),
             L("TimesFM 3.0 權重為非商業、非生產用途授權；正式部署需改用 2.5（Apache-2.0）或另取授權。", 'TimesFM 3.0 weights are licensed for non-commercial, non-production use; operational deployment requires switching to 2.5 (Apache-2.0) or obtaining a separate license.')])
    return method_page("flu", L("方法 · 類流感 · 台灣重點傳染病預測", 'Methods · Influenza-like illness · Infectious Disease Forecasts for Taiwan'), "Method", L("類流感預測的方法與資料", 'Methods and data for the influenza-like illness forecasts'),
                       L("說明每週類流感預測用了哪些資料、模型怎麼設定、閾值怎麼定，以及預測輸出該怎麼讀。回測成績見<a href=\"backtest.html\">回測</a>，完整解讀見<a href=\"report.html\">報告</a>。", 'What data the weekly influenza-like illness (ILI) forecasts use, how the model is configured, how thresholds are set, and how to read the forecast output. Backtest results are on the <a href="backtest.html">Backtest</a> page and the full interpretation is in the <a href="report.html">Report</a>.'),
                       [(L("預測目標與指標", 'Forecast targets and indicators'), "Targets", s1), (L("資料來源與完整週", 'Data sources and complete weeks'), "Data", s2), (L("模型與設定", 'Model and settings'), "Model", s3),
                        (L("閾值與流行期", 'Thresholds and epidemic periods'), "Thresholds", s4), (L("預測輸出怎麼讀", 'How to read the forecasts'), "How to read", s5), (L("限制", 'Limitations'), "Limitations", s6)],
                       L(f"資料：疾病管制署（健保申報、RODS、NIDDS、實驗室自動通報系統 LARS、社區合約實驗室 RESP_LAB）。模型：{meta['model']['checkpoint']}（{meta['model']['license']}）。產生時間 {meta['generated_at']}。", f"Data: Taiwan Centers for Disease Control (NHI claims, RODS, NIDDS, Laboratory Automated Reporting System LARS, contracted community laboratories RESP_LAB). Model: {meta['model']['checkpoint']} ({meta['model']['license']}). Generated {meta['generated_at']}."))


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    nat = load_national()
    cov = json.loads((PROCESSED_DIR / "coverage.json").read_text(encoding="utf-8"))
    now = dt.datetime.now().astimezone().isoformat(timespec="minutes")
    latest = build_latest(nat); latest["generated_at"] = now
    rods = next(i for i in latest["indicators"] if i["key"] == "rods_ili_pct")
    latest["threshold_outlook"] = threshold_outlook(rods["raw"]["forecast"], RTHR, rods["raw"]["last_observed"], L("RODS 急診類流感%", 'RODS ED ILI%'), L(f"流行閾值 {RTHR:g}%", f"Epidemic threshold {RTHR:g}%"), "%", 1)
    latest["narrative"] = build_narrative(nat, latest)
    drop_raw(latest)
    try:
        if EN:   # the Chinese build runs first; relabel what it published
            bt = relabel_backtest(json.loads((ROOT / "docs/flu/data/backtest.json").read_text(encoding="utf-8")), IND, CONFIG_LABELS, SEG_LABELS, threshold_note)
            relabel_groups(bt["groups"])
        else:
            bt = build_backtest(); bt["generated_at"] = now
    except FileNotFoundError as e:
        # Backtest parquet files are not in git and only change when a backtest is re-run;
        # a weekly update on a fresh clone keeps the published backtest.json as is.
        bt = json.loads((DATA / "backtest.json").read_text(encoding="utf-8"))
        print(f"backtest parquet missing ({Path(e.filename).name}); reusing docs/flu/data/backtest.json from {bt.get('generated_at')}")
    meta = {"generated_at": now, "coverage": {k: {"first_complete": v["first_complete"], "last_complete": v["last_complete"],
                                                  "first_date": ds(v["first_complete"]), "last_date": ds(v["last_complete"])} for k, v in cov.items()},
            "backtest_window": {"start": "201601", "end": "202553", "weeks": 522, "warmup": 104, "origins": bt["targets"]["nhi_out_ili"]["n_origins"]},
            "model": {"name": "TimesFM 3.0", "checkpoint": "google/timesfm-3.0-pytorch", "license": L("timesfm-non-commercial-license-v1.0（非商業、非生產用途）", 'timesfm-non-commercial-license-v1.0: non-commercial, non-production use')},
            "best_config": bt["targets"]["nhi_out_ili"]["best"], "best_label": bt["targets"]["nhi_out_ili"]["best_label"]}
    (DATA / "latest.json").write_text(json.dumps(latest, ensure_ascii=False), encoding="utf-8")
    (DATA / "backtest.json").write_text(json.dumps(bt, ensure_ascii=False), encoding="utf-8")
    (DATA / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    (DOCS / "report.html").write_text(build_report(bt, latest, meta), encoding="utf-8")
    (DOCS / "method.html").write_text(build_method(bt, latest, meta), encoding="utf-8")
    (ROOT / "docs" / ".nojekyll").write_text("", encoding="utf-8")
    sizes = {p.name: p.stat().st_size // 1024 for p in DATA.glob("*.json")}
    print("site data written:", sizes, "KB; report.html", (DOCS / "report.html").stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
