"""Build the enterovirus pages of the GitHub Pages site (docs/ev/): data JSON, rule-based narrative, report.
With FT_LANG=en (run after the Chinese build) the same pages go to docs/en/ev/ in English."""
from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pandas as pd

from forecast_teller.backtest import SEGMENTS, segment_of
from forecast_teller.covariates import holiday_weekly
from forecast_teller.outlook import path_shape, shape_text, headline_outlook
from forecast_teller.threshold_probs import drop_raw, flag_threshold, raw_forecast, threshold_outlook
from forecast_teller.i18n import EN, L, days, drop_zh, ordinal
from forecast_teller.site_common import THRESHOLD_PROB_LINE, method_page, od_source, page_head, reading_items, relabel_backtest, site_root, table, ul
from forecast_teller.weeks import week_start

from . import OUTPUT_DIR, PROCESSED_DIR, REPO
from .covariates import school_calendar
from .panel import load_national
from .thresholds import RULE_TEXT, epidemic_flags, load_thresholds, periods, threshold_for

DOCS_DIR = site_root(REPO) / "ev"; DATA = DOCS_DIR / "data"; BT = OUTPUT_DIR / "backtest"; LATEST = OUTPUT_DIR / "latest"
PRIMARY = "ev_oe"
IND = {
    "ev_oe": {"label": L("全國腸病毒門急診就診人次（健保門診 + RODS 急診）", 'National enterovirus outpatient + ED visits (NHI outpatient + RODS ED)'), "short": L("門急診合計", 'Outpatient + ED'), "unit": L("人次", 'visits'), "decimals": 0,
              "source": L("健保申報門診腸病毒就診人次（疾管署資料開放平台）+ RODS 急診腸病毒就診人次（急診部分暫以 RODS 代替）", 'NHI claims, enterovirus outpatient visits (Taiwan CDC Open Data Portal) + RODS enterovirus ED visits (RODS stands in for the ED component)')},
    "ev_out": {"label": L("全國腸病毒健保門診就診人次", 'National enterovirus NHI outpatient visits'), "short": L("門診", 'Outpatient'), "unit": L("人次", 'visits'), "decimals": 0, "source": L("健保申報（疾管署資料開放平台）", 'NHI claims (Taiwan CDC Open Data Portal)')},
    "ev_rods": {"label": L("RODS 急診腸病毒就診人次", 'RODS ED enterovirus visits'), "short": L("RODS 急診", 'RODS ED'), "unit": L("人次", 'visits'), "decimals": 0, "source": L("即時疫情監視及預警系統 RODS（資料開放平台）", 'Real-time Outbreak and Disease Surveillance (RODS) (Open Data Portal)')},
    "ev_out_rate": {"label": L("健保門診腸病毒就診率（每千門診人次）", 'NHI outpatient enterovirus visit rate (per 1,000 outpatient visits)'), "short": L("門診就診率", 'Outpatient visit rate'), "unit": "‰", "decimals": 2,
                    "source": L("健保門診腸病毒就診人次 ÷ 健保門診就診總人次 × 1,000（同一開放資料檔）", 'NHI outpatient enterovirus visits ÷ total NHI outpatient visits × 1,000 (same open-data file)')},
}
CONFIG_LABELS = {
    "snaive": L("季節性 naive（去年同週）", 'Seasonal naive (same week last year)'), "naive": "last-value naive", "ma3": L("MA3（前 3 週移動平均）", 'MA3 (3-week moving average)'), "ets": "AutoETS", "theta": "Theta",
    "tfm_expanding": L("TimesFM zero-shot（無共變數）", 'TimesFM zero-shot (no covariates)'), "tfm_expanding_log1p": L("TimesFM（log1p）", 'TimesFM (log1p)'), "tfm_expanding_sym": L("TimesFM（對稱平均）", 'TimesFM (symmetric averaging)'),
    "tfm_slide156": L("TimesFM（滑動 156 週）", 'TimesFM (sliding 156 weeks)'), "tfm_slide260": L("TimesFM（滑動 260 週）", 'TimesFM (sliding 260 weeks)'),
    "tfm_cov_school": L("TimesFM + 學校行事曆", 'TimesFM + school calendar'), "tfm_cov_hol": L("TimesFM + 假日天數", 'TimesFM + holiday days'), "tfm_cov_cny_hol": L("TimesFM + 春節 + 假日", 'TimesFM + LNY + holidays'),
    "tfm_cov_school_hol": L("TimesFM + 學校行事曆 + 假日", 'TimesFM + school calendar + holidays'), "tfm_cov_school_hol_log1p": L("TimesFM + 學校行事曆 + 假日（log1p）", 'TimesFM + school calendar + holidays (log1p)'),
    "tfm_cov_season2": L("TimesFM + 雙諧波季節相位", 'TimesFM + two-harmonic seasonal phase'), "tfm_cov_season2_school_hol": L("TimesFM + 雙諧波季節 + 學校行事曆 + 假日", 'TimesFM + two-harmonic season + school calendar + holidays'),
    "tfm_cov_season_school_hol": L("TimesFM + 單諧波季節 + 學校行事曆 + 假日", 'TimesFM + one-harmonic season + school calendar + holidays'),
    "tfm_mv_rods": L("二變量聯合（+ RODS）+ 學校行事曆 + 假日", 'Two-variable joint (+ RODS) + school calendar + holidays'), "tfm_mv_rods_inp": L("三變量聯合（+ RODS + 住院）+ 學校行事曆 + 假日", 'Three-variable joint (+ RODS + inpatient) + school calendar + holidays'),
    "tfm_mv_rods_inp_log1p": L("三變量聯合（+ RODS + 住院）+ 學校行事曆 + 假日（log1p）", 'Three-variable joint (+ RODS + inpatient) + school calendar + holidays (log1p)'),
    "tfm_po_rods": L("TimesFM + RODS（過去共變數）+ 學校行事曆 + 假日", 'TimesFM + RODS (past covariate) + school calendar + holidays'), "tfm_po_rods_inp": L("TimesFM + RODS + 住院（過去共變數）+ 學校行事曆 + 假日", 'TimesFM + RODS + inpatient (past covariates) + school calendar + holidays'),
    "tfm_mv_all": L("多變量聯合（門診/RODS/住院）+ 學校行事曆 + 假日", 'Multivariate joint (outpatient/RODS/inpatient) + school calendar + holidays'),
    "tfm_mv_out_rods": L("三變量聯合（門急診合計 + 門診 + RODS）+ 學校行事曆 + 假日", 'Three-variable joint (outpatient + ED, outpatient, RODS) + school calendar + holidays'),
    "tfm_mv_out_rods_inp": L("四變量聯合（門急診合計 + 門診 + RODS + 住院）+ 學校行事曆 + 假日", 'Four-variable joint (outpatient + ED, outpatient, RODS, inpatient) + school calendar + holidays'),
    "tfm_mv_out_rods_inp_log1p": L("四變量聯合（門急診合計 + 門診 + RODS + 住院）+ 學校行事曆 + 假日（log1p）", 'Four-variable joint (outpatient + ED, outpatient, RODS, inpatient) + school calendar + holidays (log1p)'),
}
SEG_LABELS = {"post_covid": L("COVID 後（2023–2025）", 'Post-COVID (2023–2025)'), "pre_covid": L("COVID 前（2018–2019）", 'Pre-COVID (2018–2019)'), "covid": L("COVID 期（2020–2022）", 'COVID period (2020–2022)'), "all": L("全期（2018–2025）", 'Full period (2018–2025)')}
BASELINES = {"snaive", "naive", "ma3", "ets", "theta"}
TAGS = {"ev_oe": ["baselines_ev_oe", "core_ev_oe", "stats_ev_oe"],
        "ev_out": ["baselines_ev_out", "layer1_ev_out", "layer2_ev_out", "layer3_ev_out", "stats_ev_out"],
        "ev_out_rate": ["rate_ev_out_rate"]}
# 疾管署新聞稿公布的「門急診就診人次」（首報值），用來校驗「門診 + RODS」合成指標
OFFICIAL = {"201617": 11174, "202317": 10230, "202318": 11252, "202335": 12366, "202336": 12163, "202339": 12463, "202340": 12643,
            "202418": 16564, "202419": 17895, "202449": 22279, "202450": 17508, "202546": 11223, "202620": 5153, "202621": 5573,
            "202635": 8641, "202636": 10203}


def r(x, nd=3):
    return None if x is None or pd.isna(x) else round(float(x), nd)


def ds(yw: str) -> str:
    return str(week_start(str(yw)).date())


# ----------------------------------------------------------------------------- latest
def build_latest(nat: pd.DataFrame, config_labels: dict[str, str]) -> dict:
    joint = pd.read_csv(LATEST / "latest_forecast_joint.csv", dtype={"origin_yw": str, "target_yw": str})
    uni = pd.read_csv(LATEST / "latest_forecast.csv", dtype={"origin_yw": str, "target_yw": str})
    thr_tab = load_thresholds()
    out = []
    for key in ["ev_oe", "ev_out", "ev_rods", "ev_out_rate"]:
        src = joint if key in set(joint.target) else uni
        rows = src[src.target == key].sort_values("h")
        if rows.empty:
            continue
        origin = str(rows.origin_yw.iloc[0])
        hist = nat[key].dropna().loc[:origin].iloc[-130:]
        tw = [str(w) for w in rows.target_yw]
        nd = IND[key]["decimals"]
        history = [{"yw": w, "date": ds(w), "y": r(v, nd)} for w, v in hist.items()]
        forecast = []
        for _, x in rows.iterrows():
            w = str(x.target_yw)
            forecast.append({"yw": w, "date": ds(w), "h": int(x.h), "median": r(x["median"], nd),
                             **{f"q{q}": r(x[f"q{q}"], nd) for q in range(10, 100, 10)},
                             "cny": int(x.cny), "holiday_days": int(x.holiday_days), "summer_break": int(x.summer_break),
                             "winter_break": int(x.winter_break), "reopen": int(x.reopen),
                             "observed": r(nat[key].get(w, np.nan), nd), "threshold": threshold_for(w, thr_tab) if key == PRIMARY else None})
        extra = {}
        if key == PRIMARY:
            thr = threshold_for(tw[0], thr_tab)
            extra = {"threshold": thr, "threshold_label": L(f"流行閾值 {thr:,.0f} 人次（{tw[0][:4]} 年）", f"Epidemic threshold {thr:,.0f} visits ({tw[0][:4]})")}
        out.append({"key": key, **IND[key], "config": config_labels.get(key, ""), "mode": str(rows["mode"].iloc[0]), "origin_yw": origin,
                    "origin_date": ds(origin), "last_observed": r(nat[key].loc[origin], nd), "history": history, "forecast": forecast,
                    "raw": raw_forecast(rows, nat[key].loc[origin]), **extra})
        if extra:
            flag_threshold(out[-1])
    # epidemic-period status from the rule
    oe = nat[PRIMARY].dropna()
    fl = epidemic_flags(oe)
    per = periods(fl)
    status = {"in_period": bool(fl["in_period"].iloc[-1]), "week": str(oe.index[-1]), "threshold": float(fl["thr"].iloc[-1]),
              "periods": [{"start": a, "end": b} for a, b in per[-6:]], "rule": RULE_TEXT,
              "thresholds_by_year": {str(y): float(v) for y, v in load_thresholds()["threshold"].items()}}
    return {"indicators": out, "status": status}


# ----------------------------------------------------------------------------- narrative
def prob_ge(f: dict, thr: float) -> float:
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


def build_narrative(nat: pd.DataFrame, latest: dict, calib: dict) -> dict:
    li = {x["key"]: x for x in latest["indicators"]}
    oe, out, rods = li["ev_oe"], li["ev_out"], li["ev_rods"]
    st = latest["status"]
    origin = oe["origin_yw"]; o_date = oe["origin_date"]; thr = st["threshold"]
    s_oe = nat["ev_oe"].dropna().loc[:origin]; s_out = nat["ev_out"].dropna().loc[:origin]
    s_rods = nat["ev_rods"].dropna().loc[:origin]; s_rate = nat["ev_out_rate"].dropna().loc[:origin]; s_inp = nat["ev_inp"].dropna().loc[:origin]
    yr = int(origin[:4])
    fmt0 = lambda v: f"{v:,.0f}"
    cur, fut, cav = [], [], []

    # --- current: composite indicator vs threshold
    wow = 100 * (s_oe.iloc[-1] / s_oe.iloc[-2] - 1); w3 = 100 * (s_oe.iloc[-1] / s_oe.iloc[-4] - 1)
    rising = consecutive(s_oe.diff().dropna(), lambda d: d > 0); falling = consecutive(s_oe.diff().dropna(), lambda d: d < 0)
    yrs = pd.Series(nat.index.str[:4].astype(int), index=nat.index)
    same = nat[(nat.index.str[4:] == origin[4:]) & yrs.between(yr - 3, yr - 1)]["ev_oe"].dropna()
    hist = s_oe.loc["201601":]; pct_rank = 100 * (hist < s_oe.iloc[-1]).mean()
    fl_all = epidemic_flags(s_oe)
    above = consecutive(fl_all["in_period"], lambda v: bool(v)); below = consecutive(fl_all["in_period"], lambda v: not v)
    above_thr = consecutive(s_oe, lambda v: v >= thr)
    txt = (L(f"全國腸病毒門急診就診人次（門診 + RODS 急診）{origin}（{o_date} 起）為 {fmt0(s_oe.iloc[-1])} 人次，"
           f"較前一週{trend_word(wow)}（{wow:+.1f}%），較 3 週前 {w3:+.0f}%", f"National enterovirus outpatient + ED visits (outpatient + RODS ED) in week {origin} (week of {o_date}): {fmt0(s_oe.iloc[-1])}, "
           f"{trend_word(wow)} from the previous week ({wow:+.1f}%), {w3:+.0f}% from 3 weeks earlier"))
    if rising >= 2: txt += L(f"，已連續 {rising} 週上升", f", and up for {rising} consecutive weeks")
    elif falling >= 2: txt += L(f"，已連續 {falling} 週下降", f", and down for {falling} consecutive weeks")
    if len(same):
        txt += L(f"；為前三年同一週平均（{fmt0(same.mean())}）的 {s_oe.iloc[-1] / same.mean():.1f} 倍，在 2016 年以來所有週中位於第 {pct_rank:.0f} 百分位", f"; {s_oe.iloc[-1] / same.mean():.1f} times the same-week average of the previous three years ({fmt0(same.mean())}), at the {ordinal(pct_rank)} percentile of all weeks since 2016")
    txt += L(f"。{yr} 年流行閾值為 {fmt0(thr)} 人次，", f". The {yr} epidemic threshold is {fmt0(thr)} visits; ")
    if st["in_period"]:
        txt += L(f"目前處於流行期第 {above} 週（依規則：{'已連續 %d 週高於閾值' % above_thr if above_thr else '上週低於閾值 1 週，尚未脫離'}）。", f"currently in week {above} of the epidemic period (under the rule: {'at or above the threshold for ' + days(above_thr, 'consecutive week') if above_thr else 'below the threshold for 1 week, so the period has not yet ended'}).")
    else:
        gap = thr - s_oe.iloc[-1]
        txt += L(f"目前未達閾值（差 {fmt0(gap)} 人次，{100 * gap / thr:.0f}%），依規則已連續 {below} 週為非流行期。", f"activity is currently below it (by {fmt0(gap)} visits, {100 * gap / thr:.0f}%), and under the rule this is the {ordinal(below)} consecutive non-epidemic week.") if gap > 0 else L("本週已達閾值。", 'the threshold was reached this week.')
    cur.append(txt)
    # --- current: outpatient & RODS
    o_wow = 100 * (s_out.iloc[-1] / s_out.iloc[-2] - 1); r_wow = 100 * (s_rods.iloc[-1] / s_rods.iloc[-2] - 1)
    q_wow = 100 * (s_rate.iloc[-1] / s_rate.iloc[-2] - 1)
    cur.append(L(f"健保門診 {fmt0(s_out.iloc[-1])} 人次（較前一週 {o_wow:+.1f}%），就診率每千門診人次 {s_rate.iloc[-1]:.2f}（{q_wow:+.1f}%）；"
               f"RODS 急診腸病毒 {fmt0(s_rods.iloc[-1])} 人次（{r_wow:+.1f}%）。住院 {fmt0(s_inp.iloc[-1])} 人次。", f"NHI outpatient {fmt0(s_out.iloc[-1])} visits ({o_wow:+.1f}% from the previous week); visit rate {s_rate.iloc[-1]:.2f} per 1,000 outpatient visits ({q_wow:+.1f}%); "
               f"RODS ED enterovirus {fmt0(s_rods.iloc[-1])} visits ({r_wow:+.1f}%). Inpatient {fmt0(s_inp.iloc[-1])} admissions."))
    # --- current: age & school context
    age = pd.read_parquet(PROCESSED_DIR / "age_nhi_weekly.parquet")
    a = age[age.yw == origin].set_index("age")["ev_out"]; a4 = age[age.yw == s_out.index[-5]].set_index("age")["ev_out"] if len(s_out) > 5 else a
    tot = a.sum()
    if tot > 0:
        parts = [L(f"{g} 歲 {100 * a.get(g, 0) / tot:.0f}%（4 週變化 {100 * (a.get(g, 0) / max(a4.get(g, 1), 1) - 1):+.0f}%）", f"{g.replace('~', '–')} years {100 * a.get(g, 0) / tot:.0f}% (4-week change {100 * (a.get(g, 0) / max(a4.get(g, 1), 1) - 1):+.0f}%)") for g in ["0~2", "3~6", "7~12"]]
        cur.append(L("門診年齡分布：", 'Outpatient age distribution: ') + L("、", ', ').join(parts) + L("。", '.'))
    sc = school_calendar([origin]).iloc[0]
    if sc.reopen:
        cur.append(L("本週為開學後前兩週，歷史上開學後 3–4 週腸病毒就診人次每週平均上升 3–7%。", 'This week is in the first two weeks of term; historically, enterovirus visits rise by an average of 3–7% per week in the 3–4 weeks after school starts.'))
    elif sc.summer_break:
        cur.append(L("本週在暑假期間，歷史上暑假前半就診人次每週平均下降 5–6%。", 'This week is in the summer break; historically, visits fall by an average of 5–6% per week in the first half of the summer break.'))
    elif sc.winter_break:
        cur.append(L("本週在寒假期間，歷史上寒假與春節後就診人次每週下降 10–15%。", 'This week is in the winter break; historically, visits fall by 10–15% per week during the winter break and after Lunar New Year.'))
    # --- outlook
    fc = oe["forecast"]; meds = [f["median"] for f in fc]; last = oe["last_observed"]
    raw = oe["raw"]["forecast"]; raw_meds = [x["median"] for x in raw]   # unrounded, for threshold comparisons
    probs = [prob_ge(x, f["threshold"] or thr) for f, x in zip(fc, raw)]
    p_up1 = prob_ge(fc[0], last)
    sh = path_shape(last, meds)
    shape = shape_text(sh, fc, meds, fmt0, L("人次", 'visits'))
    fut.append(L(f"門急診合計：{shape}。下週高於本週的機率{pct_txt(p_up1)}，第 1 週 80% 區間 {fmt0(fc[0]['q10'])}–{fmt0(fc[0]['q90'])} 人次。", f"Outpatient + ED: {shape}. Probability that next week is higher than this week {pct_txt(p_up1)}; week-1 80% interval {fmt0(fc[0]['q10'])}–{fmt0(fc[0]['q90'])} visits."))
    ptxt = L("、", ', ').join(L(f"第 {i + 1} 週{pct_txt(p)}", f"{pct_txt(p)} in week {i + 1}") for i, p in enumerate(probs))
    first = next((i for i, p in enumerate(probs) if p >= 0.5), None)
    if st["in_period"]:
        fut.append(L(f"維持在流行閾值 {fmt0(thr)} 人次以上的機率：{ptxt}。", f"Probability of staying at or above the epidemic threshold of {fmt0(thr)} visits: {ptxt}. ") + (L(f"中位數自第 {[i for i, m in enumerate(raw_meds) if m < thr][0] + 1} 週起低於閾值，若連續 2 週低於即脫離流行期。", f"The median falls below the threshold from week {[i for i, m in enumerate(raw_meds) if m < thr][0] + 1}; the epidemic period ends after 2 consecutive weeks below it.") if any(m < thr for m in raw_meds) else L("中位數 4 週內都在閾值之上。", 'The median stays at or above the threshold throughout the 4 weeks.')))
    else:
        fut.append(L(f"達到流行閾值 {fmt0(thr)} 人次的機率：{ptxt}。", f"Probability of reaching the epidemic threshold of {fmt0(thr)} visits: {ptxt}. ") + (L(f"以中位數判斷最快在第 {first + 1} 週（{fc[first]['yw']}，{fc[first]['date']} 起）達閾值、進入流行期。", f"Judged by the median, the threshold is reached and the epidemic period starts in week {first + 1} ({fc[first]['yw']}, week of {fc[first]['date']}) at the earliest.") if first is not None else L("4 週內中位數都未達閾值。", 'The median stays below the threshold throughout the 4 weeks.')))
    if latest.get("threshold_outlook"):
        fut.append(latest["threshold_outlook"]["text"])
    of = out["forecast"]; rf = rods["forecast"]
    fut.append(L(f"門診中位數 {' → '.join(fmt0(f['median']) for f in of)} 人次；RODS 急診 {' → '.join(fmt0(f['median']) for f in rf)} 人次。", f"Outpatient median {' → '.join(fmt0(f['median']) for f in of)} visits; RODS ED {' → '.join(fmt0(f['median']) for f in rf)} visits."))
    w4 = (fc[3]["q90"] - fc[3]["q10"]) / meds[3] * 100
    fut.append(L(f"不確定性：第 4 週 80% 區間寬度為中位數的 {w4:.0f}%（{fmt0(fc[3]['q10'])}–{fmt0(fc[3]['q90'])}），3–4 週的預測僅供規劃參考。", f"Uncertainty: the week-4 80% interval is {w4:.0f}% of the median wide ({fmt0(fc[3]['q10'])}–{fmt0(fc[3]['q90'])}); forecasts 3–4 weeks ahead are for planning only."))
    # --- caveats
    flags = []
    for f in fc:
        tags = [t for t, on in ((L("春節週", 'Lunar New Year week'), f["cny"]), (L("暑假", 'summer break'), f["summer_break"]), (L("寒假", 'winter break'), f["winter_break"]), (L("開學前兩週", 'first two weeks of term'), f["reopen"])) if on]
        if f["holiday_days"]: tags.append(L(f"平日假日 {f['holiday_days']} 天", days(f['holiday_days'], 'weekday holiday')))
        if tags: flags.append(L(f"{f['yw']}（{'、'.join(tags)}）", f"{f['yw']} ({', '.join(tags)})"))
    if flags:
        cav.append(L("預測範圍內的行事曆因素：", 'Calendar factors within the forecast range: ') + L("；", '; ').join(flags) + L("。模型以學校行事曆與假日天數共變數納入這些效果。", '. The model captures these effects through the school-calendar and holiday-days covariates.'))
    cav.append(L(f"急診部分暫以 RODS 人次代替健保急診：與疾管署新聞稿公布的門急診人次相比，本合成指標在 2016–2023 年偏低 2–9%，2024 年後在 −2% 至 +6% 內（新聞稿為首報值，開放資料為回補後的數值）。詳見報告第 2 節。", 'RODS visits stand in for NHI ED visits: compared with the outpatient + ED visits published in Taiwan CDC press releases, this composite runs 2–9% low in 2016–2023 and within −2% to +6% from 2024 on (press releases use first-reported values; open data are values after backfill). See section 2 of the report.'))
    cav.append(L(f"流行期判定規則（暫定）：{RULE_TEXT}", f"Epidemic-period rule (provisional): {RULE_TEXT}"))
    cav.append(L("健保申報有回補，最近一週的觀測值日後可能上修；本頁所有判讀由程式依規則自動產生。", 'NHI claims are backfilled, so the latest week’s observation may be revised upward; all interpretations on this page are generated automatically by rule-based code.'))
    # --- headline
    lvl = L("高", 'high') if pct_rank >= 90 else (L("偏高", 'elevated') if pct_rank >= 75 else (L("中等", 'moderate') if pct_rank >= 40 else L("低", 'low')))
    stage = (L("上升期", 'rising') if rising >= 2 and wow >= 5 else (L("下降期", 'declining') if falling >= 2 and wow <= -5 else L("高原期", 'on a plateau') if lvl in (L("高", 'high'), L("偏高", 'elevated')) else L("平穩期", 'stable') if lvl == L("中等", 'moderate') else L("低度活動", 'quiet')))
    outlook = headline_outlook(sh, fc)
    thr_part = (L(f"目前處於流行期第 {above} 週（閾值 {fmt0(thr)}）", f"currently in week {above} of the epidemic period (threshold {fmt0(thr)})") if st["in_period"] else L(f"未達 {yr} 年流行閾值 {fmt0(thr)} 人次", f"below the {yr} epidemic threshold of {fmt0(thr)} visits"))
    # 「低度活動」只在活動度為低時出現，不再重複寫「活動度低」
    state = (L("處於低度活動", 'is quiet') if stage == L("低度活動", 'quiet')
             else L(f"處於{stage}、活動度{lvl}", f"is {stage} at {'an' if lvl == 'elevated' else 'a'} {lvl} level"))
    headline = (L(f"腸病毒疫情{state}：門急診合計 {fmt0(s_oe.iloc[-1])} 人次，較前一週 {wow:+.0f}%，{thr_part}；"
                f"{outlook}，", f"Enterovirus activity {state}: {fmt0(s_oe.iloc[-1])} outpatient + ED visits, {wow:+.0f}% from the previous week, {thr_part}. "
                f"{outlook}; ") + (L(f"最快第 {first + 1} 週達閾值（機率{pct_txt(probs[first])}）。", f"the threshold would be reached in week {first + 1} at the earliest (probability {pct_txt(probs[first])}).") if (first is not None and not st["in_period"]) else L(f"第 4 週高於閾值的機率{pct_txt(probs[3])}。", f"probability of being above the threshold in week 4 {pct_txt(probs[3])}.")))
    return {"headline": headline, "current": cur, "outlook": fut, "caveats": cav, "origin_yw": origin, "origin_date": o_date}


# ----------------------------------------------------------------------------- backtest
def load_summary(target: str) -> pd.DataFrame:
    parts = [pd.read_csv(BT / f"{t}_summary.csv") for t in TAGS[target] if (BT / f"{t}_summary.csv").exists()]
    s = pd.concat(parts, ignore_index=True)
    s = s[s.target == target].drop_duplicates(subset=["config", "segment", "h"], keep="last")
    ref = s[s.config == "naive"].set_index(["segment", "h"])["wis"]
    s["rel_wis_vs_naive"] = [x.wis / ref.get((x.segment, x.h), np.nan) for x in s.itertuples()]
    return s


def load_forecasts(target: str) -> pd.DataFrame:
    parts = [pd.read_parquet(BT / f"{t}_forecasts.parquet") for t in TAGS[target] if (BT / f"{t}_forecasts.parquet").exists()]
    df = pd.concat(parts, ignore_index=True)
    df = df[df.target == target].drop_duplicates(subset=["config", "origin_yw", "h"], keep="last").copy()
    df["segment"] = df.target_year.map(segment_of)
    return df


def thr_note(target: str) -> str:
    if target == PRIMARY:
        return L("各年疾管署流行閾值（回測窗 2016–2025 均為 11,000 人次）", 'Taiwan CDC epidemic threshold for each year (11,000 visits throughout the 2016–2025 backtest window)')
    return L("資料窗內實際值第 75 百分位", '75th percentile of observed values in the data window')


def build_backtest() -> dict:
    targets = {}
    published = DATA / "backtest.json"
    published = json.loads(published.read_text(encoding="utf-8"))["targets"] if published.exists() else {}
    for target in TAGS:
        try:
            summ = load_summary(target); fc = load_forecasts(target)
        except (FileNotFoundError, ValueError):   # this clone lacks the target's parquet: keep the published result
            if target not in published:
                raise
            targets[target] = published[target]
            print(f"backtest parquet missing for {target}; reusing the published result")
            continue
        nd = IND[target]["decimals"]
        segs = {}
        for seg in ["post_covid", "pre_covid", "covid", "all"]:
            sub = summ[(summ.segment == seg) & (summ.h <= 4)]
            metrics = ["wis", "mae", "mape", "mase", "cov80", "cov60", "dir_hit", "dir_hit3", "hit_tol10", "thr_hit_rate", "thr_false_alarm", "thr_accuracy"]
            lb = sub.groupby("config")[metrics].mean()
            lb["rel_naive"] = lb["wis"] / lb.loc["naive", "wis"]; lb["rel_snaive"] = lb["wis"] / lb.loc["snaive", "wis"]
            lb = lb.sort_values("wis")
            rows = [{"config": c, "label": CONFIG_LABELS.get(c, c), "kind": "baseline" if c in BASELINES else "timesfm",
                     **{m: r(v, 4 if m not in ("wis", "mae") else nd + 1) for m, v in row.items()}} for c, row in lb.iterrows()]
            by_h = lambda col: {c: [r(v, 4 if col != "wis" else nd + 1) for v in sub[sub.config == c].sort_values("h")[col]] for c in lb.index}
            n_or = int(fc.origin_yw.nunique()) if seg == "all" else int(fc[fc.segment == seg].origin_yw.nunique())
            segs[seg] = {"label": SEG_LABELS[seg], "leaderboard": rows, "wis_by_h": by_h("wis"), "dir_hit_by_h": by_h("dir_hit"),
                         "thr_hit_by_h": by_h("thr_hit_rate"), "cov80_by_h": by_h("cov80"), "n_origins": n_or}
        best = segs["post_covid"]["leaderboard"][0]["config"]
        focus = [c for c in [best, "tfm_cov_school_hol", "tfm_expanding", "ets", "ma3", "naive", "snaive"] if c in set(fc.config)]
        yearly = {}
        for h in (1, 4):
            t = fc[(fc.h == h) & (fc.config.isin(focus))].groupby(["config", "target_year"])["wis"].mean().unstack("target_year")
            yearly[f"h{h}"] = {c: {str(y): r(v, nd + 1) for y, v in t.loc[c].items()} for c in focus if c in t.index}
        ts = {}
        post = fc[fc.segment == "post_covid"]
        for h in (1, 2, 3, 4):
            b = post[(post.config == best) & (post.h == h)].sort_values("target_yw")
            n = post[(post.config == "naive") & (post.h == h)].set_index("target_yw")["median"]
            ts[f"h{h}"] = [{"yw": str(x.target_yw), "date": ds(x.target_yw), "y": r(x.y, nd), "median": r(x["median"], nd),
                            "q10": r(x.q10, nd), "q90": r(x.q90, nd), "q20": r(x.q20, nd), "q80": r(x.q80, nd),
                            "naive": r(n.get(x.target_yw, np.nan), nd)} for _, x in b.iterrows()]
        targets[target] = {**IND[target], "threshold": r(summ.thr.iloc[0], nd), "thr_note": thr_note(target), "best": best, "best_label": CONFIG_LABELS.get(best, best),
                           "segments": segs, "yearly_wis": yearly, "timeseries": ts,
                           "n_origins": int(fc.origin_yw.nunique()), "origin_first": str(fc.origin_yw.min()), "origin_last": str(fc.origin_yw.max())}
    return {"targets": targets, "groups": None, "config_labels": CONFIG_LABELS, "seg_labels": SEG_LABELS}


# ----------------------------------------------------------------------------- calibration of the composite indicator
def calibration(nat: pd.DataFrame) -> dict:
    rows = []
    for w, v in OFFICIAL.items():
        if w in nat.index and not pd.isna(nat.loc[w, "ev_oe"]):
            x = nat.loc[w]
            rows.append({"yw": w, "official": v, "out": int(x.ev_out), "rods": int(x.ev_rods), "composite": int(x.ev_oe),
                         "diff_pct": round(100 * (x.ev_oe - v) / v, 1), "implied_er": int(v - x.ev_out)})
    d = pd.DataFrame(rows)
    return {"rows": rows, "mean_diff_pct": r(d.diff_pct.mean(), 1), "min_diff_pct": r(d.diff_pct.min(), 1), "max_diff_pct": r(d.diff_pct.max(), 1)}


# ----------------------------------------------------------------------------- report
def pct_impr(a, b):
    return round(100 * (1 - a / b))


def build_report(bt: dict, latest: dict, meta: dict, calib: dict) -> str:
    t = bt["targets"][PRIMARY]; post = t["segments"]["post_covid"]; pre = t["segments"]["pre_covid"]
    lb = {x["config"]: x for x in post["leaderboard"]}
    best = lb[t["best"]]; zs = lb.get("tfm_expanding"); naive = lb["naive"]; ma3 = lb["ma3"]; sn = lb["snaive"]; ets = lb.get("ets")
    wh = post["wis_by_h"]; impr = [pct_impr(a, b) for a, b in zip(wh[t["best"]], wh["naive"])]
    pre_best = pre["leaderboard"][0]
    dh = post["dir_hit_by_h"][t["best"]]
    tout = bt["targets"]["ev_out"]; lo = {x["config"]: x for x in tout["segments"]["post_covid"]["leaderboard"]}; obest = lo[tout["best"]]
    li = {x["key"]: x for x in latest["indicators"]}; f1 = li[PRIMARY]["forecast"]; st = latest["status"]
    gen = meta["generated_at"][:10]
    fmt = lambda v, nd=0: "—" if v is None else f"{v:,.{nd}f}"
    cov = meta["coverage"]
    thr_rows = "".join(f"<tr><td>{y}</td><td class='num'>{v:,.0f}</td></tr>" for y, v in st["thresholds_by_year"].items())
    cal_rows = "".join(f"<tr><td>{x['yw']}</td><td class='num'>{x['official']:,}</td><td class='num'>{x['out']:,}</td><td class='num'>{x['rods']:,}</td><td class='num'>{x['composite']:,}</td><td class='num'>{x['diff_pct']:+.1f}%</td></tr>" for x in calib["rows"])
    lb_rows = "".join(f"<tr class='{'best' if x['config'] == t['best'] else ''}'><td>{x['label']}</td><td class='num'>{fmt(x['wis'])}</td><td class='num'>{x['rel_naive']:.2f}</td><td class='num'>{x['mape']:.1f}</td><td class='num'>{x['cov80']:.2f}</td><td class='num'>{x['dir_hit']:.2f}</td><td class='num'>{fmt(x['thr_hit_rate'], 2)}</td><td class='num'>{fmt(x['thr_false_alarm'], 2)}</td></tr>"
                      for x in [best] + [lb[c] for c in ["tfm_cov_school_hol", "tfm_expanding", "ets", "ma3", "naive", "snaive"] if c in lb and c != t["best"]])
    layer_rows = "".join(f"<tr class='{'best' if x['config'] == tout['best'] else ''} {'baseline' if x['kind'] == 'baseline' else ''}'><td>{x['label']}</td><td class='num'>{fmt(x['wis'])}</td><td class='num'>{x['rel_naive']:.2f}</td><td class='num'>{x['mape']:.1f}</td><td class='num'>{x['cov80']:.2f}</td><td class='num'>{x['dir_hit']:.2f}</td></tr>"
                         for x in tout["segments"]["post_covid"]["leaderboard"] if x["config"] != "snaive")
    head = page_head(L("報告 · 腸病毒 · 台灣重點傳染病預測", 'Report · Enterovirus · Infectious Disease Forecasts for Taiwan'), "ev", "report") + '<main class="report">\n'
    body = L(f"""<div class="hero-kicker">EVALUATION REPORT · {gen}</div>
<h1 class="report-title">以 TimesFM 3.0 零樣本預測台灣腸病毒門急診就診：<em>回測解讀與評估</em></h1>
<p class="lead">資料窗 2016w01–2025w53（522 週），以 2016–2017 為暖機 context，2018w01 起每週一個起點共 {t['n_origins']} 個，預測未來 1–4 週；主要決策依據為 COVID 後（2023–2025）的加權區間分數（WIS）。目標序列為全國腸病毒門急診就診人次，其中急診部分暫以 RODS 急診腸病毒人次代替。</p>

<div class="kpi-strip">
  <div class="kpi"><div class="label">最佳設定 WIS（COVID 後，h=1–4）</div><div class="value">{fmt(best['wis'])}</div><div class="sub">{best['label']}</div></div>
  <div class="kpi"><div class="label">相對 last-value naive</div><div class="value">−{round(100*(1-best['rel_naive']))}%</div><div class="sub">1–4 週分別 −{impr[0]}% / −{impr[1]}% / −{impr[2]}% / −{impr[3]}%</div></div>
  <div class="kpi"><div class="label">80% 預測區間涵蓋率</div><div class="value">{best['cov80']:.2f}</div><div class="sub">理想值 0.80；60% 區間 {best['cov60']:.2f}</div></div>
  <div class="kpi"><div class="label">流行閾值命中率 · 誤報率</div><div class="value">{fmt(best['thr_hit_rate'], 2)}<small>/ {fmt(best['thr_false_alarm'], 2)}</small></div><div class="sub">閾值 11,000（2016–2025）；naive {fmt(naive['thr_hit_rate'], 2)} / {fmt(naive['thr_false_alarm'], 2)}</div></div>
</div>

<section><h2>1. 我們評估了什麼</h2>
<p>目標序列是<strong>全國每週腸病毒門急診就診人次</strong>：健保申報的門診腸病毒就診人次（疾管署資料開放平台）加上 RODS 急診腸病毒就診人次。這是疾管署判定腸病毒流行期的指標；開放資料的健保檔只有門診與住院，沒有急診，因此急診部分<strong>暫以 RODS 人次代替</strong>（使用者決定，2026-09-19），日後取得健保急診檔再替換。另以健保門診人次單獨做完整的分層實驗（第 3 節）。</p>
<p>模型是 Google TimesFM 3.0（330M 參數的時間序列基礎模型），<strong>零樣本、未經微調</strong>，逐層加入已知未來共變數（學校行事曆：暑假、寒假、開學前兩週；每週平日假日天數；春節旗標；季節相位）、過去共變數（RODS、住院）與多變量聯合預測。基準為 last-value naive、MA3、季節性 naive、AutoETS、Theta。評估指標：WIS、MAE、MAPE、MASE、80%/60% 涵蓋率、方向命中率、±10% 命中率、流行閾值命中率與誤報率；結果分 COVID 前／期／後三段。</p></section>

<section><h2>2. 使用的資料與流行閾值</h2>
<table class="tbl compact"><thead><tr><th>來源</th><th>內容</th><th>粒度</th><th>完整週範圍</th></tr></thead><tbody>
<tr><td>{od_source(cov, 'hi-outpatient-emergency-visit-enteroviral-infection', '健保門診及住院就診人次統計－腸病毒')}</td><td>腸病毒健保就診人次、健保就診總人次；門診與住院（「門診」不含急診）</td><td>週 × 9 年齡層 × 22 縣市</td><td class="num">{cov['nhi']['first_complete']}–{cov['nhi']['last_complete']}</td></tr>
<tr><td>{od_source(cov, 'rods-enteroviral-infection', '急診傳染病監測統計－腸病毒（RODS）')}</td><td>急診腸病毒就診人次（無分母）</td><td>週 × 5 年齡層 × 22 縣市</td><td class="num">{cov['rods']['first_complete']}–{cov['rods']['last_complete']}</td></tr>
<tr><td>行事曆</td><td>學校暑假／寒假／開學週（近似規則）、平日假日天數、春節（tw_holiday.csv）</td><td>週</td><td class="num">2016–2027</td></tr>
</tbody></table>
<div class="two-col">
<div class="card"><h3>流行閾值（疾管署每年設定，依新聞稿記錄）</h3>
<table class="tbl compact"><thead><tr><th>年</th><th class="num">門急診就診人次</th></tr></thead><tbody>{thr_rows}</tbody></table>
<p class="source">2016、2023、2024、2025、2026 年有新聞稿佐證；其餘年份推定沿用 11,000。流行期規則（暫定）：{RULE_TEXT}</p></div>
<div class="card"><h3>合成指標（門診 + RODS）與疾管署公布值的比較</h3>
<table class="tbl compact"><thead><tr><th>週</th><th class="num">公布門急診</th><th class="num">開放資料門診</th><th class="num">RODS</th><th class="num">合成</th><th class="num">差</th></tr></thead><tbody>{cal_rows}</tbody></table>
<p class="source">公布值為新聞稿首報數字，開放資料為回補後數值。合成指標在 2016–2023 年偏低 2–9%（RODS 只涵蓋部分急診），2024 年後在 ±5% 內（平均 {calib['mean_diff_pct']:+.1f}%，範圍 {calib['min_diff_pct']:+.1f}% 至 {calib['max_diff_pct']:+.1f}%）。以合成指標套用官方閾值時，早年略偏保守。</p></div>
</div></section>

<section><h2>3. 主要結果</h2>
<div class="two-col">
<div class="card"><h3>各設定 WIS 依預測週數（門急診合計，COVID 後）</h3><div class="chart-box"><canvas id="c-wis"></canvas></div><p class="source">WIS 越低越好；灰色虛線為基準模型。</p></div>
<div class="card"><h3>最佳設定 1 週前預測 vs 實際（2023–2025）</h3><div class="chart-box"><canvas id="c-ts"></canvas></div><p class="source">虛線為預測中位數，淺綠帶為 80% 預測區間。</p></div>
</div>
<table class="tbl compact"><thead><tr><th>設定（門急診合計）</th><th class="num">WIS</th><th class="num">相對 naive</th><th class="num">MAPE %</th><th class="num">80% 涵蓋</th><th class="num">方向命中</th><th class="num">閾值命中</th><th class="num">誤報率</th></tr></thead><tbody>{lb_rows}</tbody></table>
<ul class="findings">
<li><strong>零樣本已勝過統計基準。</strong>不加共變數的 TimesFM，WIS 比 last-value naive 低 {round(100*(1-zs['rel_naive'])) if zs else '—'}%、比 MA3 低 {pct_impr(zs['wis'], ma3['wis']) if zs else '—'}%{('、比 AutoETS 低 %d%%' % pct_impr(zs['wis'], ets['wis'])) if (zs and ets) else ''}。季節性 naive 的 WIS 是 naive 的 {sn['rel_naive']:.1f} 倍：腸病毒一年兩波且波形逐年不同，去年同週幾乎沒有參考價值。</li>
<li><strong>最佳設定：{best['label']}</strong>，相對 naive 在 1–4 週分別改善 {impr[0]}% / {impr[1]}% / {impr[2]}% / {impr[3]}%；方向命中率 1 週前 {dh[0]:.2f}、4 週前 {dh[3]:.2f}。</li>
<li><strong>校準。</strong>80% 區間涵蓋率 {best['cov80']:.2f}、60% 涵蓋率 {best['cov60']:.2f}；naive 為 {naive['cov80']:.2f}。</li>
<li><strong>COVID 前（2018–2019）</strong>最佳為 {pre_best['label']}，WIS {fmt(pre_best['wis'])}，相對 naive −{round(100*(1-pre_best['rel_naive']))}%。</li>
<li><strong>流行閾值（11,000）命中。</strong>最佳設定 1–4 週平均命中率 {fmt(best['thr_hit_rate'], 2)}、誤報率 {fmt(best['thr_false_alarm'], 2)}；naive 為 {fmt(naive['thr_hit_rate'], 2)} / {fmt(naive['thr_false_alarm'], 2)}。</li>
</ul>
<h3 style="margin-top:18px">門診人次的分層實驗（COVID 後，h = 1–4 平均）</h3>
<table class="tbl compact"><thead><tr><th>設定（門診）</th><th class="num">WIS</th><th class="num">相對 naive</th><th class="num">MAPE %</th><th class="num">80% 涵蓋</th><th class="num">方向命中</th></tr></thead><tbody>{layer_rows}</tbody></table>
<p class="source">門診最佳：{obest['label']}（相對 naive {obest['rel_naive']:.2f}）。灰字為基準模型；季節性 naive 略去。</p></section>

<section><h2>4. 怎麼解讀</h2>
<ul class="findings">
<li><strong>1–2 週最可靠。</strong>WIS 隨 horizon 上升（{fmt(wh[t['best']][0])} → {fmt(wh[t['best']][3])}）。4 週的預測應只做規劃參考。</li>
<li><strong>用機率而非單點判斷是否進入流行期。</strong>每週頁以 9 個分位數推得「達閾值的機率」；建議以機率 ≥ 50% 作為「可能進入流行期」的預警，並與規則（連續 2 週低於閾值才脫離）一起看。</li>
<li><strong>型別轉換是模型看不到的。</strong>流行規模與重症由 EV-A71、CVA6、CVA16、E11、EV-D68 等型別組成決定，零樣本模型只從就診人次的形狀外推；遇到型別轉換造成的異常季節（如 2025 年秋末才進入流行期）會慢半拍。</li>
<li><strong>COVID 期分數不作決策依據。</strong>2020–2022 幾乎沒有腸病毒流行。</li>
</ul></section>

<section><h2>5. 限制與注意事項</h2>
<ul class="findings">
<li>急診以 RODS 代替：RODS 只涵蓋部分急診，合成指標早年偏低 2–9%；取得健保急診檔後應重跑。</li>
<li>開放資料有回補：新聞稿首報值與日後開放資料相差可達 3–5%；建議每週保存快照以估計回補係數。</li>
<li>學校行事曆為近似規則（暑假 7/1–8/29、寒假 1/21 至春節後 6 天、開學前兩週），非各學年實際日期。</li>
<li>閾值 2017–2019 年未找到新聞稿佐證，推定為 11,000；2026 年 12,000 依新聞稿，均待疾管署正式文件確認。</li>
<li>TimesFM 3.0 權重為非商業、非生產用途授權。</li>
</ul></section>

<section><h2>6. 最新預測摘要（起點 {li[PRIMARY]['origin_yw']}，{li[PRIMARY]['origin_date']} 當週）</h2>
<p>門急診合計未來 4 週中位數：{'、'.join(fmt(x['median']) for x in f1)} 人次；第 1 週 80% 區間 {fmt(f1[0]['q10'])}–{fmt(f1[0]['q90'])}。{f1[0]['yw'][:4]} 年流行閾值 {fmt(st['threshold'])} 人次；目前{'處於' if st['in_period'] else '未進入'}流行期。完整內容見<a href="index.html">每週預測</a>。</p></section>

<footer class="report-footer">資料：疾病管制署資料開放平台（健保門診腸病毒、RODS 急診腸病毒）。模型：google/timesfm-3.0-pytorch（非商業授權）。產生時間 {meta['generated_at']}。圖表依《疫情資料視覺化指引》v1.1。</footer>
</main>
""", f"""<div class="hero-kicker">EVALUATION REPORT · {gen}</div>
<h1 class="report-title">Zero-shot forecasting of enterovirus outpatient + ED visits in Taiwan with TimesFM 3.0: <em>backtest interpretation and evaluation</em></h1>
<p class="lead">Data window 2016w01–2025w53 (522 weeks), with 2016–2017 as warm-up context and {t['n_origins']} weekly origins from 2018w01, forecasting 1–4 weeks ahead. The main basis for decisions is the weighted interval score (WIS) in the post-COVID period (2023–2025). The target series is national enterovirus outpatient + ED visits, with RODS ED enterovirus visits standing in for the ED component.</p>

<div class="kpi-strip">
  <div class="kpi"><div class="label">Best-setting WIS (post-COVID, h=1–4)</div><div class="value">{fmt(best['wis'])}</div><div class="sub">{best['label']}</div></div>
  <div class="kpi"><div class="label">vs last-value naive</div><div class="value">−{round(100*(1-best['rel_naive']))}%</div><div class="sub">Weeks 1–4: −{impr[0]}% / −{impr[1]}% / −{impr[2]}% / −{impr[3]}%</div></div>
  <div class="kpi"><div class="label">80% prediction interval coverage</div><div class="value">{best['cov80']:.2f}</div><div class="sub">Ideal 0.80; 60% interval {best['cov60']:.2f}</div></div>
  <div class="kpi"><div class="label">Epidemic-threshold hit rate · false-alarm rate</div><div class="value">{fmt(best['thr_hit_rate'], 2)}<small>/ {fmt(best['thr_false_alarm'], 2)}</small></div><div class="sub">Threshold 11,000 (2016–2025); naive {fmt(naive['thr_hit_rate'], 2)} / {fmt(naive['thr_false_alarm'], 2)}</div></div>
</div>

<section><h2>1. What we evaluated</h2>
<p>The target series is <strong>national weekly enterovirus outpatient + ED visits</strong>: NHI outpatient enterovirus visits from claims data (Taiwan CDC Open Data Portal) plus RODS ED enterovirus visits. This is the indicator Taiwan CDC uses to determine the enterovirus epidemic period; the open-data NHI file has only outpatient and inpatient visits and no ED, so the ED component is <strong>temporarily replaced by RODS visits</strong> (user decision, 2026-09-19) until an NHI ED file is obtained. A full layered experiment is also run on NHI outpatient visits alone (section 3).</p>
<p>The model is Google TimesFM 3.0 (a 330M-parameter time-series foundation model), <strong>zero-shot with no fine-tuning</strong>, with known future covariates (school calendar: summer break, winter break, first two weeks of term; weekday holiday days per week; Lunar New Year (LNY) flag; seasonal phase), past covariates (RODS, inpatient) and joint multivariate forecasting added layer by layer. Baselines are last-value naive, MA3, seasonal naive, AutoETS and Theta. Metrics: WIS, MAE, MAPE, MASE, 80%/60% coverage, direction hit rate, ±10% hit rate, and epidemic-threshold hit rate and false-alarm rate; results are split into pre-COVID / COVID / post-COVID periods.</p></section>

<section><h2>2. Data used and epidemic thresholds</h2>
<table class="tbl compact"><thead><tr><th>Source</th><th>Content</th><th>Granularity</th><th>Complete-week range</th></tr></thead><tbody>
<tr><td>{od_source(cov, 'hi-outpatient-emergency-visit-enteroviral-infection', 'NHI outpatient and inpatient visit statistics – enterovirus')}</td><td>Enterovirus NHI visits and total NHI visits; outpatient and inpatient (“outpatient” excludes ED)</td><td>Week × 9 age groups × 22 counties/cities</td><td class="num">{cov['nhi']['first_complete']}–{cov['nhi']['last_complete']}</td></tr>
<tr><td>{od_source(cov, 'rods-enteroviral-infection', 'ED infectious disease surveillance – enterovirus (RODS)')}</td><td>ED enterovirus visits (no denominator)</td><td>Week × 5 age groups × 22 counties/cities</td><td class="num">{cov['rods']['first_complete']}–{cov['rods']['last_complete']}</td></tr>
<tr><td>Calendar</td><td>School summer break / winter break / start of term (approximate rules), weekday holiday days, LNY (tw_holiday.csv)</td><td>Week</td><td class="num">2016–2027</td></tr>
</tbody></table>
<div class="two-col">
<div class="card"><h3>Epidemic thresholds (set annually by Taiwan CDC, recorded from press releases)</h3>
<table class="tbl compact"><thead><tr><th>Year</th><th class="num">Outpatient + ED visits</th></tr></thead><tbody>{thr_rows}</tbody></table>
<p class="source">Press releases support the values for 2016, 2023, 2024, 2025 and 2026; 11,000 is assumed to have been carried over in the other years. Epidemic-period rule (provisional): {RULE_TEXT}</p></div>
<div class="card"><h3>Composite indicator (outpatient + RODS) compared with values published by Taiwan CDC</h3>
<table class="tbl compact"><thead><tr><th>Week</th><th class="num">Published outpatient + ED</th><th class="num">Open-data outpatient</th><th class="num">RODS</th><th class="num">Composite</th><th class="num">Diff.</th></tr></thead><tbody>{cal_rows}</tbody></table>
<p class="source">Published values are first-reported figures from press releases; open data are values after backfill. The composite runs 2–9% low in 2016–2023 (RODS covers only part of ED visits) and is within ±5% from 2024 on (average {calib['mean_diff_pct']:+.1f}%, range {calib['min_diff_pct']:+.1f}% to {calib['max_diff_pct']:+.1f}%). Applying the official threshold to the composite is therefore slightly conservative in earlier years.</p></div>
</div></section>

<section><h2>3. Main results</h2>
<div class="two-col">
<div class="card"><h3>WIS by forecast horizon for each setting (outpatient + ED, post-COVID)</h3><div class="chart-box"><canvas id="c-wis"></canvas></div><p class="source">Lower WIS is better; grey dashed lines are baseline models.</p></div>
<div class="card"><h3>Best setting, 1-week-ahead forecast vs actual (2023–2025)</h3><div class="chart-box"><canvas id="c-ts"></canvas></div><p class="source">Dashed line = forecast median; light green band = 80% prediction interval.</p></div>
</div>
<table class="tbl compact"><thead><tr><th>Setting (outpatient + ED)</th><th class="num">WIS</th><th class="num">Rel. naive</th><th class="num">MAPE %</th><th class="num">80% cov.</th><th class="num">Direction hit</th><th class="num">Threshold hit</th><th class="num">False alarm</th></tr></thead><tbody>{lb_rows}</tbody></table>
<ul class="findings">
<li><strong>Zero-shot already beats the statistical baselines.</strong> TimesFM without covariates has a WIS {round(100*(1-zs['rel_naive'])) if zs else '—'}% lower than last-value naive, {pct_impr(zs['wis'], ma3['wis']) if zs else '—'}% lower than MA3{(' and %d%% lower than AutoETS' % pct_impr(zs['wis'], ets['wis'])) if (zs and ets) else ''}. Seasonal naive’s WIS is {sn['rel_naive']:.1f} times that of naive: enterovirus has two waves a year with shapes that differ from year to year, so the same week last year is hardly informative.</li>
<li><strong>Best setting: {best['label']}</strong>, improving on naive by {impr[0]}% / {impr[1]}% / {impr[2]}% / {impr[3]}% at 1–4 weeks; direction hit rate {dh[0]:.2f} at 1 week ahead and {dh[3]:.2f} at 4 weeks.</li>
<li><strong>Calibration.</strong> 80% interval coverage is {best['cov80']:.2f} and 60% coverage {best['cov60']:.2f}; naive is {naive['cov80']:.2f}.</li>
<li><strong>Pre-COVID (2018–2019)</strong>: the best setting is “{pre_best['label']}”, with WIS {fmt(pre_best['wis'])}, −{round(100*(1-pre_best['rel_naive']))}% relative to naive.</li>
<li><strong>Epidemic-threshold (11,000) hits.</strong> The best setting has a 1–4 week average hit rate of {fmt(best['thr_hit_rate'], 2)} and false-alarm rate of {fmt(best['thr_false_alarm'], 2)}; naive is {fmt(naive['thr_hit_rate'], 2)} / {fmt(naive['thr_false_alarm'], 2)}.</li>
</ul>
<h3 style="margin-top:18px">Layered experiment on outpatient visits (post-COVID, mean over h = 1–4)</h3>
<table class="tbl compact"><thead><tr><th>Setting (outpatient)</th><th class="num">WIS</th><th class="num">Rel. naive</th><th class="num">MAPE %</th><th class="num">80% cov.</th><th class="num">Direction hit</th></tr></thead><tbody>{layer_rows}</tbody></table>
<p class="source">Best for outpatient: {obest['label']} ({obest['rel_naive']:.2f} relative to naive). Baseline models are shown in grey; seasonal naive is omitted.</p></section>

<section><h2>4. How to interpret</h2>
<ul class="findings">
<li><strong>1–2 weeks ahead is most reliable.</strong> WIS rises with horizon ({fmt(wh[t['best']][0])} → {fmt(wh[t['best']][3])}). 4-week forecasts should be used for planning only.</li>
<li><strong>Use probabilities, not a single point, to judge entry into an epidemic period.</strong> The weekly page derives the probability of reaching the threshold from the 9 quantiles; a probability ≥ 50% is suggested as an early warning that an epidemic period may begin, read together with the rule (exit only after 2 consecutive weeks below the threshold).</li>
<li><strong>Type shifts are invisible to the model.</strong> Epidemic size and severity are driven by the mix of types such as EV-A71, CVA6, CVA16, E11 and EV-D68, and a zero-shot model only extrapolates from the shape of visit counts; it lags in unusual seasons caused by type shifts (e.g. 2025, when the epidemic period started only in late autumn).</li>
<li><strong>COVID-period scores are not used for decisions.</strong> There were almost no enterovirus epidemics in 2020–2022.</li>
</ul></section>

<section><h2>5. Limitations and caveats</h2>
<ul class="findings">
<li>RODS stands in for ED visits: RODS covers only part of all ED visits and the composite runs 2–9% low in earlier years; re-run once an NHI ED file is obtained.</li>
<li>Open data are backfilled: first-reported values in press releases can differ from later open data by 3–5%; saving a weekly snapshot to estimate backfill factors is recommended.</li>
<li>The school calendar uses approximate rules (summer break 7/1–8/29, winter break 1/21 to 6 days after LNY, the two weeks before school starts), not the actual dates of each school year.</li>
<li>No press releases were found to confirm the 2017–2019 thresholds, which are assumed to be 11,000; the 2026 value of 12,000 follows the press release. All are pending confirmation from official Taiwan CDC documents.</li>
<li>TimesFM 3.0 weights are licensed for non-commercial, non-production use.</li>
</ul></section>

<section><h2>6. Latest forecast summary (origin {li[PRIMARY]['origin_yw']}, week of {li[PRIMARY]['origin_date']})</h2>
<p>Outpatient + ED, 4-week medians: {', '.join(fmt(x['median']) for x in f1)} visits; week-1 80% interval {fmt(f1[0]['q10'])}–{fmt(f1[0]['q90'])}. The {f1[0]['yw'][:4]} epidemic threshold is {fmt(st['threshold'])} visits; currently {'in' if st['in_period'] else 'not in'} an epidemic period. See the <a href="index.html">weekly forecast</a> for full details.</p></section>

<footer class="report-footer">Data: Taiwan CDC Open Data Portal (NHI outpatient enterovirus, RODS ED enterovirus). Model: google/timesfm-3.0-pytorch (non-commercial license). Generated {meta['generated_at']}. Charts follow the Epidemic Data Visualization Guide v1.1.</footer>
</main>
""")
    script = L("""<script>
document.addEventListener('DOMContentLoaded', async () => {
  const bt = await (await fetch('data/backtest.json')).json();
  const t = bt.targets['ev_oe']; const seg = t.segments.post_covid;
  const cfgs = [t.best, 'tfm_cov_school_hol', 'tfm_expanding', 'ets', 'ma3', 'naive'].filter((c, i, a) => a.indexOf(c) === i && seg.wis_by_h[c]);
  EPI.linesChart(document.getElementById('c-wis'), EPI.byHorizonSeries(seg, cfgs, 'wis_by_h', bt.config_labels), {yLabel: 'WIS', xLabel: '預測週數（h）', fmt: v => v.toLocaleString('zh-TW', {maximumFractionDigits: 0})});
  EPI.backtestTsChart(document.getElementById('c-ts'), t.timeseries.h1, {unit: t.unit, decimals: t.decimals});
});
</script>
</body></html>""", """<script>
document.addEventListener('DOMContentLoaded', async () => {
  const bt = await (await fetch('data/backtest.json')).json();
  const t = bt.targets['ev_oe']; const seg = t.segments.post_covid;
  const cfgs = [t.best, 'tfm_cov_school_hol', 'tfm_expanding', 'ets', 'ma3', 'naive'].filter((c, i, a) => a.indexOf(c) === i && seg.wis_by_h[c]);
  EPI.linesChart(document.getElementById('c-wis'), EPI.byHorizonSeries(seg, cfgs, 'wis_by_h', bt.config_labels), {yLabel: 'WIS', xLabel: 'Forecast horizon (weeks)', fmt: v => v.toLocaleString('en-US', {maximumFractionDigits: 0})});
  EPI.backtestTsChart(document.getElementById('c-ts'), t.timeseries.h1, {unit: t.unit, decimals: t.decimals});
});
</script>
</body></html>""")
    return head + body + script


def build_method(bt: dict, latest: dict, meta: dict, calib: dict) -> str:
    """docs/ev/method.html"""
    cov = meta["coverage"]; li = {x["key"]: x for x in latest["indicators"]}; st = latest["status"]
    t = bt["targets"][PRIMARY]; seg = {x["config"]: x for x in t["segments"]["post_covid"]["leaderboard"]}; best = seg[t["best"]]
    s1 = (table([L("指標", 'Indicator'), L("定義與來源", 'Definition and source'), L("預測設定", 'Forecast setting'), L("最新起點", 'Latest origin')], [[IND[k]["label"] + (L("（主指標）", ' (main indicator)') if k == PRIMARY else ""), IND[k]["source"], li[k]["config"], li[k]["origin_yw"]]
                                                       for k in ["ev_oe", "ev_out", "ev_rods", "ev_out_rate"] if k in li]) +
          L('<p class="source">門急診合計是疾管署判定腸病毒流行期的指標。開放資料的健保檔只有門診與住院，急診部分暫以 RODS 急診腸病毒人次代替（2026-09-19 決定），取得健保急診檔後替換。</p>', '<p class="source">Outpatient + ED visits is the indicator Taiwan CDC uses to determine the enterovirus epidemic period. The open-data NHI file has only outpatient and inpatient visits, so RODS ED enterovirus visits stand in for the ED component (decided 2026-09-19) until an NHI ED file is obtained. ED = emergency department.</p>'))
    s2 = table([L("來源", 'Source'), L("內容", 'Content'), L("粒度", 'Granularity'), L("完整週範圍", 'Complete-week range')], [
        [od_source(cov, "hi-outpatient-emergency-visit-enteroviral-infection", L("健保門診及住院就診人次統計－腸病毒", 'NHI outpatient and inpatient visit statistics – enterovirus')), L("腸病毒健保就診人次、健保就診總人次；門診與住院（「門診」不含急診）", 'Enterovirus NHI visits and total NHI visits; outpatient and inpatient (“outpatient” excludes ED)'), L("週 × 9 年齡層 × 22 縣市", 'Week × 9 age groups × 22 counties/cities'), f"{cov['nhi']['first_complete']}–{cov['nhi']['last_complete']}"],
        [od_source(cov, "rods-enteroviral-infection", L("急診傳染病監測統計－腸病毒（RODS）", 'ED infectious disease surveillance – enterovirus (RODS)')), L("急診腸病毒就診人次（無分母）", 'ED enterovirus visits (no denominator)'), L("週 × 5 年齡層 × 22 縣市", 'Week × 5 age groups × 22 counties/cities'), f"{cov['rods']['first_complete']}–{cov['rods']['last_complete']}"],
        [L("行事曆", 'Calendar'), L("學校暑假／寒假／開學前兩週（近似規則）、平日假日天數、春節", 'School summer break / winter break / first two weeks of term (approximate rules), weekday holiday days, Lunar New Year'), L("週", 'Week'), "2016–2027"]]) + ul([
        L("開放資料每週以 <a href=\"https://github.com/drhao/tcdc-openchan\">tcdc-opendata</a> 的下載腳本自疾管署資料開放平台抓取（檔案沒變就不重抓）；不完整週以「健保就診總人次低於前 8 週中位數的 60%」與日曆截斷自動排除。"
        "最新週的健保就診總人次若低於前 4 週中位數的 85%：該週有假日或停班停課時保留，否則暫停使用並查原因。", 'Open data are downloaded weekly from the Taiwan CDC Open Data Portal with the <a href="https://github.com/drhao/tcdc-openchan">tcdc-opendata</a> download script (files are not re-downloaded if unchanged); incomplete weeks are excluded automatically when total NHI visits fall below 60% of the median of the previous 8 weeks, together with a calendar cut-off. If total NHI visits in the latest week fall below 85% of the median of the previous 4 weeks, the week is kept when it contains a holiday or work/school closure; otherwise it is held back and the cause investigated.'),
        L(f"合成指標與疾管署新聞稿公布的門急診人次比較：2024 年後差 {calib['min_diff_pct']:+.1f}% 至 {calib['max_diff_pct']:+.1f}%（平均 {calib['mean_diff_pct']:+.1f}%），2016–2023 年偏低 2–9%；校驗表見<a href=\"report.html\">報告</a>第 2 節。", f"Compared with the outpatient + ED visits published in Taiwan CDC press releases, the composite differs by {calib['min_diff_pct']:+.1f}% to {calib['max_diff_pct']:+.1f}% from 2024 on (average {calib['mean_diff_pct']:+.1f}%) and runs 2–9% low in 2016–2023; see section 2 of the <a href=\"report.html\">Report</a> for the validation table.")])
    s3 = table([L("項目", 'Item'), L("設定", 'Setting')], [
        [L("模型", 'Model'), L("Google TimesFM 3.0，零樣本、未微調（MLX 後端）", 'Google TimesFM 3.0, zero-shot, no fine-tuning (MLX backend)')],
        ["context", L("擴張視窗，自 2016w01 起；聯合預測截到成員共同的最新完整週", 'Expanding window from 2016w01; joint forecasts are truncated to the latest complete week common to all members')],
        [L("預測", 'Forecast'), L("未來 1–4 週，每週中位數與 9 個分位數", '1–4 weeks ahead; median and 9 quantiles per week')],
        [L("每週流程設定", 'Weekly pipeline setting'), L("門急診合計、門診、RODS 三變量聯合 + 學校行事曆（暑假、寒假、開學前兩週）+ 平日假日天數；健保門診就診率（每千門診人次）單變量", 'Three-variable joint (outpatient + ED, outpatient, RODS) + school calendar (summer break, winter break, first two weeks of term) + weekday holiday days; NHI outpatient visit rate (per 1,000 outpatient visits) univariate')],
        [L("回測最佳設定", 'Best backtest setting'), L(f"{best['label']}（COVID 後 WIS 為 naive 的 {best['rel_naive']:.2f}）", f"{best['label']} (post-COVID WIS is {best['rel_naive']:.2f} of naive)")],
        [L("回測", 'Backtest'), L(f"資料窗 2016w01–2025w53，起點 2018w01 起共 {t['n_origins']} 個，h = 1–4；分 COVID 前／期／後三段", f"Data window 2016w01–2025w53, {t['n_origins']} origins from 2018w01, h = 1–4; split into pre-COVID / COVID / post-COVID periods")],
        [L("基準模型", 'Baseline models'), L("last-value naive、MA3、季節性 naive、AutoETS、Theta", 'last-value naive, MA3, seasonal naive, AutoETS, Theta')]])
    thr_rows = [[y, f"{v:,.0f}"] for y, v in st["thresholds_by_year"].items()]
    s4 = (ul([L(f"<b>流行閾值</b>由疾管署每年設定，依各年新聞稿記錄於 <code>ev_forecast/data/thresholds.csv</code>；{list(st['thresholds_by_year'])[-1]} 年為 {list(st['thresholds_by_year'].values())[-1]:,.0f} 人次。2017–2022 未找到新聞稿，推定沿用 11,000（待確認）。", f"<b>The epidemic threshold</b> is set each year by Taiwan CDC and recorded from each year’s press releases in <code>ev_forecast/data/thresholds.csv</code>; it is {list(st['thresholds_by_year'].values())[-1]:,.0f} visits for {list(st['thresholds_by_year'])[-1]}. No press releases were found for 2017–2022, so 11,000 is assumed to have been carried over (pending confirmation)."),
              L(f"<b>流行期規則（暫定）</b>：{RULE_TEXT}", f"<b>Epidemic-period rule (provisional)</b>: {RULE_TEXT}")]) + table([L("年", 'Year'), L("門急診就診人次閾值", 'Outpatient + ED visit threshold')], thr_rows, (1,)))
    s5 = ul(reading_items(THRESHOLD_PROB_LINE + L(" 腸病毒以門急診合計對當年閾值計算。", ' For enterovirus, outpatient + ED visits are compared with the threshold for the year.')) + [L("<b>學校行事曆</b>：暑假前半就診人次每週平均下降 5–6%、開學後 3–4 週上升 3–7%；預測週若落在這些時段，每週頁會標出。", '<b>School calendar</b>: visits fall by an average of 5–6% per week in the first half of the summer break and rise 3–7% per week in the 3–4 weeks after school starts; if a forecast week falls in these periods, the weekly page flags it.')])
    s6 = ul([L("急診以 RODS 代替：RODS 只涵蓋部分急診，合成指標早年偏低 2–9%。", 'RODS stands in for ED visits: RODS covers only part of all ED visits, and the composite runs 2–9% low in earlier years.'),
             L("開放資料有回補：新聞稿首報值與日後開放資料相差可達 3–5%。", 'Open data are backfilled: first-reported values in press releases can differ from later open data by 3–5%.'),
             L("流行規模與重症由病毒型別（EV-A71、CVA6、CVA16、E11、EV-D68 等）決定，零樣本模型看不到型別轉換，異常季節會慢半拍。", 'Epidemic size and severity are driven by virus type (EV-A71, CVA6, CVA16, E11, EV-D68, etc.); a zero-shot model cannot see type shifts, so it lags in unusual seasons.'),
             L("學校行事曆為近似規則，非各學年實際日期。", 'The school calendar uses approximate rules, not the actual dates of each school year.'),
             L("TimesFM 3.0 權重為非商業、非生產用途授權。", 'TimesFM 3.0 weights are licensed for non-commercial, non-production use.')])
    return method_page("ev", L("方法 · 腸病毒 · 台灣重點傳染病預測", 'Methods · Enterovirus · Infectious Disease Forecasts for Taiwan'), "Method", L("腸病毒預測的方法與資料", 'Methods and data for the enterovirus forecasts'),
                       L("說明每週腸病毒預測用了哪些資料、模型怎麼設定、流行閾值與流行期規則，以及預測輸出該怎麼讀。回測成績見<a href=\"backtest.html\">回測</a>，完整解讀見<a href=\"report.html\">報告</a>。", 'What data the weekly enterovirus forecasts use, how the model is configured, the epidemic threshold and epidemic-period rules, and how to read the forecast output. Backtest results are on the <a href="backtest.html">Backtest</a> page and the full interpretation is in the <a href="report.html">Report</a>.'),
                       [(L("預測目標與指標", 'Forecast targets and indicators'), "Targets", s1), (L("資料來源與完整週", 'Data sources and complete weeks'), "Data", s2), (L("模型與設定", 'Model and settings'), "Model", s3),
                        (L("流行閾值與流行期", 'Epidemic threshold and epidemic periods'), "Thresholds", s4), (L("預測輸出怎麼讀", 'How to read the forecasts'), "How to read", s5), (L("限制", 'Limitations'), "Limitations", s6)],
                       L(f"資料：疾病管制署資料開放平台（健保門診腸病毒、RODS 急診腸病毒）。模型：{meta['model']['checkpoint']}（{meta['model']['license']}）。產生時間 {meta['generated_at']}。", f"Data: Taiwan CDC Open Data Portal (NHI outpatient enterovirus, RODS ED enterovirus). Model: {meta['model']['checkpoint']} ({meta['model']['license']}). Generated {meta['generated_at']}."))


def main(config_labels: dict[str, str]):
    DATA.mkdir(parents=True, exist_ok=True)
    nat = load_national()
    cov = json.loads((PROCESSED_DIR / "coverage.json").read_text(encoding="utf-8"))
    now = dt.datetime.now().astimezone().isoformat(timespec="minutes")
    calib = calibration(nat)
    latest = build_latest(nat, config_labels); latest["generated_at"] = now
    prim = next(i for i in latest["indicators"] if i["key"] == PRIMARY)
    latest["threshold_outlook"] = threshold_outlook(prim["raw"]["forecast"], prim["threshold"], prim["raw"]["last_observed"], L("門急診合計", 'outpatient + ED visits'), L(f"流行閾值 {prim['threshold']:,.0f} 人次", f"Epidemic threshold {prim['threshold']:,.0f} visits"), L("人次", 'visits'), 0)
    latest["narrative"] = build_narrative(nat, latest, calib)
    drop_raw(latest)
    try:
        if EN:   # the Chinese build runs first; relabel what it published
            bt = relabel_backtest(json.loads((REPO / "docs/ev/data/backtest.json").read_text(encoding="utf-8")), IND, CONFIG_LABELS, SEG_LABELS, thr_note)
        else:
            bt = build_backtest(); bt["generated_at"] = now
    except (FileNotFoundError, ValueError) as e:   # ValueError: pd.concat of no parquet files
        # Backtest parquet files are not in git and only change when a backtest is re-run;
        # a weekly update on a fresh clone keeps the published backtest.json as is.
        bt = json.loads((DATA / "backtest.json").read_text(encoding="utf-8"))
        print(f"backtest parquet missing ({getattr(e, 'filename', '')}); reusing docs/ev/data/backtest.json from {bt.get('generated_at')}")
    best = bt["targets"][PRIMARY]["best"]
    meta = {"generated_at": now, "coverage": drop_zh(cov), "calibration": calib,
            "backtest_window": {"start": "201601", "end": "202553", "weeks": 522, "warmup": 104, "origins": bt["targets"][PRIMARY]["n_origins"]},
            "model": {"name": "TimesFM 3.0", "checkpoint": "google/timesfm-3.0-pytorch", "license": L("timesfm-non-commercial-license-v1.0（非商業、非生產用途）", 'timesfm-non-commercial-license-v1.0: non-commercial, non-production use')},
            "best_config": best, "best_label": CONFIG_LABELS.get(best, best), "rule": RULE_TEXT, "thresholds_by_year": latest["status"]["thresholds_by_year"]}
    (DATA / "latest.json").write_text(json.dumps(latest, ensure_ascii=False), encoding="utf-8")
    (DATA / "backtest.json").write_text(json.dumps(bt, ensure_ascii=False), encoding="utf-8")
    (DATA / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    (DOCS_DIR / "report.html").write_text(build_report(bt, latest, meta, calib), encoding="utf-8")
    (DOCS_DIR / "method.html").write_text(build_method(bt, latest, meta, calib), encoding="utf-8")
    print("site data written:", {p.name: p.stat().st_size // 1024 for p in DATA.glob('*.json')}, "KB; best", best)
    print("headline:", latest["narrative"]["headline"])
