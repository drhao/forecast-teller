"""Build the dengue pages (docs/dengue/index.html 每日預警, report.html 驗證報告, method.html 方法 + data.json + figures).

English pages (docs/en/dengue/): FT_LANG=en → build_en() renders the same templates from the published docs/dengue/data.json;
the daily warning table reads docs/dengue/latest.json in the browser, so the daily pipeline does not need an English step."""
from __future__ import annotations

import datetime as dt
import json
import re
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

from . import OUTPUT_DIR, PROCESSED_DIR, REPO, SITE_DIR
from .alerts import episodes, prob_ge
from .data import CITIES, completeness, context_counts, epidemic_years, ewarn_threshold, forecast_files, load_panel, mode_label, region_of, rolling7
from forecast_teller.i18n import EN, L, county
from forecast_teller.site_common import ASSET_V, SITE_NAME, UP, page_head, site_root

P = {"300": "#B4C9B1", "500": "#739A6D", "600": "#5D7F58", "800": "#374C34"}
N = {"200": "#E4E7E4", "400": "#A2ABA0", "600": "#5D675B", "700": "#444C43", "900": "#181B18"}
LINE = {"primary": "#5D7F58", "blue": "#587A9D", "alert": "#BE373C"}
BT = OUTPUT_DIR / "backtest"; FIGS = OUTPUT_DIR / "figures"
# 每日預警實際用的集成（calibrate.py --model ensp_tfm_kde_mix_fix 的輸出前綴）；兩級門檻表優先用它
DEPLOYED_TIERS = {"dengue_all": "dengue_kde_all_ensp_tfm_kde_mix_fix"}
HS = [1, 3, 5, 7, 10, 14]


# values of data.json shown on the English pages (the Chinese values stay as the lookup keys in the code below)
_EN_VALUES = {"台南高雄": "Tainan and Kaohsiung", "其他縣市": "Other counties", "全部": "All", "流行年": "Epidemic years", "平靜年": "Quiet years",
              "下限群聚": "First cluster (threshold at floor)", "流行中加速": "Acceleration during an epidemic", "EWARN 靜態規則": "Static EWARN rule",
              "final（最終資料，無通報延遲）": "final (final data, no reporting delay)", "asof（僅起點當日已通報）": "asof (reported by the origin day only)",
              "asof_adj（已通報 ÷ 通報完整度）": "asof_adj (reported ÷ reporting completeness)"}
_TOWNS_EN = json.loads((REPO / "docs/assets/places_en.json").read_text(encoding="utf-8"))["towns"] if EN else {}


def dv(x) -> str:
    """Display value: unchanged in Chinese, translated for the English pages."""
    if not EN:
        return x
    m = re.match(r"規則：最近 7 天已通報 ≥ (\d+) 例$", str(x))
    return f"Rule: ≥ {m[1]} case{'s' if m[1] != '1' else ''} reported in the past 7 days" if m else _EN_VALUES.get(x, x)


def nm(series: str) -> str:
    """'高雄市|旗津區' → '高雄市 旗津區' / 'Qijin District, Kaohsiung City'."""
    return f"{_TOWNS_EN.get(series, series.split('|')[1])}, {county(series.split('|')[0])}" if EN else series.replace("|", " ")


def scope_en(D: dict) -> str:
    return f"{D['n_series']} townships in {len(D['counties'])} counties and cities across Taiwan (including {D['n_tnkh']} in Tainan and Kaohsiung)"


def en_fig(c: dict) -> str:
    return f"{Path(c['figure']).name.split('_' + str(c['year']))[0]}_case_{c['year']}_en.png"


def _fonts():
    avail = {f.name for f in font_manager.fontManager.ttflist}
    fam = [f for f in ["Noto Sans TC", "PingFang TC", "Heiti TC", "Arial Unicode MS"] if f in avail] + ["DejaVu Sans"]
    plt.rcParams.update({"font.family": fam, "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": N["200"], "grid.linewidth": 0.6, "font.size": 10.5})


def r(x, nd=3):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) or pd.isna(x) else round(float(x), nd)


def records(df_or_list) -> list[dict]:
    """DataFrame / list of dicts → JSON-safe list of dicts (NaN → None, numpy scalars → Python)."""
    rows = df_or_list.to_dict(orient="records") if isinstance(df_or_list, pd.DataFrame) else list(df_or_list)
    out = []
    for row in rows:
        clean = {}
        for k, v in row.items():
            if isinstance(v, (np.floating, float)):
                clean[k] = None if np.isnan(v) else float(v)
            elif isinstance(v, (np.integer,)):
                clean[k] = int(v)
            elif isinstance(v, (np.bool_,)):
                clean[k] = bool(v)
            else:
                clean[k] = v
        out.append(clean)
    return out


def illustration(res: pd.DataFrame, tag: str, counts: pd.DataFrame, hist: np.ndarray, years=(2015, 2023), min_lead: int = 3, min_cases: float = 20, mode: str = "asof_adj") -> tuple[str, dict]:
    """One origin, one township: as-of-adjusted context, quantile fan, threshold, crossing probabilities.

    Picks, over all townships and the given years, the (episode, origin) pair where the model flagged
    most strongly at least `min_lead` days before an actual crossing of a threshold >= min_cases.
    """
    dates = counts.index; series = list(counts.columns)
    C = counts.to_numpy().T.astype(float); S7 = rolling7(C)
    thr_full = np.stack([ewarn_threshold(C, t) for t in range(C.shape[1])], axis=1)  # (S, T)
    a_all = res[(res.h == 0) & (res["mode"] == mode) & (res.model == "tfm") & (res.year.isin(years))]
    best = None
    for s_i, sname in enumerate(series):
        a = a_all[a_all.series == sname]
        if a.empty:
            continue
        for cc in episodes(S7[s_i], thr_full[s_i]):
            if dates[cc].year not in years or thr_full[s_i, cc] < min_cases:
                continue
            cand = a[(a.origin >= dates[cc - 14]) & (a.origin <= dates[cc - min_lead])]
            if len(cand):
                top = cand.sort_values("prob", ascending=False).iloc[0]
                if best is None or top.prob > best[1]:
                    best = (s_i, float(top.prob), top.origin, cc)
    s_i, _, origin, c = best
    series_name = series[s_i]; thr_all = thr_full[s_i]
    d = dates.get_loc(origin)
    rows = res[(res["mode"] == mode) & (res.model == "tfm") & (res.series == series_name) & (res.origin == origin) & (res.h > 0)].sort_values("h")
    # context for this township as the system saw it under `mode` (as-of counts, nowcast as in the backtest)
    cum = np.cumsum(hist, axis=2, dtype=np.int32)
    known = context_counts(cum, hist, d, mode, final=C)[s_i]
    ctx = rolling7(known)[-60:]; ctx_dates = dates[d - 59: d + 1]
    fdates = [dates[d + h] for h in rows.h]; thr = float(rows.thr.iloc[0])
    _fonts(); fig, ax = plt.subplots(figsize=(9.2, 4.6), dpi=170)
    ax.plot(ctx_dates, ctx, color=LINE["primary"], lw=2.2, label=L("起點當日可得的 7 日累計（", "7-day case count as known on the origin day (") + (L("已通報 ÷ 完整度", "reported ÷ completeness") if mode == "asof_adj" else L("貝氏 nowcast", "Bayesian nowcast") if mode.startswith("asof_nc") else mode) + L("）", ")"))
    ax.plot(dates[d - 59: d + 15], S7[s_i, d - 59: d + 15], color=N["600"], lw=1.2, ls="--", label=L("最終資料的 7 日累計（事後才知道）", "7-day case count, final data (known only later)"))
    ax.fill_between(fdates, rows.q10, rows.q90, color=P["300"], alpha=0.25, linewidth=0, label=L("80% 預測區間（q10–q90）", "80% prediction interval (q10–q90)"))
    ax.fill_between(fdates, rows.q20, rows.q80, color=P["300"], alpha=0.5, linewidth=0, label=L("60% 預測區間（q20–q80）", "60% prediction interval (q20–q80)"))
    ax.plot(fdates, rows["median"], color=LINE["primary"], lw=2.2, ls=(0, (6, 3)), marker="o", ms=4, label=L("預測中位數", "Forecast median"))
    ax.axhline(thr, color=LINE["alert"], lw=1.4, ls="--"); ax.text(ctx_dates[0], thr, L(f" 閾值 {thr:.0f}（2 × 前 3 週均值，≥ 3）", f" Threshold {thr:.0f} (2 × mean of previous 3 weeks, ≥ 3)"), color=LINE["alert"], fontsize=9, va="bottom")
    ymax = max(float(rows.q90.max()), float(S7[s_i, d - 59: d + 15].max()), thr) * 1.25
    ax.set_ylim(0, ymax)
    ax.axvline(origin, color=N["400"], lw=1, ls=":"); ax.text(origin, ymax * 0.58, L(f"預測起點 {origin.date()} ", f"Forecast origin {origin.date()} "), color=N["600"], fontsize=9, va="center", ha="right")
    for i, (h, fd_, q) in enumerate(zip(rows.h, fdates, rows.prob)):  # probabilities listed along the top, staggered
        ax.annotate(f"h={h}\nP={q:.2f}", (fd_, ymax * (0.97 if i % 2 == 0 else 0.86)), ha="center", va="top", fontsize=8, color=P["800"], fontweight="bold")
        ax.plot([fd_, fd_], [float(rows[rows.h == h].q90.iloc[0]), ymax * (0.905 if i % 2 == 0 else 0.795)], color=N["200"], lw=0.8)
    ax.set_ylabel(L("7 日累計病例", "7-day case count")); ax.legend(loc="upper left", fontsize=8)
    ax.set_title(L(f"{series_name.replace('|', ' ')}：從 {origin.date()} 往後 14 天的預測與突破閾值機率（P = 分布中超過閾值的比例）", f"{nm(series_name)}: 14-day forecast from {origin.date()} and probability of crossing the threshold\n(P = share of the distribution above the threshold)"), loc="left", fontsize=10.5)
    fig.tight_layout(); path = FIGS / f"{tag}_illustration{L('', '_en')}.png"; fig.savefig(path); plt.close(fig)
    info = {"series": series_name, "origin": str(origin.date()), "threshold": thr, "crossing": str(dates[c].date()),
            "rows": [{"h": int(h), "date": str(fd_.date()), "median": r(m, 1), "q10": r(q1, 1), "q90": r(q9, 1), "prob": r(p, 2), "truth": r(S7[s_i, d + int(h)], 0)}
                     for h, fd_, m, q1, q9, p in zip(rows.h, fdates, rows["median"], rows.q10, rows.q90, rows.prob)]}
    return path.name, info


def case_figure_en(res: pd.DataFrame, counts: pd.DataFrame, c: dict, path: Path) -> None:
    """English version of make_report.py's case figure (cases + EWARN threshold on top, model crossing probability below)."""
    dates = counts.index; s_i = list(counts.columns).index(c["series"]); C = counts.to_numpy().T.astype(float); year = c["year"]
    S7 = rolling7(C)[s_i]; thr = np.array([ewarn_threshold(C, t)[s_i] for t in range(C.shape[1])])
    a = res[(res.h == 0) & (res["mode"] == c["mode"]) & (res.model == "tfm") & (res.series == c["series"]) & (res.year == year)].sort_values("origin")
    sel = (dates.year == year) & (dates.month >= 5)
    _fonts(); fig, (ax, ax2) = plt.subplots(2, 1, figsize=(9, 5.4), dpi=170, sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    ax.plot(dates[sel], S7[sel], color=LINE["primary"], lw=2.2, label="7-day case count (final data)")
    ax.plot(dates[sel], thr[sel], color=N["600"], lw=1.2, ls="--", label="EWARN threshold (2 × mean of previous 3 weeks, ≥ 3)")
    ax2.plot(a.origin, a.prob, color=LINE["blue"], lw=1.6, label="Model: probability of crossing the threshold within 14 days")
    ax2.axhline(0.5, color=N["400"], lw=1, ls=":"); ax2.set_ylim(0, 1.02); ax2.set_ylabel("Probability")
    for t in episodes(S7, thr):
        if dates[t].year == year and 6 <= dates[t].month <= 12:
            for axx in (ax, ax2): axx.axvline(dates[t], color=LINE["alert"], lw=1, ls=":")
    ax.set_ylabel("Cases"); ax.set_title(f"{nm(c['series'])}, {year} (context mode: {c['mode']}); red dotted lines = actual crossing days", loc="left", fontsize=11)
    ax.legend(loc="upper left", fontsize=8); ax2.legend(loc="upper left", fontsize=8)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def build_en(panel: str | None = None, figures: bool = False) -> dict:
    """docs/en/dengue/ from the published docs/dengue/data.json (no backtest files needed).

    Figures are drawn only when missing or with figures=True; that needs the local backtest parquet files.
    """
    if not EN:
        raise RuntimeError("build_en() needs FT_LANG=en")
    D = json.loads((SITE_DIR / "data.json").read_text(encoding="utf-8")); tag = D["tag"]
    out = site_root(REPO) / "dengue"; figs = out / "figures"; figs.mkdir(parents=True, exist_ok=True)
    D["illustration"]["figure"] = f"{tag}_illustration_en.png"
    if figures or not all((figs / n).exists() for n in [D["illustration"]["figure"]] + [en_fig(c) for c in D["cases"]]):
        res = pd.concat([pd.read_parquet(f) for f in forecast_files(BT, tag)], ignore_index=True); res["origin"] = pd.to_datetime(res["origin"])
        counts, hist = load_panel(panel or tag)
        name, info = illustration(res, tag, counts, hist, mode=D["main_mode"])
        if (info["series"], info["origin"]) != (D["illustration"]["series"], D["illustration"]["origin"]):
            raise RuntimeError("backtest files differ from docs/dengue/data.json; run the Chinese build first")
        shutil.move(FIGS / name, figs / name)
        for c in D["cases"]:
            case_figure_en(res, counts, c, figs / en_fig(c))
    for name, html in render_html(D).items():
        (out / name).write_text(html, encoding="utf-8")
    return D


def build(tag: str = "dengue", panel: str | None = None, n_sites: int = 20, site_dir: str | Path | None = None, main_mode: str | None = None) -> dict:
    site_dir = Path(site_dir) if site_dir else SITE_DIR
    site_dir.mkdir(parents=True, exist_ok=True); (site_dir / "figures").mkdir(exist_ok=True)
    files = forecast_files(BT, tag)
    res = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True); res["origin"] = pd.to_datetime(res["origin"])
    present = set(res["mode"]); main_mode = main_mode or ("asof_adj" if "asof_adj" in present else sorted(present)[0])
    modes = [main_mode] + [m for m in ("asof_adj", "final", "asof") if m in present and m != main_mode] + sorted(m for m in present if m not in ("asof_adj", "final", "asof", main_mode))
    MODE_LABEL = {m: mode_label(m) for m in modes}
    sweep = pd.read_csv(BT / f"{tag}_alert_sweep.csv"); leads = pd.read_csv(BT / f"{tag}_lead_times.csv")
    det = pd.read_csv(BT / f"{tag}_detectors.csv"); matched = pd.read_csv(BT / f"{tag}_matched.csv"); leads_long = pd.read_csv(BT / f"{tag}_leads_long.csv")
    years = sorted(int(y) for y in res.year.unique())
    counts, hist = load_panel(panel or tag); big = epidemic_years(counts)
    ep_yrs = [y for y in years if y in big]; quiet_yrs = [y for y in years if y not in big]
    counties = sorted({c.split("|")[0] for c in counts.columns}); n_tnkh = sum(region_of(c) == "台南高雄" for c in counts.columns)
    scope_text = (f"台南 + 高雄 {len(counts.columns)} 個鄉鎮" if set(counties) <= set(CITIES)
                  else f"全台 {len(counties)} 縣市 {len(counts.columns)} 個鄉鎮（含台南 + 高雄 {n_tnkh} 區）")
    asof_ref = None   # when the asof ablation was not run in this tag, quote it from the 台南高雄 run (tag dengue)
    if "asof" not in modes and (BT / "dengue_alert_sweep.csv").exists():
        sref = pd.read_csv(BT / "dengue_alert_sweep.csv")
        if "asof" in set(sref["mode"]):
            asof_ref = {"tag": "dengue", "auc_asof": r(sref[(sref["mode"] == "asof") & (sref.model == "tfm")].auc.iloc[0], 3),
                        "auc_adj": r(sref[(sref["mode"] == "asof_adj") & (sref.model == "tfm")].auc.iloc[0], 3)}
    keep_methods = {"EWMA", "CUSUM", f"TimesFM {main_mode} p*=0.3", f"TimesFM {main_mode} p*=0.5"}
    strata_leads = [x for x in (records(pd.read_csv(BT / f"{tag}_strata_leads.csv")) if (BT / f"{tag}_strata_leads.csv").exists() else []) if x["方法"] in keep_methods]
    strata_sweep = [x for x in (records(pd.read_csv(BT / f"{tag}_strata_sweep.csv")) if (BT / f"{tag}_strata_sweep.csv").exists() else []) if x["mode"] == main_mode]
    exj = json.loads((BT / f"{tag}_examples.json").read_text(encoding="utf-8")) if (BT / f"{tag}_examples.json").exists() else {}
    examples, practical = exj.get("examples", {}), exj.get("summary", {})
    dh = hist.sum(axis=(0, 1)).astype(float); cdf = np.cumsum(dh) / dh.sum()
    delay = {"median": int(np.searchsorted(cdf, 0.5)), "p95": int(np.searchsorted(cdf, 0.95)),
             "recent7_complete": r(float(np.mean(completeness(hist, hist.shape[1] - 1)[:7])), 3)}   # mean reported share of the last 7 days at an origin
    # --- WIS / coverage by horizon
    g = res[res.h > 0].groupby(["mode", "model", "h"]).agg(wis=("wis", "mean"), cov80=("cov80", "mean")).reset_index()
    wis_by_h = {m: {mdl: [r(v, 2) for v in g[(g["mode"] == m) & (g.model == mdl)].sort_values("h").wis] for mdl in ("tfm", "naive", "snaive")} for m in modes}
    cov_by_h = {m: {mdl: [r(v, 3) for v in g[(g["mode"] == m) & (g.model == mdl)].sort_values("h").cov80] for mdl in ("tfm", "naive")} for m in modes}
    h7 = res[res.h == 7].assign(kind=lambda d: np.where(d.year.isin(big), "epidemic", "quiet")).groupby(["mode", "model", "kind"]).wis.mean()
    wis_h7 = {m: {mdl: {k: r(h7.get((m, mdl, k), np.nan), 2) for k in ("epidemic", "quiet")} for mdl in ("tfm", "naive", "snaive")} for m in modes}
    # --- alerts: AUC, sweep, calibration (weekly aggregation as in the report)
    auc = {m: {mdl: r(sweep[(sweep["mode"] == m) & (sweep.model == mdl)].auc.iloc[0], 3) for mdl in ("tfm", "naive", "snaive")} for m in modes}
    sw = {m: sweep[(sweep["mode"] == m) & (sweep.model == "tfm")].sort_values("p_star") for m in modes}
    sweep_json = {m: {"p": sw[m].p_star.round(2).tolist(), "sens": sw[m].sensitivity.round(3).tolist(), "far": sw[m].false_alarm_per100.round(2).tolist(),
                      "ppv": sw[m].ppv.round(3).tolist(), "alerts": sw[m].alerts.astype(int).tolist(), "n_weeks": int(sw[m].n_weeks.iloc[0]), "event_weeks": int(sw[m].event_weeks.iloc[0])} for m in modes}
    anyr = res[(res.h == 0) & (res.model == "tfm") & (res["mode"] == main_mode)].copy(); anyr["week"] = anyr.origin.dt.to_period("W")
    wk = anyr.groupby(["series", "week"]).agg(prob=("prob", "max"), event=("event", "max")).reset_index()
    bins = np.array([0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0001]); idx = np.digitize(wk.prob, bins) - 1
    calib = [{"bin": f"{bins[i]:.1f}–{bins[i+1] if i < 9 else 1.0:.1f}", "n": int((idx == i).sum()), "observed": r(wk.event[idx == i].mean(), 3) if (idx == i).any() else None, "mid": r((bins[i] + min(bins[i + 1], 1)) / 2, 2)} for i in range(10)]
    # --- leads
    lead_tab = records(leads)
    lead_stats = {}
    for name, grp in leads_long.groupby("method"):
        lv = grp.lead.dropna(); lead_stats[name] = {"detected": r(grp.lead.notna().mean(), 3), "median": r(lv.median(), 1) if len(lv) else None, "ge3": r((lv >= 3).mean(), 3) if len(lv) else None, "n": int(len(grp))}
    # --- workload example (main mode): alerts per township-week × n_sites
    work = []
    for _, row in sw[main_mode].iterrows():
        p = round(float(row.p_star), 1); ls = lead_stats.get(f"TimesFM {main_mode} p*={p}", {})
        work.append({"p": p, "sens": r(row.sensitivity, 2), "far": r(row.false_alarm_per100, 2), "ppv": r(row.ppv, 2),
                     "alerts_per_site_week": r(row.alerts / row.n_weeks, 4), "alerts_week_district": r(row.alerts / row.n_weeks * n_sites, 1),
                     "false_week_district": r(row.alerts / row.n_weeks * n_sites * (1 - (row.ppv if not np.isnan(row.ppv) else 0)), 1),
                     "detected": ls.get("detected"), "lead_median": ls.get("median")})
    cal_metrics = records(pd.read_csv(BT / f"{tag}_calibration_metrics.csv")) if (BT / f"{tag}_calibration_metrics.csv").exists() else []
    cal_bins = pd.read_csv(BT / f"{tag}_calibration_bins.csv") if (BT / f"{tag}_calibration_bins.csv").exists() else None
    cal_bins_json = [{"bin": r_.bin, "n": int(r_.n_raw), "pred_raw": r(r_.mean_pred_raw), "obs_raw": r(r_.observed_raw), "pred_cal": r(r_.mean_pred_cal), "obs_cal": r(r_.observed_cal)} for r_ in cal_bins.itertuples()] if cal_bins is not None else []
    sweep_fine = pd.read_csv(BT / f"{tag}_sweep_calibrated.csv") if (BT / f"{tag}_sweep_calibrated.csv").exists() else None
    sweep_raw_fine = records(sweep_fine[sweep_fine.version == "raw"]) if sweep_fine is not None else []
    tiers = records(pd.read_csv(BT / f"{tag}_two_tier.csv")) if (BT / f"{tag}_two_tier.csv").exists() else []
    cost_loss = records(pd.read_csv(BT / f"{tag}_cost_loss.csv")) if (BT / f"{tag}_cost_loss.csv").exists() else []
    tiers_tfm, tiers_strata, tiers_model = tiers, [], "tfm"
    dep = DEPLOYED_TIERS.get(tag)
    if dep and (BT / f"{dep}_two_tier.csv").exists():                      # 集成版（每日預警的標示依此）
        tiers, tiers_model = records(pd.read_csv(BT / f"{dep}_two_tier.csv")), "ensp_" + dep.split("_ensp_", 1)[1]
        cost_loss = records(pd.read_csv(BT / f"{dep}_cost_loss.csv")) if (BT / f"{dep}_cost_loss.csv").exists() else cost_loss
        tiers_strata = records(pd.read_csv(BT / f"{dep}_two_tier_strata.csv")) if (BT / f"{dep}_two_tier_strata.csv").exists() else []
    # recommended pair: alert tier = highest sensitivity with <= 0.5 false work orders/week for n_sites; watch tier = 0.3
    rec = None
    if tiers:
        ok = [t for t in tiers if t["watch_p"] == 0.3 and t[f"false_orders_week_{n_sites}"] <= 0.5]
        rec = max(ok, key=lambda t: t["alert_sensitivity"]) if ok else min(tiers, key=lambda t: t[f"false_orders_week_{n_sites}"])
    fig_name, illus = illustration(res, tag, counts, hist, mode=main_mode)
    for f in [f for f in FIGS.glob(f"{tag}_*.png") if not f.stem.endswith("_en")]:
        shutil.copy(f, site_dir / "figures" / f.name)
    cases = records(pd.read_csv(BT / f"{tag}_cases.csv")) if (BT / f"{tag}_cases.csv").exists() else []   # [{year, series, mode, figure}]
    data = {"generated_at": dt.datetime.now().astimezone().isoformat(timespec="minutes"), "years": years, "n_series": int(res.series.nunique()),
            "n_origins_per_year": int(res[(res.h == 1) & (res.model == "tfm") & (res["mode"] == modes[0])].groupby("year").origin.nunique().iloc[0]),
            "modes": modes, "mode_label": MODE_LABEL, "hs": HS, "wis_by_h": wis_by_h, "cov_by_h": cov_by_h, "wis_h7": wis_h7, "auc": auc, "sweep": sweep_json,
            "calibration": calib, "lead_table": lead_tab, "lead_stats": lead_stats, "detectors": records(det), "matched": records(matched),
            "workload": work, "n_sites_example": n_sites, "illustration": {"figure": fig_name, **illus}, "cases": cases,
            "calibration": {"metrics": cal_metrics, "bins": cal_bins_json}, "sweep_raw_fine": sweep_raw_fine, "tiers": tiers, "cost_loss": cost_loss, "recommended": rec,
            "tiers_model": tiers_model, "tiers_tfm": tiers_tfm, "tiers_strata": tiers_strata,
            "n_events": int(leads_long[leads_long.method == "CUSUM"].shape[0]),
            "n_events_epidemic": int(pd.to_datetime(leads_long[leads_long.method == "CUSUM"].crossing).dt.year.isin(big).sum()),
            "epidemic_years": ep_yrs, "quiet_years": quiet_yrs, "panel_start": str(counts.index[0].date()), "panel_end": str(counts.index[-1].date()), "delay": delay,
            "tag": tag, "scope_text": scope_text, "counties": counties, "n_tnkh": int(n_tnkh), "asof_ref": asof_ref, "main_mode": main_mode,
            "strata_leads": strata_leads, "strata_sweep": strata_sweep, "examples": examples, "practical": practical}
    (site_dir / "data.json").write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, default=str), encoding="utf-8")
    for name, html in render_html(data).items():
        (site_dir / name).write_text(html, encoding="utf-8")
    return data


def _timeline_table(tl: dict, label_known: str = L("警示當天已知", "Known on alert day")) -> str:
    """Compact daily table: dates / final onset counts / counts known at the origin; alert & crossing days marked."""
    marks = set(tl.get("marks", []))
    head = "".join(f"<th class='num{' mark' if d in marks else ''}'>{d}</th>" for d in tl["dates"])
    row = lambda name, vals: f"<tr><td>{name}</td>" + "".join(f"<td class='num{' mark' if d in marks else ''}'>{'' if v is None else (int(v) if float(v).is_integer() else v)}</td>" for d, v in zip(tl["dates"], vals)) + "</tr>"
    return (L(f"<div class='tbl-wrap'><table class='tbl compact mini'><thead><tr><th>日期</th>{head}</tr></thead><tbody>{row('實際發病數（事後）', tl['final'])}"
            f"{row(label_known, tl['known'])}{row('完整度校正後', tl['adjusted'])}</tbody></table></div>", f"<div class='tbl-wrap'><table class='tbl compact mini'><thead><tr><th>Date</th>{head}</tr></thead><tbody>{row('Actual onsets (final)', tl['final'])}" f"{row(label_known, tl['known'])}{row('Completeness-adjusted', tl['adjusted'])}</tbody></table></div>"))


def plain_language_section(D: dict) -> str:
    """05 白話解讀：三個實務問題 + 真實案例（數字全部來自 {tag}_examples.json / strata CSV）。"""
    P = D["practical"]; EX = D["examples"]; fmt = lambda v, nd=2: "—" if v is None else f"{v:,.{nd}f}"
    ST = P["season_table"]; RV = P["rule_vs_model"]; SL = D.get("strata_leads", [])
    def srow(p, region, etype):
        return next((r for r in ST if float(r["p_star"]) == p and r["區域"] == region and r["事件型態"] == etype), None)
    def rrow(region, key):
        return next((r for r in RV if r["區域"] == region and key in r["方法"]), None)
    def lrow(region, etype, key):
        return next((r for r in SL if r["區域"] == region and r["事件型態"] == etype and key in str(r["方法"])), None)
    o3, o5 = srow(0.3, "其他縣市", "下限群聚"), srow(0.5, "其他縣市", "下限群聚")
    e3, e5 = srow(0.3, "台南高雄", "流行中加速"), srow(0.5, "台南高雄", "流行中加速")
    r1, r2, m3, m5 = rrow("其他縣市", "≥ 1 例"), rrow("其他縣市", "≥ 2 例"), rrow("其他縣市", "p*=0.3"), rrow("其他縣市", "p*=0.5")
    AQ = P.get("auc_quiet", {}).get("其他縣市", {}); FAM = [x for x in P.get("rule_family", []) if x["區域"] == "其他縣市"]
    fam_rows = "".join(f"<tr class='{'baseline' if str(x['方法']).startswith('規則') else ''}'><td>{dv(x['方法'])}</td><td class='num'>{x['敏感度']:.2f}</td><td class='num'>{x['假警報/100']:.2f}</td><td class='num'>{x['PPV']:.2f}</td><td class='num'>{x['每季真警示']:.0f}</td><td class='num'>{x['每季假警報']:.0f}</td></tr>" for x in FAM)
    fam_html = (L(f"""<div class="tbl-wrap" style="margin-top:14px"><table class="tbl compact"><thead><tr><th>平靜區（其他縣市 {AQ.get('townships', '—')} 鄉鎮）第一個群聚層：同一條取捨曲線</th><th class="num">敏感度（週）</th><th class="num">假警報 / 100 鄉鎮週</th><th class="num">PPV</th><th class="num">每季真警示</th><th class="num">每季假警報</th></tr></thead><tbody>{fam_rows}</tbody></table>
    <p class="source">以「已通報數」排序的 AUC {AQ.get('raw7', float('nan')):.2f}（校正後 {AQ.get('adj7', float('nan')):.2f}），模型機率 {AQ.get('model', float('nan')):.2f}：在這一層模型的排序能力沒有超過「剛通報幾例」。事件週只占 {100 * AQ.get('event_weeks', 0) / max(AQ.get('weeks', 1), 1):.1f}%，所以不論哪種方法 PPV 都低，這是基準率的效果；敏感度與假警報率本身不受不平衡影響，可以直接比。</p></div>""", f"""<div class="tbl-wrap" style="margin-top:14px"><table class="tbl compact"><thead><tr><th>Quiet areas ({AQ.get('townships', '—')} townships in other counties), first-cluster stratum: one trade-off curve</th><th class="num">Sensitivity (weeks)</th><th class="num">False alarms / 100 township-weeks</th><th class="num">PPV</th><th class="num">True alerts per season</th><th class="num">False alarms per season</th></tr></thead><tbody>{fam_rows}</tbody></table>
    <p class="source">Ranking by reported count alone gives an AUC of {AQ.get('raw7', float('nan')):.2f} ({AQ.get('adj7', float('nan')):.2f} after completeness adjustment); the model probability gives {AQ.get('model', float('nan')):.2f}. In this stratum the model does not rank better than “how many cases were just reported”. Event weeks are only {100 * AQ.get('event_weeks', 0) / max(AQ.get('weeks', 1), 1):.1f}% of all weeks, so PPV is low for every method; this is a base-rate effect. Sensitivity and the false alarm rate are not affected by the imbalance and can be compared directly.</p></div>""") if FAM else "")
    le3, le5, lc = lrow("台南高雄", "流行中加速", "p*=0.3"), lrow("台南高雄", "流行中加速", "p*=0.5"), lrow("台南高雄", "流行中加速", "CUSUM")
    lo3, loc = lrow("其他縣市", "下限群聚", "p*=0.3"), lrow("其他縣市", "下限群聚", "CUSUM")
    pct = lambda v: f"{100 * v:.0f}%"
    ep_hit = EX.get("epidemic_hits", [{}])[0] if EX.get("epidemic_hits") else None
    ep_txt = (L(f"例如{ep_hit['series'].replace('|', ' ')}：{ep_hit['alert_date']} 當天已通報 {ep_hit['known7']} 例（事後補齊是 {ep_hit['final7_at_alert']:.0f} 例），模型給 {ep_hit['prob']:.2f} 的機率；"
              f"{ep_hit['cross']} 突破閾值 {ep_hit['thr']:.0f}，之後兩週 7 日累計最高到 {ep_hit['s7_max14']:.0f} 例。", f"For example, {nm(ep_hit['series'])}: on {ep_hit['alert_date']}, {ep_hit['known7']} cases had been reported ({ep_hit['final7_at_alert']:.0f} after later reports came in) and the model gave a probability of {ep_hit['prob']:.2f}; " f"on {ep_hit['cross']} the count crossed the threshold of {ep_hit['thr']:.0f}, and the 7-day count peaked at {ep_hit['s7_max14']:.0f} cases over the next two weeks. ") if ep_hit else "")
    def card(title, items):
        return f"<div class='card'><h3>{title}</h3><ul class='findings readme'>{''.join(f'<li>{x}</li>' for x in items)}</ul></div>"
    q1 = card(L("1. 這個模型實務上真的有幫助嗎？幫到的是什麼？", "1. Does this model help in practice, and with what?"), [
        L(f"<b>流行已經開始的地區：有幫助。</b>在「下一波升級」前，模型 p* = 0.3 抓到 {pct(le3['偵測到的事件比例'])} 的升級事件、提前中位數 {le3['前置時間中位數（天）']:.0f} 天；p* = 0.5 抓到 {pct(le5['偵測到的事件比例'])}、提前 {le5['前置時間中位數（天）']:.0f} 天。CUSUM 抓到 {pct(lc['偵測到的事件比例'])} 但只提前 {lc['前置時間中位數（天）']:.0f} 天。{ep_txt}這幾天可以用來排噴藥、孳清、增開篩檢站的優先順序。", f"<b>Areas where an epidemic has already started: yes.</b> Before the next escalation, the model at p* = 0.3 catches {pct(le3['偵測到的事件比例'])} of escalation events with a median lead of {le3['前置時間中位數（天）']:.0f} days; at p* = 0.5 it catches {pct(le5['偵測到的事件比例'])} with a lead of {le5['前置時間中位數（天）']:.0f} days. CUSUM catches {pct(lc['偵測到的事件比例'])}, but with a lead of only {lc['前置時間中位數（天）']:.0f} days. {ep_txt}Those days can be used to prioritise insecticide spraying, breeding-site removal and extra screening stations."),
        L(f"<b>平靜區的第一個群聚：幫助有限。</b>模型抓到 {pct(lo3['偵測到的事件比例'])}、提前 {lo3['前置時間中位數（天）']:.0f} 天，但它的訊號幾乎就是「剛通報了 1 例」被通報完整度校正放大（發病 1–2 天內通報的 1 例會被估成 4–5 例）。一條「最近 7 天通報 ≥ 1 例就注意」的簡單規則抓到 {pct(r1['偵測到的事件比例'])}、提前 {r1['前置中位數（天）']:.0f} 天，代價是假警報為模型 p* = 0.3 的 {r1['假警報/100'] / m3['假警報/100']:.0f} 倍；把假警報率拉到一樣時，模型和「已通報 ≥ k 例」的規則幾乎落在同一條取捨曲線上（下表），模型在這一層沒有加到「剛通報幾例」以外的資訊。台灣現行每一例本土病例都會疫調與孳清，這個情境下模型沒有超越現行做法。", f"<b>First cluster in a quiet area: limited help.</b> The model catches {pct(lo3['偵測到的事件比例'])} with a lead of {lo3['前置時間中位數（天）']:.0f} days, but its signal is mostly “one case was just reported”, amplified by the completeness adjustment (1 case reported within 1–2 days of onset is estimated as 4–5 cases). A simple rule, “watch as soon as ≥ 1 case is reported in the past 7 days”, catches {pct(r1['偵測到的事件比例'])} with a lead of {r1['前置中位數（天）']:.0f} days, at the cost of {r1['假警報/100'] / m3['假警報/100']:.0f} times the false alarms of the model at p* = 0.3. At equal false alarm rates, the model and the “≥ k reported cases” rules fall on almost the same trade-off curve (table below), so in this stratum the model adds nothing beyond the number of cases just reported. Taiwan already investigates every local case and removes breeding sites around it; here the model does not improve on current practice."),
        L(f"<b>完全幫不上的：整批出現的群聚。</b>其他縣市的第一個群聚有 {pct(P['share_batch_other'])} 在突破前兩週的已通報數是 0，病例是疫調後一次補進資料的（例如 {'、'.join(m['series'].replace('|', ' ') + ' ' + m['cross'][:4] for m in EX.get('misses', [])[:3])}）。沒有任何模型能從 0 預測，EWARN 規則與模型同一天才知道。另外 {pct(P['share_small_other'])} 的第一個群聚兩週內不超過 5 例，本來就會自己結束。", f"<b>No help at all: clusters that appear in one batch.</b> In other counties, {pct(P['share_batch_other'])} of first clusters had 0 reported cases in the two weeks before crossing; the cases were added to the data all at once after an outbreak investigation (for example {', '.join(nm(m['series']) + ' in ' + m['cross'][:4] for m in EX.get('misses', [])[:3])}). No model can predict from 0, and the EWARN rule finds out on the same day as the model. Another {pct(P['share_small_other'])} of first clusters have no more than 5 cases in two weeks and end on their own."),
        L("<b>所以它的角色</b>是「流行期的優先順序工具」加上「把不確定性量化成可以排班的機率」，不是「平靜區的群聚偵測器」。", "<b>Its role, therefore,</b> is a tool for setting priorities during an epidemic, plus a way to turn uncertainty into probabilities that can be used for scheduling. It is not a cluster detector for quiet areas.")])
    q2 = card(L("2. 敏感度、特異度、PPV 這樣算好嗎？會有多少假警報、漏掉多少？", "2. Are these sensitivity, specificity and PPV values good? How many false alarms and misses?"), [
        L(f"<b>特異度看起來很高（{100 * (1 - m5['假警報/100'] / 100):.1f}%，p* = 0.5）</b>，因為鄉鎮週絕大多數沒事；真正要看的是 PPV 與每季的警示數。", f"<b>Specificity looks very high ({100 * (1 - m5['假警報/100'] / 100):.1f}%, p* = 0.5)</b> because almost nothing happens in most township-weeks. PPV and the number of alerts per season are what matter."),
        L(f"<b>平靜區（其他縣市 {o5['鄉鎮數']} 個鄉鎮，一個流行季 6–12 月）</b>p* = 0.5：平均 {o5['每季警示週']:.0f} 次警示，{o5['每季真警示']:.0f} 次對應真事件、{o5['每季假警示']:.0f} 次假；事件週 {o5['每季事件週']:.0f} 個、漏掉 {o5['每季漏掉']:.0f} 個（約一半是整批出現、看不到的）。p* = 0.3：{o3['每季警示週']:.0f} 次警示、{o3['每季真警示']:.0f} 真、{o3['每季假警示']:.0f} 假。PPV {m5['PPV']:.2f}：每 {1 / max(m5['PPV'], 0.01):.0f} 張查證單約 1 張真。", f"<b>Quiet areas ({o5['鄉鎮數']} townships in other counties, one season, June–December).</b> p* = 0.5: {o5['每季警示週']:.0f} alerts on average, of which {o5['每季真警示']:.0f} match a real event and {o5['每季假警示']:.0f} are false; {o5['每季事件週']:.0f} event weeks, {o5['每季漏掉']:.0f} missed (about half appear in one batch and cannot be seen in advance). p* = 0.3: {o3['每季警示週']:.0f} alerts, {o3['每季真警示']:.0f} true, {o3['每季假警示']:.0f} false. PPV {m5['PPV']:.2f}: about 1 true alert in every {1 / max(m5['PPV'], 0.01):.0f} verification orders."),
        L(f"<b>流行區流行中（台南高雄 {e5['鄉鎮數']} 區，{e5['季數']} 個流行季）</b>p* = 0.5：每季 {e5['每季警示週']:.0f} 次警示，{e5['每季真警示']:.0f} 真、{e5['每季假警示']:.0f} 假（PPV {e5['每季真警示'] / max(e5['每季警示週'], 1):.2f}）；事件週 {e5['每季事件週']:.0f} 個、漏 {e5['每季漏掉']:.0f} 個。p* = 0.3：{e3['每季警示週']:.0f} 次、{e3['每季真警示']:.0f} 真、{e3['每季假警示']:.0f} 假。", f"<b>Endemic areas during an epidemic ({e5['鄉鎮數']} districts in Tainan and Kaohsiung, {e5['季數']} epidemic seasons).</b> p* = 0.5: {e5['每季警示週']:.0f} alerts per season, {e5['每季真警示']:.0f} true and {e5['每季假警示']:.0f} false (PPV {e5['每季真警示'] / max(e5['每季警示週'], 1):.2f}); {e5['每季事件週']:.0f} event weeks, {e5['每季漏掉']:.0f} missed. p* = 0.3: {e3['每季警示週']:.0f} alerts, {e3['每季真警示']:.0f} true, {e3['每季假警示']:.0f} false."),
        L(f"<b>好不好：</b>流行期可以接受（PPV 近八成，平均每區每季約 1 次警示）；平靜區不好（PPV 不到兩成），但假警報的絕對量不大：{o5['鄉鎮數']} 個鄉鎮一季 {o5['每季假警示']:.0f} 次，平均一個鄉鎮十年才 1 次。平靜區的主要問題是<b>漏報</b>：每 5 個事件漏 4 個，而且漏掉的包括最大的幾次。", f"<b>Good or not?</b> Acceptable during an epidemic (PPV close to 80%, about 1 alert per district per season). Not good in quiet areas (PPV below 20%), although the absolute number of false alarms is small: {o5['每季假警示']:.0f} per season across {o5['鄉鎮數']} townships, or about one per township in ten years. The main problem in quiet areas is <b>missed events</b>: 4 out of every 5 are missed, including the largest ones."),
        L("<b>建議用法：</b>平靜區用「有新個案就注意」的規則；模型只在流行區或最近已有病例的鄉鎮啟用兩級門檻。", "<b>Suggested use:</b> in quiet areas, use the rule “watch whenever a new case appears”; switch on the model’s two-tier cut-offs only in endemic areas or in townships with recent cases.")])
    def ex_hit(e):
        return (L(f"<div class='card'><h3>偵測到：{e['series'].replace('|', ' ')} {e['cross'][:4]}</h3><div class='sub'>{e['alert_date']} 警示（機率 {e['prob']:.2f}，當天已通報 {e['known7']} 例）→ {e['cross']} 突破閾值 {e['thr']:.0f} 例，提前 {e['lead']} 天；之後兩週 7 日累計最高 {e['s7_max14']:.0f} 例、共 {e['cases_next14']:.0f} 例</div>{_timeline_table(e['timeline'])}</div>", f"<div class='card'><h3>Detected: {nm(e['series'])}, {e['cross'][:4]}</h3><div class='sub'>Alert on {e['alert_date']} (probability {e['prob']:.2f}; {e['known7']} cases reported by that day) → crossed the threshold of {e['thr']:.0f} cases on {e['cross']}, a lead of {e['lead']} days; over the next two weeks the 7-day count peaked at {e['s7_max14']:.0f}, with {e['cases_next14']:.0f} cases in total</div>{_timeline_table(e['timeline'])}</div>"))
    def ex_epi(e):
        return (L(f"<div class='card'><h3>流行中偵測到：{e['series'].replace('|', ' ')} {e['cross'][:4]}</h3><div class='sub'>{e['alert_date']} 警示（機率 {e['prob']:.2f}，當天已通報 {e['known7']} 例、事後補齊 {e['final7_at_alert']:.0f} 例）→ {e['cross']} 7 日累計 {e['s7_cross']:.0f} 例突破閾值 {e['thr']:.0f}，提前 {e['lead']} 天；之後兩週最高 {e['s7_max14']:.0f} 例</div>{_timeline_table(e['timeline'])}</div>", f"<div class='card'><h3>Detected during an epidemic: {nm(e['series'])}, {e['cross'][:4]}</h3><div class='sub'>Alert on {e['alert_date']} (probability {e['prob']:.2f}; {e['known7']} cases reported by that day, {e['final7_at_alert']:.0f} after later reports) → on {e['cross']} the 7-day count reached {e['s7_cross']:.0f} and crossed the threshold of {e['thr']:.0f}, a lead of {e['lead']} days; peak over the next two weeks {e['s7_max14']:.0f} cases</div>{_timeline_table(e['timeline'])}</div>"))
    def ex_miss(e):
        return (L(f"<div class='card'><h3>漏掉：{e['series'].replace('|', ' ')} {e['cross'][:4]}</h3><div class='sub'>突破前最後一個起點 {e['last_origin']} 已通報 {e['known14']} 例（前兩週事後共 {e['cases_prev14']:.0f} 例），模型機率 {e['prob']:.2f}；{e['cross']} 一天內 7 日累計跳到 {e['s7_max14']:.0f} 例、之後兩週共 {e['cases_next14']:.0f} 例。整批出現，事前看不到。</div>{_timeline_table(e['timeline'], '最後起點已知')}</div>", f"<div class='card'><h3>Missed: {nm(e['series'])}, {e['cross'][:4]}</h3><div class='sub'>At the last origin before crossing, {e['last_origin']}, {e['known14']} cases had been reported ({e['cases_prev14']:.0f} in the previous two weeks in the final data) and the model probability was {e['prob']:.2f}; on {e['cross']} the 7-day count jumped to {e['s7_max14']:.0f} in one day, with {e['cases_next14']:.0f} cases over the next two weeks. The cases appeared in one batch and could not be seen in advance.</div>{_timeline_table(e['timeline'], 'Known at last origin')}</div>"))
    def ex_fa(e):
        return (L(f"<div class='card'><h3>假警報：{e['series'].replace('|', ' ')} {e['origin'][:4]}</h3><div class='sub'>{e['origin']} 已通報 {e['known7']} 例，完整度校正後估成 {e['adj7']:.1f} 例，模型機率 {e['prob']:.2f}；事後那 7 天其實只有 {e['final7']:.0f} 例，之後兩週 {e['cases_next14']:.0f} 例，最高 7 日累計 {e['max_s7_next14']:.0f}。</div>{_timeline_table(e['timeline'])}</div>", f"<div class='card'><h3>False alarm: {nm(e['series'])}, {e['origin'][:4]}</h3><div class='sub'>On {e['origin']}, {e['known7']} cases had been reported, estimated as {e['adj7']:.1f} after completeness adjustment, and the model probability was {e['prob']:.2f}. The final count for those 7 days was only {e['final7']:.0f}; the next two weeks had {e['cases_next14']:.0f} cases, with a peak 7-day count of {e['max_s7_next14']:.0f}.</div>{_timeline_table(e['timeline'])}</div>"))
    ex_html = "".join(ex_hit(e) for e in EX.get("hits", [])[:3]) + "".join(ex_epi(e) for e in EX.get("epidemic_hits", [])[:1]) + "".join(ex_miss(e) for e in EX.get("misses", [])[:2]) + "".join(ex_fa(e) for e in EX.get("false_alarms", [])[:2])
    return L(f"""
  <section>
    <div class="section-head"><span class="section-num">05</span><h2>白話解讀：這個模型實務上有什麼用</h2><span class="en">Plain-language reading</span></div>
    <div class="grid-2">{q1}{q2}</div>{fam_html}
    <h3 style="margin-top:22px">3. 實際的例子</h3>
    <div class="sub">每張卡片：模型警示當天看到什麼（已通報數、校正後的估計）、模型說了什麼（機率）、後來發生什麼（事後的實際發病數）。表格中標色的欄位是警示日與突破日。</div>
    <div class="grid-2" style="margin-top:10px">{ex_html}</div>
  </section>""", f"""
  <section>
    <div class="section-head"><span class="section-num">05</span><h2>In plain language: what the model is good for</h2><span class="en">Plain-language reading</span></div>
    <div class="grid-2">{q1}{q2}</div>{fam_html}
    <h3 style="margin-top:22px">3. Real examples</h3>
    <div class="sub">Each card shows what the model saw on the alert day (reported count and adjusted estimate), what it said (probability), and what happened next (final onset counts). Highlighted columns are the alert day and the crossing day.</div>
    <div class="grid-2" style="margin-top:10px">{ex_html}</div>
  </section>""")


def render_html(D: dict) -> dict[str, str]:
    """Three pages: index.html（每日預警，讀 latest.json）、report.html（驗證報告 04–08 節）、method.html（01–03 節）。"""
    fmt = lambda v, nd=2: "—" if v is None else f"{v:,.{nd}f}"
    MM = D["main_mode"]; MM_SHORT = {"asof_adj": L("已通報 ÷ 完整度", "reported ÷ completeness"), }.get(MM, L("貝氏 nowcast", "Bayesian nowcast") if MM.startswith("asof_nc") else MM)
    aa = D["auc"][MM]; sw = D["sweep"][MM]; i5 = sw["p"].index(0.5) if 0.5 in sw["p"] else 4
    ls5 = D["lead_stats"].get(f"TimesFM {MM} p*=0.5", {}); ls3 = D["lead_stats"].get(f"TimesFM {MM} p*=0.3", {})
    w7 = D["wis_h7"][MM]; impr = 100 * (1 - w7["tfm"]["epidemic"] / w7["naive"]["epidemic"])
    wf = D["wis_h7"]["final"]; impr_f = 100 * (1 - wf["tfm"]["epidemic"] / wf["naive"]["epidemic"])
    il = D["illustration"]; cus = next(x for x in D["detectors"] if x["方法"] == "CUSUM"); ewm = next(x for x in D["detectors"] if x["方法"] == "EWMA")
    mc = [m for m in D["matched"] if m["模式"] == MM]
    def matched_row(det):
        m = next((x for x in mc if x["對照偵測器"] == det), None)
        return m
    m_cus, m_ewm = matched_row("CUSUM"), matched_row("EWMA")
    lt = {x['方法']: x for x in D['lead_table']}
    cus_lead, ewm_lead = fmt(lt.get('CUSUM', {}).get('前置時間中位數（天）'), 0), fmt(lt.get('EWMA', {}).get('前置時間中位數（天）'), 0)
    ece_raw = next((m['ece'] for m in D['calibration']['metrics'] if m['version'] == 'raw'), None)
    cov80_adj = D['cov_by_h'][MM]['tfm'][D['hs'].index(7)]
    lead_rows = "".join(f"<tr class='{'best' if x['方法'].startswith(f'TimesFM {MM} p*=0.5') else ('baseline' if not x['方法'].startswith('TimesFM') else '')}'><td>{dv(x['方法'])}</td><td class='num'>{fmt(x['偵測到的事件比例'])}</td><td class='num'>{fmt(x['前置時間中位數（天）'], 1)}</td><td class='num'>{fmt(x['前置 ≥ 3 天的比例'])}</td></tr>" for x in D["lead_table"])
    work_rows = "".join(f"<tr class='{'best' if w['p'] == 0.5 else ''}'><td class='num'>{w['p']}</td><td class='num'>{fmt(w['sens'])}</td><td class='num'>{fmt(w['far'])}</td><td class='num'>{fmt(w['ppv'])}</td><td class='num'>{fmt(w['alerts_week_district'], 1)}</td><td class='num'>{fmt(w['false_week_district'], 1)}</td><td class='num'>{fmt(w['detected'])}</td><td class='num'>{fmt(w['lead_median'], 1)}</td></tr>" for w in D["workload"])
    il_rows = "".join(f"<tr><td class='num'>{x['h']}</td><td>{x['date']}</td><td class='num'>{fmt(x['median'], 0)}</td><td class='num'>{fmt(x['q10'], 0)}–{fmt(x['q90'], 0)}</td><td class='num'><b>{fmt(x['prob'])}</b></td><td class='num'>{fmt(x['truth'], 0)}</td></tr>" for x in il["rows"])
    wis_rows = "".join(f"<tr><td>{dv(D['mode_label'][m])}</td>" + "".join(f"<td class='num'>{fmt(D['wis_by_h'][m][mdl][D['hs'].index(7)])}</td>" for mdl in ("tfm", "naive", "snaive")) + f"<td class='num'>{fmt(D['wis_h7'][m]['tfm']['epidemic'])} / {fmt(D['wis_h7'][m]['naive']['epidemic'])}</td><td class='num'>{fmt(D['cov_by_h'][m]['tfm'][D['hs'].index(7)])}</td><td class='num'>{fmt(D['auc'][m]['tfm'])} / {fmt(D['auc'][m]['naive'])}</td></tr>" for m in D["modes"])
    cal_rows = "".join(L(f"<tr class='{'best' if m['version']=='raw' else ''}'><td>{ {'raw': '原始機率', 'isotonic (LOYO)': '等張回歸（留一年）', 'Platt (LOYO)': 'Platt（留一年）'}.get(m['version'], m['version']) }</td><td class='num'>{m['brier']:.4f}</td><td class='num'>{m['logloss']:.3f}</td><td class='num'>{m['ece']:.3f}</td><td class='num'>{m['auc']:.3f}</td></tr>", f"<tr class='{'best' if m['version']=='raw' else ''}'><td>{ {'raw': 'Raw probability', 'isotonic (LOYO)': 'Isotonic regression (leave one year out)', 'Platt (LOYO)': 'Platt (leave one year out)'}.get(m['version'], m['version']) }</td><td class='num'>{m['brier']:.4f}</td><td class='num'>{m['logloss']:.3f}</td><td class='num'>{m['ece']:.3f}</td><td class='num'>{m['auc']:.3f}</td></tr>") for m in D['calibration']['metrics'])
    ns = D['n_sites_example']; rec = D.get('recommended')
    tier_rows = "".join(f"<tr class='{'best' if rec and t['watch_p']==rec['watch_p'] and t['alert_p']==rec['alert_p'] else ''}'><td class='num'>{t['watch_p']}</td><td class='num'>{t['alert_p']}</td><td class='num'>{fmt(t[f'watch_flags_week_{ns}'],1)}</td><td class='num'>{fmt(t[f'alert_orders_week_{ns}'],1)}</td><td class='num'>{fmt(t[f'false_orders_week_{ns}'],1)}</td><td class='num'>{fmt(t['watch_sensitivity'])}</td><td class='num'>{fmt(t['alert_sensitivity'])}</td><td class='num'>{fmt(t['alert_ppv'])}</td><td class='num'>{fmt(t['events_detected_alert'])}</td><td class='num'>{fmt(t['lead_median_alert'],1)}</td><td class='num'>{fmt(t['watch_earlier_than_alert'])}</td><td class='num'>{fmt(t['days_watch_to_alert_median_if_earlier'],1)}</td></tr>" for t in D['tiers'])
    ens = D.get('tiers_model', 'tfm') != 'tfm'
    tfm_rec = next((t for t in D.get('tiers_tfm', []) if rec and t['watch_p'] == rec['watch_p'] and t['alert_p'] == rec['alert_p']), None)
    strata_rows = "".join(f"<tr><td style='white-space:nowrap'>{dv(t['stratum'])}</td><td class='num'>{t['n_events']}</td><td class='num'>{fmt(t[f'watch_flags_week_{ns}'],2)}</td><td class='num'>{fmt(t[f'alert_orders_week_{ns}'],2)}</td><td class='num'>{fmt(t[f'false_orders_week_{ns}'],2)}</td><td class='num'>{fmt(t['alert_sensitivity'])}</td><td class='num'>{fmt(t['alert_ppv'])}</td><td class='num'>{fmt(t['events_detected_alert'])}</td><td class='num'>{fmt(t['lead_median_alert'],1)}</td></tr>"
                          for t in D.get('tiers_strata', []) if rec and t['watch_p'] == rec['watch_p'] and t['alert_p'] == rec['alert_p'])
    tfm_cmp = (L(f"同一組門檻下單用 TimesFM：每週 {fmt(tfm_rec[f'alert_orders_week_{ns}'],2)} 張查證單（假 {fmt(tfm_rec[f'false_orders_week_{ns}'],2)} 張）、警示敏感度 {fmt(tfm_rec['alert_sensitivity'])}、PPV {fmt(tfm_rec['alert_ppv'])}；"
               f"集成為 {fmt(rec[f'alert_orders_week_{ns}'],2)} 張（假 {fmt(rec[f'false_orders_week_{ns}'],2)} 張）、{fmt(rec['alert_sensitivity'])}、{fmt(rec['alert_ppv'])}，假警報較少、偵測較多。", f"With the same cut-offs, TimesFM alone gives {fmt(tfm_rec[f'alert_orders_week_{ns}'],2)} verification orders per week ({fmt(tfm_rec[f'false_orders_week_{ns}'],2)} false), alert sensitivity {fmt(tfm_rec['alert_sensitivity'])} and PPV {fmt(tfm_rec['alert_ppv'])}; " f"the ensemble gives {fmt(rec[f'alert_orders_week_{ns}'],2)} ({fmt(rec[f'false_orders_week_{ns}'],2)} false), {fmt(rec['alert_sensitivity'])} and {fmt(rec['alert_ppv'])}: fewer false alarms and more detections.")) if (ens and tfm_rec) else ""
    tier_strata_html = ((L(f'<div class="sub" style="margin-top:10px">建議組合分層（同樣以 {ns} 站換算）：轄區的工作量依它在哪裡、在不在流行年差數倍；流行年 = 台南 + 高雄本土病例 ≥ 1,000 例的年份。</div>'
                    '<div class="tbl-wrap"><table class="tbl compact"><thead><tr><th style="white-space:nowrap">分層</th><th class="num">事件</th><th class="num">注意/週</th><th class="num">警示單/週</th><th class="num">其中假</th><th class="num">警示敏感度</th><th class="num">警示 PPV</th><th class="num">警示偵測事件</th><th class="num">警示前置</th></tr></thead>'
                    f'<tbody>{strata_rows}</tbody></table></div>', f'<div class="sub" style="margin-top:10px">Recommended pair by stratum (also scaled to {ns} sites): workload differs several-fold depending on where the jurisdiction is and whether it is an epidemic year. Epidemic year = a year with ≥ 1,000 local cases in Tainan and Kaohsiung combined.</div>' '<div class="tbl-wrap"><table class="tbl compact"><thead><tr><th style="white-space:nowrap">Stratum</th><th class="num">Events</th><th class="num">Watch/week</th><th class="num">Alert orders/week</th><th class="num">Of which false</th><th class="num">Alert sensitivity</th><th class="num">Alert PPV</th><th class="num">Events detected by alert</th><th class="num">Alert lead (days)</th></tr></thead>' f'<tbody>{strata_rows}</tbody></table></div>')) if strata_rows else "")
    rec_text = (L(f"<b>建議起點：注意 {rec['watch_p']} / 警示 {rec['alert_p']}。</b>{ns} 站的轄區每週約 {fmt(rec[f'watch_flags_week_{ns}'],1)} 個注意標示、{fmt(rec[f'alert_orders_week_{ns}'],1)} 張查證單（其中約 {fmt(rec[f'false_orders_week_{ns}'],1)} 張為假警報）；警示層偵測 {fmt(rec['events_detected_alert'])} 的事件、前置中位數 {fmt(rec['lead_median_alert'],0)} 天，注意層偵測 {fmt(rec['events_detected_watch'])}、前置 {fmt(rec['lead_median_watch'],0)} 天。有警示的事件中 {fmt(rec['watch_earlier_than_alert'])} 先出現注意標示，兩者相隔中位數 {fmt(rec['days_watch_to_alert_median_if_earlier'],0)} 天，注意層因此是給 focal point 預先關注的前哨。{tfm_cmp}", f"<b>Suggested starting point: watch {rec['watch_p']} / alert {rec['alert_p']}.</b> A jurisdiction with {ns} sites gets about {fmt(rec[f'watch_flags_week_{ns}'],1)} watch flags and {fmt(rec[f'alert_orders_week_{ns}'],1)} verification orders per week (about {fmt(rec[f'false_orders_week_{ns}'],1)} of them false alarms). The alert tier detects {fmt(rec['events_detected_alert'])} of events with a median lead of {fmt(rec['lead_median_alert'],0)} days; the watch tier detects {fmt(rec['events_detected_watch'])} with a lead of {fmt(rec['lead_median_watch'],0)} days. Among events with an alert, {fmt(rec['watch_earlier_than_alert'])} had a watch flag first, a median of {fmt(rec['days_watch_to_alert_median_if_earlier'],0)} days earlier, so the watch tier gives the focal point early notice. {tfm_cmp}") if rec else "")
    cl_rows = "".join(f"<tr><td class='num'>{c['C_over_L']}</td><td class='num'>{c['p_star']}</td><td class='num'>{fmt(c['sensitivity'])}</td><td class='num'>{fmt(c['false_alarm_per100'],1)}</td><td class='num'>{fmt(c['ppv'])}</td><td class='num'>{fmt(c['events_detected'])}</td><td class='num'>{fmt(c['lead_median'],1)}</td></tr>" for c in D['cost_loss'])
    asof_auc_txt = fmt(D['auc']['asof']['tfm']) if 'asof' in D['auc'] else (L(f"{fmt(D['asof_ref']['auc_asof'])}（第二輪台南高雄回測）", f"{fmt(D['asof_ref']['auc_asof'])} (round-2 backtest, Tainan and Kaohsiung)") if D.get('asof_ref') else "—")
    n_modes_cn = {2: L("兩", "two"), 3: L("三", "three")}.get(len(D['modes']), str(len(D['modes'])))
    MODE_DESC = {"final": L("<b>final</b>：用最終資料（無延遲，樂觀上限）", "<b>final</b>: final data (no delay; optimistic upper bound)"), "asof": L("<b>asof</b>：只用起點當日已通報者（誠實但尾端偏低）", "<b>asof</b>: only cases reported by the origin day (honest, but the most recent days are too low)"),
                 "asof_adj": L("<b>asof_adj</b>：as-of 除以歷史通報完整度（下限 0.2），第二、三版的主要模式", "<b>asof_adj</b>: as-of counts divided by historical reporting completeness (floor 0.2); the main mode in versions 2 and 3")}
    for m in D['modes']:
        if m not in MODE_DESC:
            MODE_DESC[m] = L(f"<b>{m}</b>：{D['mode_label'][m].split('（', 1)[-1].rstrip('）')}；已通報數加上「依該鄉鎮近一個月發生率估計的未通報數」（Gamma–Poisson），平靜區 1 例仍約 1 例", f"<b>{m}</b>: reported cases plus an estimate of unreported cases based on the township’s incidence over the past month (Bayesian nowcast, Gamma–Poisson); in quiet areas 1 case stays about 1 case") + (L("，本版的主要模式", "; the main mode in this version") if m == MM else "")
    modes_desc = L("；", "; ").join(MODE_DESC[m] for m in ["final", "asof", "asof_adj"] + [x for x in D['modes'] if x not in ("final", "asof", "asof_adj")] if m in D['modes']) + (L("。", ".") if 'asof' in D['modes'] else L("。asof（只用已通報、不校正）在第二輪台南高雄回測已證明不可用，本輪未跑。", ". asof (reported cases only, no adjustment) proved unusable in the round-2 backtest for Tainan and Kaohsiung and was not run in this round."))
    f0 = lambda v: "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.2f}"
    strata_rows = "".join(f"<tr class='{'best' if str(x['方法']).startswith('TimesFM') and str(x['方法']).endswith('0.5') else ('baseline' if not str(x['方法']).startswith('TimesFM') else '')}'><td>{dv(x['區域'])}</td><td>{dv(x['事件型態'])}</td><td class='num'>{x['事件數']}</td><td class='num'>{x['其中平靜年']}</td><td>{dv(x['方法'])}</td><td class='num'>{f0(x['偵測到的事件比例'])}</td><td class='num'>{fmt(x['前置時間中位數（天）'], 1)}</td><td class='num'>{f0(x['前置 ≥ 3 天的比例'])}</td></tr>" for x in D.get('strata_leads', []))
    strata_sweep_rows = "".join(f"<tr><td>{dv(x['區域'])}</td><td>{dv(x['事件型態'])}</td><td class='num'>{x['鄉鎮週']:,}</td><td class='num'>{x['事件週']:,}</td><td class='num'>{f0(x['AUC'])}</td><td class='num'>{x['p_star']}</td><td class='num'>{f0(x['敏感度'])}</td><td class='num'>{fmt(x['假警報/100'], 1)}</td><td class='num'>{f0(x['PPV'])}</td></tr>" for x in D.get('strata_sweep', []))
    strata_html = (L(f"""
    <h3 style="margin-top:22px">分層：區域 × 事件型態</h3>
    <div class="sub">下限群聚 = 閾值在 3 例下限（非流行區的第一個群聚，情境一最在意的狀況）；流行中加速 = 閾值高於下限（流行已在進行）。上表依事件（前置時間），下表依鄉鎮週（{D['main_mode']}，TimesFM）。</div>
    <div class="tbl-wrap"><table class="tbl compact"><thead><tr><th>區域</th><th>事件型態</th><th class="num">事件數</th><th class="num">其中平靜年</th><th>方法</th><th class="num">偵測到的事件比例</th><th class="num">前置中位數（天）</th><th class="num">前置 ≥ 3 天</th></tr></thead><tbody>{strata_rows}</tbody></table></div>
    <div class="tbl-wrap" style="margin-top:10px"><table class="tbl compact"><thead><tr><th>區域</th><th>事件型態</th><th class="num">鄉鎮週</th><th class="num">事件週</th><th class="num">AUC</th><th class="num">p*</th><th class="num">敏感度</th><th class="num">假警報 / 100 週</th><th class="num">PPV</th></tr></thead><tbody>{strata_sweep_rows}</tbody></table></div>""", f"""
    <h3 style="margin-top:22px">Strata: region × event type</h3>
    <div class="sub">First cluster (threshold at floor) = the threshold is at its 3-case floor (the first cluster in a non-endemic area, the situation Scenario 1 cares about most); acceleration during an epidemic = the threshold is above the floor (an epidemic is already under way). The first table is by event (lead time); the second is by township-week ({D['main_mode']}, TimesFM).</div>
    <div class="tbl-wrap"><table class="tbl compact"><thead><tr><th>Region</th><th>Event type</th><th class="num">Events</th><th class="num">In quiet years</th><th>Method</th><th class="num">Share of events detected</th><th class="num">Median lead (days)</th><th class="num">Lead ≥ 3 days</th></tr></thead><tbody>{strata_rows}</tbody></table></div>
    <div class="tbl-wrap" style="margin-top:10px"><table class="tbl compact"><thead><tr><th>Region</th><th>Event type</th><th class="num">Township-weeks</th><th class="num">Event weeks</th><th class="num">AUC</th><th class="num">p*</th><th class="num">Sensitivity</th><th class="num">False alarms / 100 weeks</th><th class="num">PPV</th></tr></thead><tbody>{strata_sweep_rows}</tbody></table></div>""") if D.get('strata_leads') else "")
    plain_html = plain_language_section(D) if D.get("practical") else ""
    cases_html = "".join(L(f"<div class='card'><h3>{c['series'].replace('|', ' ')} {c['year']}：該年 7 日累計最高的鄉鎮</h3><div class='sub'>上：最終資料的 7 日累計與 EWARN 閾值（虛線）；下：模型每個起點給的「14 天內突破閾值」機率（{c['mode']}）；紅色虛線 = 實際突破日</div><img src='figures/{c['figure']}' alt='{c['figure']}' style='width:100%'></div>", f"<div class='card'><h3>{nm(c['series'])}, {c['year']}: township with that year’s highest 7-day count</h3><div class='sub'>Top: 7-day count from final data and the EWARN threshold (dashed); bottom: the model’s probability of crossing the threshold within 14 days at each origin ({c['mode']}); red dotted lines = actual crossing days</div><img src='figures/{en_fig(c)}' alt='{nm(c['series'])} {c['year']}: 7-day case count, EWARN threshold and model crossing probability' style='width:100%'></div>") for c in D["cases"])
    style = f"""<style>.readme li{{margin-bottom:6px}} .callout{{background:var(--p-50);border-left:3px solid var(--p-400);padding:12px 16px;margin:14px 0;font-size:14px}} .steps{{counter-reset:s;list-style:none;padding:0}} .steps li{{position:relative;padding-left:38px;margin-bottom:10px}} .steps li::before{{counter-increment:s;content:counter(s);position:absolute;left:0;top:1px;width:26px;height:26px;border-radius:50%;background:var(--p-500);color:#fff;font-weight:700;font-size:13px;display:grid;place-items:center}} img.fig{{width:100%;border:1px solid var(--n-200);border-radius:4px;background:#fff}} .tbl.mini th,.tbl.mini td{{padding:2px 4px;font-size:11px;white-space:nowrap}} .tbl.mini .mark{{background:var(--p-50);font-weight:700}}    .grid-2 > *, .card {{ min-width: 0; }} .tbl-wrap {{ overflow-x: auto; max-width: 100%; }} #la-rows td:nth-child(-n+2) {{ white-space: nowrap; }}
  </style>
"""
    report_hero = L(f"""<main>
  <div class="hero-kicker">Validation report · {D['generated_at'][:10]}</div>
  <h1 class="page-title">登革熱鄉鎮層級預測式預警：<em>TimesFM 3.0 在承平期資料上的驗證</em></h1>
  <p class="lead">對應 CHG 情境一（複合災難下收容所自報的離線早期警示）第一至二年的驗證工作：以疾管署登革熱每日確定病例，模擬「小區域、每日、低計數」的症候群序列，檢驗時序基礎模型能否在 WHO EWARN 靜態閾值被突破之前數天、帶著不確定區間發出預警。本頁為驗證結果與應用情境（第 04–08 節）；問題定義、資料與方法、模型輸出的讀法（第 01–03 節）見<a href="method.html">方法</a>，每日最新預警見<a href="index.html">預警</a>。</p>
  <div class="meta-strip"><span>資料：疾管署登革熱每日確定病例（本土，居住鄉鎮），<b>{D['scope_text']}</b></span><span>回測年份：<b>{'、'.join(map(str, D['years']))}</b> 年 6–12 月，每 2 天一個起點（每年 {D['n_origins_per_year']} 個）</span><span>模型：TimesFM 3.0（零樣本，未微調）</span></div>

  <div class="kpi-strip">
    <div class="kpi"><div class="label">突破閾值的預警能力（AUC）</div><div class="value">{fmt(aa['tfm'])}</div><div class="sub">只用當日已通報資料 + {MM_SHORT}；naive {fmt(aa['naive'])}、無校正 {asof_auc_txt}</div></div>
    <div class="kpi"><div class="label">前置時間中位數（p* = 0.5）</div><div class="value">{fmt(ls5.get('median'), 0)}<small>天</small></div><div class="sub">EWARN 靜態規則 0 天、CUSUM {cus_lead} 天、EWMA {ewm_lead} 天</div></div>
    <div class="kpi"><div class="label">假警報（p* = 0.5）</div><div class="value">{fmt(sw['far'][i5], 1)}<small>/100 鄉鎮週</small></div><div class="sub">敏感度 {fmt(sw['sens'][i5])}；EWMA {fmt(ewm['每 100 鄉鎮週假警報'])}、CUSUM {fmt(cus['每 100 鄉鎮週假警報'])}</div></div>
    <div class="kpi"><div class="label">7 日累計 WIS vs naive（流行年，h = 7）</div><div class="value">−{impr:.0f}%</div><div class="sub">無通報延遲時 −{impr_f:.0f}%；季節性 naive 對登革熱無用</div></div>
  </div>

""", f"""<main>
  <div class="hero-kicker">Validation report · {D['generated_at'][:10]}</div>
  <h1 class="page-title">Township-level predictive early warning for dengue: <em>validating TimesFM 3.0 on peacetime data</em></h1>
  <p class="lead">Validation work for years 1–2 of CHG Scenario 1 (offline early warning from shelter self-reports during compound disasters). Daily confirmed dengue cases from Taiwan CDC stand in for small-area, daily, low-count syndromic series, to test whether a time-series foundation model can warn, with uncertainty intervals, several days before the static WHO EWARN threshold is crossed. This page covers the validation results and operational use (sections 04–08). The question, data and methods, and how to read the output (sections 01–03) are on the <a href="method.html">Methods</a> page; the latest daily warning is on <a href="index.html">Early warning</a>.</p>
  <div class="meta-strip"><span>Data: Taiwan CDC daily confirmed dengue cases (local cases, township of residence), <b>{scope_en(D)}</b></span><span>Backtest years: <b>{', '.join(map(str, D['years']))}</b>, June–December, one origin every 2 days ({D['n_origins_per_year']} per year)</span><span>Model: TimesFM 3.0 (zero-shot, no fine-tuning)</span></div>

  <div class="kpi-strip">
    <div class="kpi"><div class="label">Skill at predicting a crossing (AUC)</div><div class="value">{fmt(aa['tfm'])}</div><div class="sub">Only data reported by the origin day + {MM_SHORT}; naive {fmt(aa['naive'])}, no adjustment {asof_auc_txt}</div></div>
    <div class="kpi"><div class="label">Median lead time (p* = 0.5)</div><div class="value">{fmt(ls5.get('median'), 0)}<small>days</small></div><div class="sub">Static EWARN rule 0 days, CUSUM {cus_lead} days, EWMA {ewm_lead} days</div></div>
    <div class="kpi"><div class="label">False alarms (p* = 0.5)</div><div class="value">{fmt(sw['far'][i5], 1)}<small>/100 township-weeks</small></div><div class="sub">Sensitivity {fmt(sw['sens'][i5])}; EWMA {fmt(ewm['每 100 鄉鎮週假警報'])}, CUSUM {fmt(cus['每 100 鄉鎮週假警報'])}</div></div>
    <div class="kpi"><div class="label">7-day count WIS vs naive (epidemic years, h = 7)</div><div class="value">−{impr:.0f}%</div><div class="sub">−{impr_f:.0f}% without reporting delay; seasonal naive is of no use for dengue</div></div>
  </div>

""")
    alert_sec = L(f"""  <section id="latest-alerts">
    <div class="section-head"><span class="section-num">01</span><h2>各鄉鎮今天起 14 天的突破機率</h2><span class="en">Live early warning (daily)</span></div>
    <p class="note" id="la-loading">讀取最新預警中；若持續顯示此訊息，代表今天的 latest.json 尚未產生。</p>
    <div class="kpi-strip" id="la-kpis"></div>
    <div style="display:grid;grid-template-columns:minmax(0,1fr);gap:18px">
      <div class="card"><h3>有標示的鄉鎮</h3><div class="sub" id="la-sub"></div><div class="tbl-wrap"><table class="tbl compact"><thead><tr><th>縣市</th><th>鄉鎮</th><th class="num">已知 7 日累計</th><th class="num">校正後</th><th class="num">閾值</th><th class="num" id="la-pend-h">檢驗中（14 天）</th><th class="num">p（7 天）</th><th class="num">p（14 天內）</th><th class="num">TimesFM / 鄰近 KDE</th><th class="num">14 天後 7 日累計中位數（q90）</th><th>標示</th></tr></thead><tbody id="la-rows"></tbody></table></div>
        <p class="source" id="la-notes"></p></div>
      <div class="card"><h3>怎麼讀</h3><ul class="findings readme">
        <li><b>資料</b>：每天下載疾管署開放資料「<a href="https://data.cdc.gov.tw/dataset/dengue-daily-determined-cases-1998">登革熱1998年起每日確定病例統計</a>」（CC0，每日早上更新，內容到前一天），取本土確定病例、依居住地鄉鎮與發病日，作為起點當日可得的快照，再除以同一檔案算出的通報完整度（回測的 asof_adj 模式）。範圍是全台 2008 年起有本土病例的鄉鎮。2026-12-01 前用 NIDSS 網站查詢台南、高雄、屏東 108 鄉鎮，兩個來源在同日快照完全一致；開放資料沒有檢驗中個案。</li>
        <li><b>閾值</b>：EWARN 規則，前 3 週週均值 × 2，下限 3 例；<b>p</b> 為模型 9 個分位數內插的「7 日累計達閾值」機率，14 天內取最大。</li>
        <li><b>集成</b>（2026-10-14 起）：p 為 TimesFM 與「鄰近 KDE」的機率平均。KDE 以近 60 天每個本土病例的最小統計區中心點為點（缺座標者放在該鄉鎮歷史病例座標的加權平均點），以 2 km 高斯核估各區的鄰近強度，再與自身持續各半；相鄰區有病例時本區的 p 會先被拉高。回測（全台 274 鄉鎮 × 12 年）顯示集成在流行城市裡尚未升級的區明顯優於單用 TimesFM。表中「TimesFM / 鄰近 KDE」為兩個分量。</li>
        <li><b>標示</b>：p ≥ 警示門檻 → 警示（建議開查證單）；p ≥ 注意門檻 → 注意（focal point 預先關注）。門檻與工作量見<a href="report.html">驗證報告</a>「應用情境與工作量」的兩級門檻表（2026-12-01 以集成機率在全台 274 鄉鎮回測重算，建議注意 0.3 / 警示 0.4 不變）。</li>
        <li><b>平靜期</b>：沒有本土病例時各區機率接近 0，表格只列有標示或近 14 天有病例的區；完整鄉鎮清單在 <a href="latest.json">latest.json</a>。</li>
        <li>每次預測都存檔（<code>dengue_ewarn/outputs/forecast_log/</code>），日後與最終資料比對評估。</li></ul></div>
    </div>
  </section>
""", f"""  <section id="latest-alerts">
    <div class="section-head"><span class="section-num">01</span><h2>Probability that each township crosses the threshold in the next 14 days</h2><span class="en">Live early warning (daily)</span></div>
    <p class="note" id="la-loading">Loading the latest warning. If this message stays, today’s latest.json has not been produced yet.</p>
    <div class="kpi-strip" id="la-kpis"></div>
    <div style="display:grid;grid-template-columns:minmax(0,1fr);gap:18px">
      <div class="card"><h3>Flagged townships</h3><div class="sub" id="la-sub"></div><div class="tbl-wrap"><table class="tbl compact"><thead><tr><th>County / city</th><th>Township</th><th class="num">Known 7-day count</th><th class="num">Adjusted</th><th class="num">Threshold</th><th class="num" id="la-pend-h">Pending tests (14 days)</th><th class="num">p (day 7)</th><th class="num">p (within 14 days)</th><th class="num">TimesFM / neighbour KDE</th><th class="num">Median 7-day count in 14 days (q90)</th><th>Flag</th></tr></thead><tbody id="la-rows"></tbody></table></div>
        <p class="source" id="la-notes"></p></div>
      <div class="card"><h3>How to read this</h3><ul class="findings readme">
        <li><b>Data</b>: every day we download the Taiwan CDC open data file “<a href="https://data.cdc.gov.tw/dataset/dengue-daily-determined-cases-1998">Dengue daily confirmed cases since 1998</a>” (CC0; updated each morning with data through the previous day) and take local confirmed cases by township of residence and onset date as the snapshot available on the origin day. Counts are then divided by the reporting completeness computed from the same file (the asof_adj mode in the backtest). Coverage is every township in Taiwan with a local case since 2008. Before 2026-12-01 we queried the NIDSS website for 108 townships in Tainan, Kaohsiung and Pingtung; the two sources matched exactly on a same-day snapshot. The open data do not include cases pending test results.</li>
        <li><b>Threshold</b>: the EWARN rule, 2 × the weekly mean of the previous 3 weeks, with a floor of 3 cases. <b>p</b> is the probability that the 7-day count reaches the threshold, interpolated from the model’s 9 quantiles; the maximum over the 14 days is used.</li>
        <li><b>Ensemble</b> (since 2026-10-14): p is the mean of the TimesFM and neighbour KDE probabilities. The KDE places each local case from the past 60 days at the centre of its basic statistical area (cases without coordinates go to the weighted mean location of the township’s past cases), estimates the intensity around each township with a 2 km Gaussian kernel, and gives equal weight to the township’s own recent cases. When a neighbouring township has cases, p rises here first. In the backtest (274 townships × 12 years), the ensemble was clearly better than TimesFM alone for districts that had not yet escalated in a city with an epidemic. The “TimesFM / neighbour KDE” column shows the two components.</li>
        <li><b>Flags</b>: p ≥ the alert cut-off → Alert (a verification order is recommended); p ≥ the watch cut-off → Watch (early notice for the focal point). For the cut-offs and their workload, see the two-tier table under “Operational use and workload” in the <a href="report.html">validation report</a> (recomputed on 2026-12-01 from ensemble probabilities in the 274-township backtest; the recommendation of watch 0.3 / alert 0.4 did not change).</li>
        <li><b>Quiet periods</b>: without local cases every probability is close to 0, and the table lists only townships that are flagged or had cases in the past 14 days. The full list is in <a href="../../dengue/latest.json">latest.json</a> (place names in Chinese).</li>
        <li>Every forecast is archived (<code>dengue_ewarn/outputs/forecast_log/</code>) and will be evaluated against the final data.</li></ul></div>
    </div>
  </section>
""")
    village_sec = L("""  <section id="village-hotspots" hidden>
    <div class="section-head"><span class="section-num">02</span><h2>村里熱點：未來 14 天新增 ≥ 2 例的機率</h2><span class="en">Village hotspots (daily)</span></div>
    <div class="kpi-strip" id="vh-kpis"></div>
    <div style="display:grid;grid-template-columns:minmax(0,1fr);gap:18px">
      <div class="card"><h3>今日村里清單</h3><div class="sub" id="vh-sub"></div><div class="tbl-wrap"><table class="tbl compact"><thead><tr><th class="num">排名</th><th>縣市</th><th>鄉鎮</th><th>村里</th><th class="num">近 14 天確定</th><th>最近發病日</th><th class="num">P（14 天內新增 ≥ 2 例）</th><th class="num">所屬鄉鎮 p（突破閾值）</th></tr></thead><tbody id="vh-rows"></tbody></table></div>
        <p class="source" id="vh-notes"></p></div>
      <div class="card"><h3>怎麼讀</h3><ul class="findings readme">
        <li><b>事件</b>：起點後 14 天內（明天起算）該村里新增本土確定病例 ≥ 2 例；今天與之前的病例不計入。這是研究用的定義，疾管署沒有正式的村里層級規則。分母是國土測繪中心村里界的全部村里。</li>
        <li><b>和鄉鎮預警不同</b>：鄉鎮的 p 問的是「7 日累計會不會突破 EWARN 閾值」，村里的 P 問的是「會不會再出現 2 例」，門檻低很多，所以同一個地方常見村里 P 高、鄉鎮 p 低。村里清單用來決定孳清、噴藥與衛教先去哪幾個里，鄉鎮標示用來判斷是否進入流行。</li>
        <li><b>模型</b>：近 60 天每個本土病例放在最小統計區中心點，以 RVKDE 自適應帶寬（點密時帶寬小、點疏時大，0.2–5 km）估各村里中心的鄰近強度，乘上全台近期病例總量與趨勢，再與村里自身近 14 天的病例數各半，換算負二項下「≥ 2 例」的機率。村里目前沒有病例時，P 完全來自鄰近村里。</li>
        <li id="vh-bt"><b>回測</b>：</li>
        <li id="vh-cal"><b>機率怎麼解讀</b>：</li>
        <li><b>限制</b>：村里沒有人口分母，大村里與小村里同樣看待；病例依居住地，不是感染地；病例歸村里先比對個案檔的村里名，對不到時用座標找同鄉鎮最近的村里中心（即時版沒有村里界圖）。</li></ul></div>
    </div>
  </section>
""", """  <section id="village-hotspots" hidden>
    <div class="section-head"><span class="section-num">02</span><h2>Village hotspots: probability of ≥ 2 new cases in the next 14 days</h2><span class="en">Village hotspots (daily)</span></div>
    <div class="kpi-strip" id="vh-kpis"></div>
    <div style="display:grid;grid-template-columns:minmax(0,1fr);gap:18px">
      <div class="card"><h3>Today’s village list</h3><div class="sub" id="vh-sub"></div><div class="tbl-wrap"><table class="tbl compact"><thead><tr><th class="num">Rank</th><th>County / city</th><th>Township</th><th>Village</th><th class="num">Confirmed, past 14 days</th><th>Latest onset</th><th class="num">P (≥ 2 new cases within 14 days)</th><th class="num">Township p (crossing the threshold)</th></tr></thead><tbody id="vh-rows"></tbody></table></div>
        <p class="source" id="vh-notes"></p></div>
      <div class="card"><h3>How to read this</h3><ul class="findings readme">
        <li><b>Event</b>: ≥ 2 new local confirmed cases in the village within 14 days of the origin (starting tomorrow); cases from today and earlier are not counted. This is a research definition; Taiwan CDC has no official village-level rule. The denominator is every village in the National Land Surveying and Mapping Center boundary file.</li>
        <li><b>How it differs from the township warning</b>: the township p asks whether the 7-day count will cross the EWARN threshold; the village P asks whether 2 more cases will appear, a much lower bar. A high village P with a low township p in the same place is therefore common. Use the village list to decide where to send breeding-site removal, spraying and health education first, and the township flags to judge whether an epidemic is starting.</li>
        <li><b>Model</b>: each local case from the past 60 days is placed at the centre of its basic statistical area. RVKDE with an adaptive bandwidth (small where points are dense, large where they are sparse, 0.2–5 km) estimates the intensity around each village centre, which is multiplied by the recent national case volume and trend, averaged with the village’s own case count over the past 14 days, and converted to the probability of ≥ 2 cases under a negative binomial distribution. For a village with no current cases, P comes entirely from neighbouring villages.</li>
        <li id="vh-bt"><b>Backtest</b>:</li>
        <li id="vh-cal"><b>How to interpret the probability</b>:</li>
        <li><b>Limitations</b>: villages have no population denominator, so large and small villages are treated the same. Cases are placed by residence, not by place of infection. A case is assigned to a village by the village name in the case file first; if that fails, its coordinates are matched to the nearest village centre in the same township (the live version has no village boundary map).</li></ul></div>
    </div>
  </section>
""")
    method_secs = L(f"""  <section>
    <div class="section-head"><span class="section-num">01</span><h2>要回答的問題</h2><span class="en">From scenario to testable question</span></div>
    <div class="grid-2">
      <div class="card"><h3>情境一的要求</h3><ul class="findings readme">
        <li>收容所層級、每日、低計數且零膨脹的症候群序列，離線可用。</li>
        <li>不只判定「現在是否超標」，而是前瞻 N 天、帶不確定區間地預測「是否即將突破流行閾值」。</li>
        <li>比 WHO EWARN 的靜態規則（達前 3 週均值兩倍）更早，且假警報可控；校準衰退時要能降級。</li></ul></div>
      <div class="card"><h3>承平期的替代驗證</h3><ul class="findings readme">
        <li>以「鄉鎮 × 日」的登革熱本土確定病例模擬「收容所 × 日」，涵蓋 {len(D['epidemic_years'])} 個流行年（{'、'.join(map(str, D['epidemic_years']))}；該年本土病例 ≥ 1,000）與 {len(D['quiet_years'])} 個平靜年（{'、'.join(map(str, D['quiet_years']))}）。</li>
        <li>目標 = 7 日累計病例；閾值 = max(2 × 前 3 週週均值, 3 例)。事件 = 未來 14 天內 7 日累計 ≥ 以最終資料計算的起點閾值（{n_modes_cn}種 context 模式共用同一組事件）；警示機率則用各模式當日可得資料算出的閾值。</li>
        <li>誠實回測：用通報日重建每個起點「當日可得」的資料，並比較有無通報完整度校正。</li></ul></div>
    </div>
  </section>

  <section>
    <div class="section-head"><span class="section-num">02</span><h2>資料與方法</h2><span class="en">Data &amp; method</span></div>
    <div class="tbl-wrap"><table class="tbl compact"><tbody>
      <tr><td><b>資料</b></td><td>疾管署「登革熱 1998 年起每日確定病例統計」個案檔（發病日、通報日、居住鄉鎮、本土/境外）。公開平台已於 2026 年 3 月下架，使用 Internet Archive 保存的官方檔案（發病日至 2025-07-23）。</td></tr>
      <tr><td><b>面板</b></td><td>{D['scope_text']}（{D['panel_start'][:4]} 年起有本土病例者）× 日（{D['panel_start']} 至 {D['panel_end']}）；同時建立「發病日 × 通報延遲」直方圖，通報延遲中位數 {D['delay']['median']} 天、第 95 百分位 {D['delay']['p95']} 天，起點當日最近 7 天平均約 {100 * D['delay']['recent7_complete']:.0f}% 已通報。</td></tr>
      <tr><td><b>{n_modes_cn}種 context 模式</b></td><td>{modes_desc}</td></tr>
      <tr><td><b>模型</b></td><td>TimesFM 3.0 零樣本，單變量批次，context 2 年，horizon 1–14 天，輸出 9 個分位數；基準 last-value naive、季節性 naive（364 天）；偵測器 EWARN 靜態規則、EWMA、CUSUM。</td></tr>
      <tr><td><b>評估</b></td><td>分布：WIS（近似 CRPS）、80% 涵蓋率。警示：事件 vs 機率的 AUC；p* 掃描下的敏感度、每 100 鄉鎮週假警報、PPV（鄉鎮週層級）；前置時間 = 事件前 14 天內最早警示到突破日的天數；配對比較 = 在不高於偵測器假警報率的 p* 下比較。</td></tr>
    </tbody></table></div>
  </section>

  <section>
    <div class="section-head"><span class="section-num">03</span><h2>模型輸出是什麼、怎麼讀</h2><span class="en">How to read the output</span></div>
    <div class="card"><h3>一個起點的完整輸出：{il['series'].replace('|', ' ')}，{il['origin']}（實際突破日 {il['crossing']}）</h3>
      <div class="sub">綠實線是起點當天能拿到的資料（已通報並做完整度校正），灰虛線是事後才知道的最終值；扇形是模型對未來 14 天 7 日累計的分布，紅虛線是當天的 EWARN 閾值</div>
      <img class="fig" src="figures/{il['figure']}" alt="illustration">
      <div class="tbl-wrap" style="margin-top:12px"><table class="tbl compact"><thead><tr><th class="num">h（天）</th><th>目標日</th><th class="num">中位數</th><th class="num">80% 區間</th><th class="num">P(≥ 閾值 {il['threshold']:.0f})</th><th class="num">事後實際</th></tr></thead><tbody>{il_rows}</tbody></table></div></div>
    <div class="grid-2" style="margin-top:18px">
      <div class="card"><h3>讀圖四步</h3><ol class="steps">
        <li><b>先看區間，不看單點。</b>模型輸出的是分布：中位數是「一半機會比它高、一半比它低」，60%/80% 區間表示大部分可能的範圍。區間寬代表不確定，是資訊不是缺陷。</li>
        <li><b>機率 = 分布超過閾值的比例。</b>每個 horizon 的 P(≥ 閾值) 由分位數內插而得；頁面與儀表板用的是 14 天內的最大值，代表「這兩週內任一時點突破」的機率。</li>
        <li><b>p* 是行動門檻，不是模型參數。</b>機率 ≥ p* 才發警示；p* 越低越早、越敏感，但假警報越多。<a href="report.html">驗證報告</a>的「應用情境與工作量」把 p* 換成每週查證單數量，由防疫單位選。</li>
        <li><b>前置時間才是價值。</b>EWARN 規則在突破當天才知道；模型在事件前幾天就把機率拉高，這段時間就是病媒防治、隔離空間與 ORS 整備的時間。</li></ol></div>
      <div class="card"><h3>三種資料狀態的意義</h3><ul class="findings readme">
        <li><b>final</b> 是理論上限：假設所有病例當天就通報。實務上不存在。</li>
        <li><b>asof</b> 是災難現場真正看到的樣子：最近幾天永遠偏低。直接餵給模型，它會把「通報未齊」誤讀成「疫情下降」，前置時間幾乎歸零（見<a href="report.html">驗證報告</a>第 04 節）。</li>
        <li><b>{MM}</b>（{MM_SHORT}）把最近幾天的已通報數補回估計值，是一種 nowcast。這一步讓 AUC 從 {asof_auc_txt} 回到 {fmt(aa['tfm'])}、前置時間回到 {fmt(ls5.get('median'), 0)} 天，是部署時的必要元件；文件裡的「分布位移偵測 → 降級」也應以完整度異常為第一個觸發條件。</li>
        <li>閾值本身是反應式的：疫情爆發後閾值隨之升高、遠在病例之上，因此事件集中在流行「起始」與「加速」時刻，這正是 EWARN 想抓的時點。</li></ul></div>
    </div>
  </section>

""", f"""  <section>
    <div class="section-head"><span class="section-num">01</span><h2>The question</h2><span class="en">From scenario to testable question</span></div>
    <div class="grid-2">
      <div class="card"><h3>What Scenario 1 requires</h3><ul class="findings readme">
        <li>Shelter-level, daily, low-count, zero-inflated syndromic series, usable offline.</li>
        <li>Not only “is the count above the threshold now?” but a forecast N days ahead, with uncertainty intervals, of whether the epidemic threshold is about to be crossed.</li>
        <li>Earlier than the static WHO EWARN rule (twice the mean of the previous 3 weeks) with false alarms under control, and able to step down when calibration degrades.</li></ul></div>
      <div class="card"><h3>The peacetime stand-in</h3><ul class="findings readme">
        <li>Local confirmed dengue cases by township and day stand in for shelter and day, covering {len(D['epidemic_years'])} epidemic years ({', '.join(map(str, D['epidemic_years']))}; ≥ 1,000 local cases in the year) and {len(D['quiet_years'])} quiet years ({', '.join(map(str, D['quiet_years']))}).</li>
        <li>Target = 7-day case count; threshold = max(2 × weekly mean of the previous 3 weeks, 3 cases). Event = within the next 14 days the 7-day count reaches the origin-day threshold computed from final data (the {n_modes_cn} context modes share the same events); the warning probability uses the threshold computed from the data available on that day in each mode.</li>
        <li>Honest backtest: report dates are used to rebuild the data available at each origin, with and without the completeness adjustment.</li></ul></div>
    </div>
  </section>

  <section>
    <div class="section-head"><span class="section-num">02</span><h2>Data and methods</h2><span class="en">Data &amp; method</span></div>
    <div class="tbl-wrap"><table class="tbl compact"><tbody>
      <tr><td><b>Data</b></td><td>Taiwan CDC case file “Dengue daily confirmed cases since 1998” (onset date, report date, township of residence, local/imported). The file was removed from the public platform in March 2026, so the official copy preserved by the Internet Archive is used (onsets through 2025-07-23).</td></tr>
      <tr><td><b>Panel</b></td><td>{scope_en(D)} (with local cases since {D['panel_start'][:4]}) × days ({D['panel_start']} to {D['panel_end']}), plus an onset date × reporting delay histogram. Median reporting delay {D['delay']['median']} days, 95th percentile {D['delay']['p95']} days; on an origin day, about {100 * D['delay']['recent7_complete']:.0f}% of cases from the past 7 days have been reported on average.</td></tr>
      <tr><td><b>{n_modes_cn.capitalize()} context modes</b></td><td>{modes_desc}</td></tr>
      <tr><td><b>Models</b></td><td>TimesFM 3.0 zero-shot, univariate batches, 2-year context, horizon 1–14 days, 9 quantiles. Baselines: last-value naive and seasonal naive (364 days). Detectors: static EWARN rule, EWMA, CUSUM.</td></tr>
      <tr><td><b>Evaluation</b></td><td>Distribution: WIS (approximates CRPS) and 80% coverage. Warnings: AUC of probability against events; sensitivity, false alarms per 100 township-weeks and PPV across p* (township-week level). Lead time = days from the earliest alert in the 14 days before an event to the crossing day. Matched comparison = compare at the p* whose false alarm rate does not exceed the detector’s.</td></tr>
    </tbody></table></div>
  </section>

  <section>
    <div class="section-head"><span class="section-num">03</span><h2>What the model outputs and how to read it</h2><span class="en">How to read the output</span></div>
    <div class="card"><h3>Full output for one origin: {nm(il['series'])}, {il['origin']} (actual crossing {il['crossing']})</h3>
      <div class="sub">Solid green line: data available on the origin day (reported cases with completeness adjustment). Grey dashed line: final values, known only later. Fan: the model’s distribution of the 7-day count over the next 14 days. Red dashed line: that day’s EWARN threshold</div>
      <img class="fig" src="figures/{il['figure']}" alt="{nm(il['series'])}: 14-day forecast fan from {il['origin']} with the EWARN threshold">
      <div class="tbl-wrap" style="margin-top:12px"><table class="tbl compact"><thead><tr><th class="num">h (days)</th><th>Target date</th><th class="num">Median</th><th class="num">80% interval</th><th class="num">P(≥ threshold {il['threshold']:.0f})</th><th class="num">Actual</th></tr></thead><tbody>{il_rows}</tbody></table></div></div>
    <div class="grid-2" style="margin-top:18px">
      <div class="card"><h3>Reading the chart in four steps</h3><ol class="steps">
        <li><b>Look at the interval before the point.</b> The model outputs a distribution. The median has a half chance of being too low and a half chance of being too high; the 60% and 80% intervals show the likely range. A wide interval means uncertainty, which is information, not a defect.</li>
        <li><b>Probability = the share of the distribution above the threshold.</b> P(≥ threshold) at each horizon is interpolated from the quantiles. The pages and the dashboard use the maximum over 14 days, the probability of crossing at some point in the next two weeks.</li>
        <li><b>p* is a cut-off for action, not a model parameter.</b> An alert is issued only when the probability is ≥ p*. A lower p* is earlier and more sensitive but gives more false alarms. “Operational use and workload” in the <a href="report.html">validation report</a> converts p* into verification orders per week, so the control team can choose.</li>
        <li><b>Lead time is where the value is.</b> The EWARN rule knows only on the day of the crossing. The model raises the probability several days earlier, which is time to prepare vector control, isolation space and oral rehydration salts (ORS).</li></ol></div>
      <div class="card"><h3>What the three data states mean</h3><ul class="findings readme">
        <li><b>final</b> is a theoretical upper bound: it assumes every case is reported the same day. It does not exist in practice.</li>
        <li><b>asof</b> is what would really be seen in a disaster: the last few days are always too low. Fed directly to the model, incomplete reporting is misread as a declining epidemic and the lead time drops to almost zero (see section 04 of the <a href="report.html">validation report</a>).</li>
        <li><b>{MM}</b> ({MM_SHORT}) scales the reported counts for recent days up to an estimate, a form of nowcasting. This step brings the AUC from {asof_auc_txt} back to {fmt(aa['tfm'])} and the lead time back to {fmt(ls5.get('median'), 0)} days, so it is required in deployment. The “distribution shift → step down” safeguard in the proposal should also use abnormal completeness as its first trigger.</li>
        <li>The threshold itself is reactive: once an outbreak starts it rises far above the case count, so events concentrate at the onset and acceleration of an epidemic, which are the moments EWARN is meant to catch.</li></ul></div>
    </div>
  </section>

""")
    report_secs = L(f"""  <section>
    <div class="section-head"><span class="section-num">04</span><h2>驗證結果</h2><span class="en">Results</span></div>
    <div class="grid-2">
      <div class="card"><h3>7 日累計的 WIS 依 horizon</h3><div class="sub">越低越好；{MM} 為實務可得資料，final 為無延遲上限</div><div class="chart-box"><canvas id="c-wis"></canvas></div></div>
      <div class="card"><h3>校準：預測機率 vs 實際發生比例（{MM}，逐起點）</h3><div class="sub">原始機率已接近對角線；留一年交叉驗證的等張回歸重校準（灰）沒有改善，反而降低跨年的鑑別力（見下表）</div><div class="chart-box"><canvas id="c-cal"></canvas></div>
        <div class="tbl-wrap" style="margin-top:8px"><table class="tbl compact"><thead><tr><th>版本</th><th class="num">Brier</th><th class="num">Log loss</th><th class="num">ECE</th><th class="num">AUC</th></tr></thead><tbody>{cal_rows}</tbody></table></div>
        <p class="source">結論：原始機率直接可用（ECE {fmt(ece_raw, 3)}）；重校準的地圖無法跨流行季轉移（各年事件率 0%–19%），部署時改為監測校準是否衰退，而非重新映射。</p></div>
      <div class="card"><h3>p* 取捨：敏感度</h3><div class="sub">事件週中被警示的比例</div><div class="chart-box short"><canvas id="c-sens"></canvas></div></div>
      <div class="card"><h3>p* 取捨：每 100 鄉鎮週假警報</h3><div class="sub">灰線為 EWMA、CUSUM 在非事件期的假警報率</div><div class="chart-box short"><canvas id="c-far"></canvas></div></div>
    </div>
    <div class="tbl-wrap" style="margin-top:18px"><table class="tbl compact"><thead><tr><th>context 模式</th><th class="num">WIS h=7 TimesFM</th><th class="num">naive</th><th class="num">季節性 naive</th><th class="num">流行年 TimesFM / naive</th><th class="num">80% 涵蓋（h=7）</th><th class="num">AUC TimesFM / naive</th></tr></thead><tbody>{wis_rows}</tbody></table></div>
    <div class="grid-2" style="margin-top:18px">
      <div class="card"><h3>前置時間：偵測到的事件比例</h3><div class="sub">{D['n_events']} 個突破事件；14 天窗內有無警示</div><div class="chart-box"><canvas id="c-lead-det"></canvas></div></div>
      <div class="card"><h3>前置時間中位數（天）</h3><div class="sub">EWARN 靜態規則定義上為 0</div><div class="chart-box"><canvas id="c-lead-med"></canvas></div></div>
    </div>
    <div class="tbl-wrap" style="margin-top:18px"><table class="tbl compact"><thead><tr><th>方法</th><th class="num">偵測到的事件比例</th><th class="num">前置中位數（天）</th><th class="num">前置 ≥ 3 天</th></tr></thead><tbody>{lead_rows}</tbody></table></div>
    <p class="note"><b>配對比較。</b>在不高於 CUSUM 假警報率（{fmt(cus['每 100 鄉鎮週假警報'])}/100 鄉鎮週）的 p* 下，TimesFM（{MM}，p* = {m_cus['模型 p*'] if m_cus else '—'}）偵測 {fmt(m_cus['模型偵測事件比例']) if m_cus else '—'} 的事件、前置中位數 {fmt(m_cus['模型前置中位數（天）'], 0) if m_cus else '—'} 天；CUSUM 偵測 {fmt(next(x for x in D['lead_table'] if x['方法']=='CUSUM')['偵測到的事件比例'])}、前置 {fmt(next(x for x in D['lead_table'] if x['方法']=='CUSUM')['前置時間中位數（天）'], 0)} 天。在不高於 EWMA 假警報率（{fmt(ewm['每 100 鄉鎮週假警報'])}）下，模型 p* = {m_ewm['模型 p*'] if m_ewm else '—'}：偵測 {fmt(m_ewm['模型偵測事件比例']) if m_ewm else '—'}、前置 {fmt(m_ewm['模型前置中位數（天）'], 0) if m_ewm else '—'} 天；EWMA 偵測 {fmt(ewm and next(x for x in D['lead_table'] if x['方法']=='EWMA')['偵測到的事件比例'])}、前置 {fmt(next(x for x in D['lead_table'] if x['方法']=='EWMA')['前置時間中位數（天）'], 0)} 天。模型的價值主要在「提前幾天」，偵測比例與 CUSUM 相近。</p>{strata_html}
  </section>

{plain_html}
  <section>
    <div class="section-head"><span class="section-num">{'06' if plain_html else '05'}</span><h2>案例：流行年 7 日累計最高的鄉鎮</h2><span class="en">Case studies</span></div>
    <div class="grid-2">{cases_html}</div>
    <p class="source">兩個案例都顯示：流行起始前的兩次突破，模型機率在突破前數天已拉高；疫情高峰後閾值遠高於病例數（反應式規則的特性），不再有事件，模型機率也回落。</p>
  </section>

  <section>
    <div class="section-head"><span class="section-num">{'07' if plain_html else '06'}</span><h2>應用情境與工作量</h2><span class="en">Operational use</span></div>
    <div class="grid-2">
      <div class="card"><h3>從機率到行動</h3><ol class="steps">
        <li>邊緘節點每日更新各收容所（此處為鄉鎮）的 7 日累計序列，先做通報完整度校正，再由模型輸出 14 天的分位數。</li>
        <li>換算「14 天內突破閾值的機率」；兩級門檻：<b>注意</b>（p* 低，只在儀表板標示）與<b>警示</b>（p* 高，產生查證工作單）。</li>
        <li>警示不自動觸發行動：工作單預填原始通報資料，推送給區級 focal point，依 EWARN 在 24 小時內查證。</li>
        <li>失效防護：若通報完整度異常（例如災後通報中斷）、機率校準偏離（第 4 節校準圖）或 context 分布位移，系統降級為 EWARN/EWMA 規則並強制人工覆核。</li></ol></div>
      <div class="card"><h3>兩級門檻的工作量表（{'每日預警用的集成機率：TimesFM + 鄰近 KDE，' if ens else ''}{MM} 原始機率；示例：一個轄區 {D['n_sites_example']} 個站點）</h3>
        <div class="sub">注意 = 機率 ≥ 注意門檻，只在儀表板標示；警示 = 機率 ≥ 警示門檻，產生查證工作單。每週數字 = 每站每週比例 × {D['n_sites_example']} 站；「先有注意」= 有警示的事件中，注意標示比警示更早出現的比例，其後為這些事件從注意到警示的天數中位數。</div>
        <div class="tbl-wrap"><table class="tbl compact"><thead><tr><th class="num">注意 p</th><th class="num">警示 p</th><th class="num">注意/週</th><th class="num">警示單/週</th><th class="num">其中假</th><th class="num">注意敏感度</th><th class="num">警示敏感度</th><th class="num">警示 PPV</th><th class="num">警示偵測事件</th><th class="num">警示前置</th><th class="num">先有注意</th><th class="num">注意→警示天</th></tr></thead><tbody>{tier_rows}</tbody></table></div>
        <p class="source">{rec_text}</p>
        {tier_strata_html}
        <div class="tbl-wrap" style="margin-top:10px"><table class="tbl compact"><thead><tr><th class="num">C / L</th><th class="num">預設 p*</th><th class="num">敏感度</th><th class="num">假警報/100 週</th><th class="num">PPV</th><th class="num">偵測事件</th><th class="num">前置中位數</th></tr></thead><tbody>{cl_rows}</tbody></table></div>
        <p class="source">成本損失法：p* = 一次查證成本 C ÷ 漏報損失 L。C/L = 0.1 代表「查證 10 次的成本才等於漏掉一次群聚」，門檻低、寧可多查；C/L = 0.5 則只在機率過半時才查。</p></div>
    </div>
  </section>

  <section>
    <div class="section-head"><span class="section-num">{'08' if plain_html else '07'}</span><h2>限制與下一步</h2><span class="en">Limits &amp; next</span></div>
    <div class="grid-2">
      <div class="card"><h3>限制</h3><ul class="findings readme">
        <li>用的是確定病例，不是情境一的自報症候群；病例數量級與雜訊都不同。</li>
        <li>閾值以起點時的 EWARN 規則定義，事件集中在流行年（{D['n_events']} 個事件中 {D['n_events_epidemic']} 個在 {'、'.join(map(str, D['epidemic_years']))}），平靜年幾乎沒有事件可評估敏感度。</li>
        <li>機率略保守、區間略寬（{MM} 的 80% 涵蓋率 {fmt(cov80_adj)}，h = 7）；可做機率校準再用。</li>
        <li>TimesFM 3.0 為非商業授權且 330M 參數，邊緣端需蒸餾或改用 2.5；本頁只驗證「基礎模型層」的價值。</li></ul></div>
      <div class="card"><h3>下一步</h3><ul class="findings readme">
        <li>機率校準與兩級門檻工作量表已完成（04、06 節）：原始機率直接使用{f"、建議注意 {rec['watch_p']} / 警示 {rec['alert_p']}" if rec else ""}{"（以每日預警用的集成機率重算，並依地區與流行年分層）" if ens else ""}。</li>
        <li>同城市鄉鎮的多變量聯合預測、鄰區病例與雨量作為共變數。</li>
        <li>Farrington flexible 基準；每日起點；另一種「群聚起始」事件定義（7 日累計 ≥ 3 且前 14 天為 0）。</li>
        <li>把同一流程套到週層級的急性腹瀉、腸病毒、類流感（RODS），完成情境一四類症候群。</li></ul></div>
    </div>
  </section>
""", f"""  <section>
    <div class="section-head"><span class="section-num">04</span><h2>Validation results</h2><span class="en">Results</span></div>
    <div class="grid-2">
      <div class="card"><h3>WIS of the 7-day count by horizon</h3><div class="sub">Lower is better; {MM} uses data available in practice, final is the no-delay upper bound</div><div class="chart-box"><canvas id="c-wis"></canvas></div></div>
      <div class="card"><h3>Calibration: predicted probability vs observed frequency ({MM}, by origin)</h3><div class="sub">Raw probabilities are already close to the diagonal. Isotonic recalibration with leave-one-year-out cross-validation (grey) does not improve them and lowers discrimination across years (table below)</div><div class="chart-box"><canvas id="c-cal"></canvas></div>
        <div class="tbl-wrap" style="margin-top:8px"><table class="tbl compact"><thead><tr><th>Version</th><th class="num">Brier</th><th class="num">Log loss</th><th class="num">ECE</th><th class="num">AUC</th></tr></thead><tbody>{cal_rows}</tbody></table></div>
        <p class="source">Conclusion: raw probabilities can be used directly (ECE {fmt(ece_raw, 3)}). A recalibration map does not transfer between seasons (the event rate ranges from 0% to 19% by year), so in deployment we monitor calibration for degradation instead of remapping.</p></div>
      <div class="card"><h3>p* trade-off: sensitivity</h3><div class="sub">Share of event weeks with an alert</div><div class="chart-box short"><canvas id="c-sens"></canvas></div></div>
      <div class="card"><h3>p* trade-off: false alarms per 100 township-weeks</h3><div class="sub">Grey lines: false alarm rates of EWMA and CUSUM outside events</div><div class="chart-box short"><canvas id="c-far"></canvas></div></div>
    </div>
    <div class="tbl-wrap" style="margin-top:18px"><table class="tbl compact"><thead><tr><th>Context mode</th><th class="num">WIS h=7 TimesFM</th><th class="num">naive</th><th class="num">Seasonal naive</th><th class="num">Epidemic years TimesFM / naive</th><th class="num">80% coverage (h=7)</th><th class="num">AUC TimesFM / naive</th></tr></thead><tbody>{wis_rows}</tbody></table></div>
    <div class="grid-2" style="margin-top:18px">
      <div class="card"><h3>Lead time: share of events detected</h3><div class="sub">{D['n_events']} crossing events; whether there was an alert within the 14-day window</div><div class="chart-box"><canvas id="c-lead-det"></canvas></div></div>
      <div class="card"><h3>Median lead time (days)</h3><div class="sub">0 by definition for the static EWARN rule</div><div class="chart-box"><canvas id="c-lead-med"></canvas></div></div>
    </div>
    <div class="tbl-wrap" style="margin-top:18px"><table class="tbl compact"><thead><tr><th>Method</th><th class="num">Share of events detected</th><th class="num">Median lead (days)</th><th class="num">Lead ≥ 3 days</th></tr></thead><tbody>{lead_rows}</tbody></table></div>
    <p class="note"><b>Matched comparison.</b> At the p* whose false alarm rate does not exceed CUSUM’s ({fmt(cus['每 100 鄉鎮週假警報'])}/100 township-weeks), TimesFM ({MM}, p* = {m_cus['模型 p*'] if m_cus else '—'}) detects {fmt(m_cus['模型偵測事件比例']) if m_cus else '—'} of events with a median lead of {fmt(m_cus['模型前置中位數（天）'], 0) if m_cus else '—'} days; CUSUM detects {fmt(next(x for x in D['lead_table'] if x['方法']=='CUSUM')['偵測到的事件比例'])} with a lead of {fmt(next(x for x in D['lead_table'] if x['方法']=='CUSUM')['前置時間中位數（天）'], 0)} days. At a false alarm rate no higher than EWMA’s ({fmt(ewm['每 100 鄉鎮週假警報'])}), the model at p* = {m_ewm['模型 p*'] if m_ewm else '—'} detects {fmt(m_ewm['模型偵測事件比例']) if m_ewm else '—'} with a lead of {fmt(m_ewm['模型前置中位數（天）'], 0) if m_ewm else '—'} days; EWMA detects {fmt(ewm and next(x for x in D['lead_table'] if x['方法']=='EWMA')['偵測到的事件比例'])} with a lead of {fmt(next(x for x in D['lead_table'] if x['方法']=='EWMA')['前置時間中位數（天）'], 0)} days. The model’s value is mainly in the days of lead time; its share of events detected is similar to CUSUM’s.</p>{strata_html}
  </section>

{plain_html}
  <section>
    <div class="section-head"><span class="section-num">{'06' if plain_html else '05'}</span><h2>Cases: the township with the highest 7-day count in an epidemic year</h2><span class="en">Case studies</span></div>
    <div class="grid-2">{cases_html}</div>
    <p class="source">Both cases show the same pattern: for the two crossings before the epidemic took off, the model probability rose several days in advance. After the peak the threshold is far above the case count (a property of a reactive rule), there are no more events, and the model probability falls back.</p>
  </section>

  <section>
    <div class="section-head"><span class="section-num">{'07' if plain_html else '06'}</span><h2>Operational use and workload</h2><span class="en">Operational use</span></div>
    <div class="grid-2">
      <div class="card"><h3>From probability to action</h3><ol class="steps">
        <li>Each day an edge node updates the 7-day count series for each shelter (here, each township), applies the completeness adjustment, and the model outputs quantiles for 14 days.</li>
        <li>These become the probability of crossing the threshold within 14 days, with two cut-offs: <b>watch</b> (low p*, shown on the dashboard only) and <b>alert</b> (high p*, which creates a verification order).</li>
        <li>An alert does not trigger action automatically. The order is pre-filled with the raw report data and sent to the district focal point, who verifies it within 24 hours as EWARN requires.</li>
        <li>Fail-safe: if reporting completeness is abnormal (for example, reporting stops after a disaster), calibration drifts (see the calibration chart in section 4) or the context distribution shifts, the system steps down to the EWARN/EWMA rules and requires human review.</li></ol></div>
      <div class="card"><h3>Workload of the two-tier cut-offs ({'ensemble probability used in the daily warning: TimesFM + neighbour KDE, ' if ens else ''}{MM} raw probability; example: a jurisdiction with {D['n_sites_example']} sites)</h3>
        <div class="sub">Watch = probability ≥ the watch cut-off, shown on the dashboard only; alert = probability ≥ the alert cut-off, which creates a verification order. Weekly figures = rate per site per week × {D['n_sites_example']} sites. “Watch first” = among events with an alert, the share where the watch flag came earlier; the next column is the median number of days from watch to alert for those events.</div>
        <div class="tbl-wrap"><table class="tbl compact"><thead><tr><th class="num">Watch p</th><th class="num">Alert p</th><th class="num">Watch/week</th><th class="num">Alert orders/week</th><th class="num">Of which false</th><th class="num">Watch sensitivity</th><th class="num">Alert sensitivity</th><th class="num">Alert PPV</th><th class="num">Events detected by alert</th><th class="num">Alert lead (days)</th><th class="num">Watch first</th><th class="num">Days, watch → alert</th></tr></thead><tbody>{tier_rows}</tbody></table></div>
        <p class="source">{rec_text}</p>
        {tier_strata_html}
        <div class="tbl-wrap" style="margin-top:10px"><table class="tbl compact"><thead><tr><th class="num">C / L</th><th class="num">Default p*</th><th class="num">Sensitivity</th><th class="num">False alarms/100 weeks</th><th class="num">PPV</th><th class="num">Events detected</th><th class="num">Median lead</th></tr></thead><tbody>{cl_rows}</tbody></table></div>
        <p class="source">Cost–loss method: p* = cost of one verification C ÷ loss from a missed event L. C/L = 0.1 means that 10 verifications cost as much as missing one cluster, so the cut-off is low and over-checking is preferred; with C/L = 0.5, a check is made only when the probability is above one half.</p></div>
    </div>
  </section>

  <section>
    <div class="section-head"><span class="section-num">{'08' if plain_html else '07'}</span><h2>Limitations and next steps</h2><span class="en">Limits &amp; next</span></div>
    <div class="grid-2">
      <div class="card"><h3>Limitations</h3><ul class="findings readme">
        <li>The data are confirmed cases, not the self-reported syndromes of Scenario 1; both case volume and noise differ.</li>
        <li>The threshold is defined by the EWARN rule at the origin, and events concentrate in epidemic years ({D['n_events_epidemic']} of the {D['n_events']} events are in {', '.join(map(str, D['epidemic_years']))}); quiet years have almost no events from which to estimate sensitivity.</li>
        <li>Probabilities are slightly conservative and intervals slightly wide (80% coverage of {fmt(cov80_adj)} for {MM}, h = 7); they could be calibrated before use.</li>
        <li>TimesFM 3.0 has a non-commercial license and 330M parameters, so edge deployment needs distillation or a move to version 2.5. This page validates only the foundation-model layer.</li></ul></div>
      <div class="card"><h3>Next steps</h3><ul class="findings readme">
        <li>Probability calibration and the two-tier workload table are done (sections 04 and 06): raw probabilities are used directly{f", with watch {rec['watch_p']} / alert {rec['alert_p']} recommended" if rec else ""}{" (recomputed with the ensemble probability used in the daily warning, and stratified by region and epidemic year)" if ens else ""}.</li>
        <li>Multivariate joint forecasts for townships in the same city, with cases in neighbouring townships and rainfall as covariates.</li>
        <li>A Farrington flexible baseline; daily origins; another event definition for “cluster onset” (7-day count ≥ 3 after 14 days of 0).</li>
        <li>Apply the same pipeline to weekly acute diarrhoea, enterovirus and influenza-like illness (RODS), completing the four syndromes of Scenario 1.</li></ul></div>
    </div>
  </section>
""")
    footer = L(f"""<footer class="site-footer">資料：回測用疾病管制署登革熱每日確定病例（Internet Archive 2025-07-29 保存之官方檔案）；每日預警用疾管署開放資料「登革熱1998年起每日確定病例統計」（<a href="https://data.cdc.gov.tw/dataset/dengue-daily-determined-cases-1998">dengue-daily-determined-cases-1998</a>，CC0）。模型：google/timesfm-3.0-pytorch（非商業授權）。子專案 dengue_ewarn；圖表依《疫情資料視覺化指引》v1.1。產生時間 {D['generated_at']}。</footer>
""", f"""<footer class="site-footer">Data: the backtest uses Taiwan CDC daily confirmed dengue cases (official file archived by the Internet Archive on 2025-07-29); the daily warning uses the Taiwan CDC open data file “Dengue daily confirmed cases since 1998” (<a href="https://data.cdc.gov.tw/dataset/dengue-daily-determined-cases-1998">dengue-daily-determined-cases-1998</a>, CC0). Model: google/timesfm-3.0-pytorch (non-commercial license). Subproject dengue_ewarn; charts follow the Epidemic Data Visualization Guide v1.1. Generated {D['generated_at']}.</footer>
""")
    charts_js = L(f"""<script>
document.addEventListener('DOMContentLoaded', async () => {{
  const D = await (await fetch('data.json?v={D['generated_at'][:16].replace(':', '')}')).json();   // cache-buster: regenerated with every build
  const H = D.hs.map(String);
  EPI.linesChart(document.getElementById('c-wis'), [
    {{label: 'TimesFM（' + D.main_mode + '）', data: D.wis_by_h[D.main_mode].tfm, kind: 'model'}},
    {{label: 'TimesFM（final）', data: D.wis_by_h.final.tfm, kind: 'model'}},
    {{label: 'naive（' + D.main_mode + '）', data: D.wis_by_h[D.main_mode].naive, kind: 'baseline'}},
    {{label: 'naive（final）', data: D.wis_by_h.final.naive, kind: 'baseline'}}], {{labels: H, xLabel: '預測天數 h', yLabel: 'WIS（越低越好）', fmt: v => Number(v).toFixed(1)}});
  const cb = D.calibration.bins;
  EPI.linesChart(document.getElementById('c-cal'), [
    {{label: '原始機率：實際發生比例', data: cb.map(c => c.obs_raw), kind: 'model'}},
    {{label: '等張回歸重校準：實際發生比例', data: cb.map(c => c.obs_cal), kind: 'baseline'}},
    {{label: '完美校準（區間平均預測值）', data: cb.map(c => c.pred_raw), kind: 'baseline'}}], {{labels: cb.map(c => c.bin), xLabel: '預測機率區間', yLabel: '區間內實際突破比例', yMin: 0, yMax: 1, fmt: v => Number(v).toFixed(2)}});
  const sw = D.sweep; const P = sw[D.main_mode].p.map(String);
  EPI.linesChart(document.getElementById('c-sens'), D.modes.map(m => ({{label: D.mode_label[m].split('（')[0], data: sw[m].sens, kind: m === 'asof' ? 'baseline' : 'model'}})), {{labels: P, xLabel: 'p*', yLabel: '敏感度', yMin: 0, yMax: 1, fmt: v => Number(v).toFixed(2)}});
  const det = Object.fromEntries(D.detectors.map(d => [d['方法'], d['每 100 鄉鎮週假警報']]));
  EPI.linesChart(document.getElementById('c-far'), D.modes.map(m => ({{label: D.mode_label[m].split('（')[0], data: sw[m].far, kind: m === 'asof' ? 'baseline' : 'model'}})), {{labels: P, xLabel: 'p*', yLabel: '假警報 / 100 鄉鎮週', fmt: v => Number(v).toFixed(1), refLines: {{horizontal: [{{at: det.CUSUM, label: 'CUSUM ' + det.CUSUM}}, {{at: det.EWMA, label: 'EWMA ' + det.EWMA}}]}}}});
  const order = ['EWARN 靜態規則', 'EWMA', 'CUSUM', 'TimesFM ' + D.main_mode + ' p*=0.3', 'TimesFM ' + D.main_mode + ' p*=0.5', 'TimesFM ' + D.main_mode + ' p*=0.7', 'TimesFM final p*=0.5'];
  const lt = Object.fromEntries(D.lead_table.map(x => [x['方法'], x]));
  const rows = order.filter(k => lt[k]);
  EPI.hbarChart(document.getElementById('c-lead-det'), rows, rows.map(k => lt[k]['偵測到的事件比例']), {{label: '偵測比例', fmt: v => Number(v).toFixed(2), xMax: 1.15}});
  EPI.hbarChart(document.getElementById('c-lead-med'), rows, rows.map(k => lt[k]['前置時間中位數（天）'] ?? 0), {{label: '前置中位數（天）', fmt: v => Number(v).toFixed(1), xMax: 8}});
}});
</script>
""", f"""<script>
document.addEventListener('DOMContentLoaded', async () => {{
  const D = await (await fetch('../../dengue/data.json?v={D['generated_at'][:16].replace(':', '')}')).json();   // cache-buster: regenerated with every build
  const H = D.hs.map(String);
  EPI.linesChart(document.getElementById('c-wis'), [
    {{label: 'TimesFM (' + D.main_mode + ')', data: D.wis_by_h[D.main_mode].tfm, kind: 'model'}},
    {{label: 'TimesFM (final)', data: D.wis_by_h.final.tfm, kind: 'model'}},
    {{label: 'naive (' + D.main_mode + ')', data: D.wis_by_h[D.main_mode].naive, kind: 'baseline'}},
    {{label: 'naive (final)', data: D.wis_by_h.final.naive, kind: 'baseline'}}], {{labels: H, xLabel: 'Horizon h (days)', yLabel: 'WIS (lower is better)', fmt: v => Number(v).toFixed(1)}});
  const cb = D.calibration.bins;
  EPI.linesChart(document.getElementById('c-cal'), [
    {{label: 'Raw probability: observed frequency', data: cb.map(c => c.obs_raw), kind: 'model'}},
    {{label: 'Isotonic recalibration: observed frequency', data: cb.map(c => c.obs_cal), kind: 'baseline'}},
    {{label: 'Perfect calibration (mean prediction in bin)', data: cb.map(c => c.pred_raw), kind: 'baseline'}}], {{labels: cb.map(c => c.bin), xLabel: 'Predicted probability bin', yLabel: 'Observed share crossing', yMin: 0, yMax: 1, fmt: v => Number(v).toFixed(2)}});
  const sw = D.sweep; const P = sw[D.main_mode].p.map(String);
  EPI.linesChart(document.getElementById('c-sens'), D.modes.map(m => ({{label: D.mode_label[m].split('（')[0], data: sw[m].sens, kind: m === 'asof' ? 'baseline' : 'model'}})), {{labels: P, xLabel: 'p*', yLabel: 'Sensitivity', yMin: 0, yMax: 1, fmt: v => Number(v).toFixed(2)}});
  const det = Object.fromEntries(D.detectors.map(d => [d['方法'], d['每 100 鄉鎮週假警報']]));
  EPI.linesChart(document.getElementById('c-far'), D.modes.map(m => ({{label: D.mode_label[m].split('（')[0], data: sw[m].far, kind: m === 'asof' ? 'baseline' : 'model'}})), {{labels: P, xLabel: 'p*', yLabel: 'False alarms / 100 township-weeks', fmt: v => Number(v).toFixed(1), refLines: {{horizontal: [{{at: det.CUSUM, label: 'CUSUM ' + det.CUSUM}}, {{at: det.EWMA, label: 'EWMA ' + det.EWMA}}]}}}});
  const order = ['EWARN 靜態規則', 'EWMA', 'CUSUM', 'TimesFM ' + D.main_mode + ' p*=0.3', 'TimesFM ' + D.main_mode + ' p*=0.5', 'TimesFM ' + D.main_mode + ' p*=0.7', 'TimesFM final p*=0.5'];
  const lt = Object.fromEntries(D.lead_table.map(x => [x['方法'], x]));
  const rows = order.filter(k => lt[k]); const nm = k => k.replace('EWARN 靜態規則', 'Static EWARN rule');
  EPI.hbarChart(document.getElementById('c-lead-det'), rows.map(nm), rows.map(k => lt[k]['偵測到的事件比例']), {{label: 'Share detected', fmt: v => Number(v).toFixed(2), xMax: 1.15}});
  EPI.hbarChart(document.getElementById('c-lead-med'), rows.map(nm), rows.map(k => lt[k]['前置時間中位數（天）'] ?? 0), {{label: 'Median lead (days)', fmt: v => Number(v).toFixed(1), xMax: 8}});
}});
</script>
""")
    latest_js = L(f"""<script>
(async function(){{
  try{{
    const r = await fetch('latest.json?v=' + Date.now()); if(!r.ok) return;
    const L = await r.json(); document.getElementById('la-loading').hidden = true;
    const f = (v, nd=2) => (v==null||Number.isNaN(v)) ? '—' : Number(v).toLocaleString('zh-Hant-TW', {{minimumFractionDigits: nd, maximumFractionDigits: nd}});
    const T = L.totals, P = L.params;
    document.getElementById('la-kpis').innerHTML = [
      ['起點（資料日）', L.origin, '抓取 ' + (L.fetched_at||'').slice(0,16).replace('T',' ')],
      (T.pending14 == null ? ['近 14 天本土確定', String(T.confirmed14), (L.scope_text || (L.n_series + ' 鄉鎮')) + '，依發病日'] : ['近 14 天本土確定 / 檢驗中', T.confirmed14 + ' / ' + T.pending14, (L.scope_text || ('台南 + 高雄 + 屏東 ' + L.n_series + ' 鄉鎮')) + '，依發病日']),
      ['注意 / 警示', T.n_watch + ' / ' + T.n_alert, '門檻 p ≥ ' + P.watch_p + ' / ' + P.alert_p + '；已達閾值 ' + T.n_rule_now + ' 區'],
      ['最高突破機率（14 天內）', f(T.max_p_any14), (P.method && P.method !== 'tfm' ? 'TimesFM + 鄰近 KDE 機率平均；' : '') + '閾值 ' + P.threshold]
    ].map(([a,b,c]) => `<div class="kpi"><div class="label">${{a}}</div><div class="value">${{b}}</div><div class="sub">${{c}}</div></div>`).join('');
    const rows = L.table.filter(x => x.tier || x.confirmed14 > 0 || x.pending14 > 0 || x.rule_now);
    if (T.pending14 == null) {{ const h = document.getElementById('la-pend-h'); if (h) h.textContent = '檢驗中（開放資料無）'; }}
    document.getElementById('la-sub').textContent = rows.length ? `列出有標示、已達閾值或近 14 天有病例${{T.pending14 == null ? '' : ' / 檢驗中'}}的區（${{rows.length}} 區），依 14 天內突破機率排序` : '目前沒有任何區有標示或近 14 天有本土病例。';
    document.getElementById('la-rows').innerHTML = rows.map(x => `<tr class="${{x.tier==='警示'?'best':''}}"><td>${{x.county}}</td><td>${{x.town}}</td><td class="num">${{x.known7}}</td><td class="num">${{f(x.adj7,1)}}</td><td class="num">${{f(x.thr,1)}}</td><td class="num">${{x.pending14 == null ? "—" : x.pending14}}</td><td class="num">${{f(x.p_h7)}}</td><td class="num"><b>${{f(x.p_any14)}}</b></td><td class="num">${{x.p_any14_kde==null ? "—" : f(x.p_any14_tfm) + " / " + f(x.p_any14_kde)}}</td><td class="num">${{f(x.median_h14,1)}}（${{f(x.q90_h14,1)}}）</td><td>${{x.tier||(x.rule_now?'已達閾值':'')}}</td></tr>`).join('');
    document.getElementById('la-notes').textContent = (L.notes||[]).join(' ') + ' 產生時間 ' + L.generated_at + '。';
    const V = L.villages;
    if (V) {{
      document.getElementById('village-hotspots').hidden = false;
      const pc = v => (v==null) ? '—' : Math.round(v * 100) + '%';
      const B = V.backtest || {{}}, tk = B['台南高雄'] || {{}}, ot = B['其他縣市'] || {{}};
      document.getElementById('vh-kpis').innerHTML = [
        ['P ≥ 0.5 / ≥ 0.3 的村里', V.n_p50 + ' / ' + V.n_p30, '全台 ' + V.n_villages.toLocaleString('zh-Hant-TW') + ' 個村里'],
        ['近 14 天有本土病例的村里', String(V.n_with_cases14), '依居住地、發病日'],
        ['今日清單', V.list.length + ' 個村里', '前 ' + V.list_k + ' 名中 P ≥ ' + V.list_min_p + ' 者'],
        ['回測：每日前 30 名的命中率', pc(tk.precision_at_30), '台南高雄；其他縣市 ' + pc(ot.precision_at_30)]
      ].map(([a,b,c]) => `<div class="kpi"><div class="label">${{a}}</div><div class="value">${{b}}</div><div class="sub">${{c}}</div></div>`).join('');
      document.getElementById('vh-sub').textContent = V.list.length ? `依 P 排序；只列前 ${{V.list_k}} 名且 P ≥ ${{V.list_min_p}} 的村里（P ≥ 0.01 或近 14 天有病例的村里見 dengue_ewarn/outputs/latest/dengue_village_hotspots.csv）` : `目前沒有任何村里的 P ≥ ${{V.list_min_p}}。`;
      document.getElementById('vh-rows').innerHTML = V.list.map(x => `<tr class="${{x.p_ge2_14d >= 0.5 ? 'best' : ''}}"><td class="num">${{x.rank}}</td><td>${{x.county}}</td><td>${{x.town}}</td><td>${{x.village}}</td><td class="num">${{x.cases14}}</td><td>${{x.last_onset || '—'}}</td><td class="num"><b>${{f(x.p_ge2_14d)}}</b></td><td class="num">${{f(x.town_p_any14)}}</td></tr>`).join('');
      if (tk.precision_at_30 != null) document.getElementById('vh-bt').innerHTML = `<b>回測</b>（全台村里 × 12 年 6–12 月、每 2 天一個起點、只用起點當日可得資料）：每天取 P 最高的 30 個村里，台南高雄平均 ${{pc(tk.precision_at_30)}} 在 14 天內真的新增 ≥ 2 例，涵蓋當天全部事件的 ${{pc(tk.recall_at_30)}}（前 100 名 ${{pc(tk.recall_at_100)}}）；其他縣市分別為 ${{pc(ot.precision_at_30)}}、${{pc(ot.recall_at_30)}}。村里目前 0 例時，排序的 AUC 台南高雄 ${{f(tk.auc_zero_case)}}、其他縣市 ${{f(ot.auc_zero_case)}}，只看村里自身序列在這一層完全沒有資訊（0.50）。`;
      const C = V.calibration || [], cb = s => C.find(c => c.bin === s);
      const c1 = cb('(0.2, 0.3]'), c2 = cb('(0.5, 0.7]'), c3 = cb('(0.7, 0.9]'), c0 = cb('(0.05, 0.1]');
      if (c1 && c2 && c3 && c0) document.getElementById('vh-cal').innerHTML = `<b>機率怎麼解讀</b>：回測中 P 在 0.2–0.3 的村里實際發生 ${{pc(c1.obs)}}、0.5–0.7 實際 ${{pc(c2.obs)}}、0.7–0.9 實際 ${{pc(c3.obs)}}，高端略偏高；P 在 0.05–0.1 的實際 ${{pc(c0.obs)}}，低端略偏低。排序比數值本身可靠，清單請當作「先去哪裡」的順序。`;
      const A = V.assignment || {{}};
      document.getElementById('vh-notes').textContent = `近 60 天本土確定 ${{A.cases_60d}} 例；其中 ${{A.by_nearest_centroid_60d}} 例村里名對不到現行村里、改用座標找同鄉鎮最近的村里中心，${{A.unassigned_60d}} 例沒有村里名也沒有座標、未列入。資料與起點同上；模型 ${{V.model}}（PLAN_erakde §11）。`;
    }}
  }}catch(e){{ console.warn('latest.json 載入失敗', e); }}
}})();
</script>
""", f"""<script>
(async function(){{
  try{{
    const r = await fetch('../../dengue/latest.json?v=' + Date.now()); if(!r.ok) return;
    const PL = await loadPlaces('../../'); const TIER = {{'警示': 'Alert', '注意': 'Watch'}};
    const L = await r.json(); document.getElementById('la-loading').hidden = true;
    const f = (v, nd=2) => (v==null||Number.isNaN(v)) ? '—' : Number(v).toLocaleString('en-US', {{minimumFractionDigits: nd, maximumFractionDigits: nd}});
    const T = L.totals, P = L.params;
    document.getElementById('la-kpis').innerHTML = [
      ['Origin (data date)', L.origin, 'Fetched ' + (L.fetched_at||'').slice(0,16).replace('T',' ')],
      (T.pending14 == null ? ['Local confirmed, past 14 days', String(T.confirmed14), L.n_series + ' townships with local cases since 2008, by onset date'] : ['Local confirmed / pending tests, past 14 days', T.confirmed14 + ' / ' + T.pending14, L.n_series + ' townships, by onset date']),
      ['Watch / alert', T.n_watch + ' / ' + T.n_alert, 'Cut-offs p ≥ ' + P.watch_p + ' / ' + P.alert_p + '; townships already at the threshold: ' + T.n_rule_now],
      ['Highest crossing probability (within 14 days)', f(T.max_p_any14), (P.method && P.method !== 'tfm' ? 'Mean of TimesFM and neighbour KDE probabilities; ' : '') + 'threshold max(2 × weekly mean of previous 3 weeks, 3 cases)']
    ].map(([a,b,c]) => `<div class="kpi"><div class="label">${{a}}</div><div class="value">${{b}}</div><div class="sub">${{c}}</div></div>`).join('');
    const rows = L.table.filter(x => x.tier || x.confirmed14 > 0 || x.pending14 > 0 || x.rule_now);
    if (T.pending14 == null) {{ const h = document.getElementById('la-pend-h'); if (h) h.textContent = 'Pending tests (not in open data)'; }}
    document.getElementById('la-sub').textContent = rows.length ? `Townships that are flagged, at the threshold, or had cases${{T.pending14 == null ? '' : ' or pending tests'}} in the past 14 days (${{rows.length}}), sorted by the probability of crossing within 14 days` : 'No township is flagged or had local cases in the past 14 days.';
    document.getElementById('la-rows').innerHTML = rows.map(x => `<tr class="${{x.tier==='警示'?'best':''}}"><td>${{PL.county(x.county)}}</td><td>${{PL.township(x)}}</td><td class="num">${{x.known7}}</td><td class="num">${{f(x.adj7,1)}}</td><td class="num">${{f(x.thr,1)}}</td><td class="num">${{x.pending14 == null ? "—" : x.pending14}}</td><td class="num">${{f(x.p_h7)}}</td><td class="num"><b>${{f(x.p_any14)}}</b></td><td class="num">${{x.p_any14_kde==null ? "—" : f(x.p_any14_tfm) + " / " + f(x.p_any14_kde)}}</td><td class="num">${{f(x.median_h14,1)}} (${{f(x.q90_h14,1)}})</td><td>${{TIER[x.tier]||(x.rule_now?'At threshold':'')}}</td></tr>`).join('');
    const S = L.source || {{}}, cw = String(P.completeness_window || ''), cwD = cw.match(/\\d{{4}}-\\d\\d-\\d\\d–\\d{{4}}-\\d\\d-\\d\\d/), cwN = cw.match(/([\\d,]+) 例；/);
    document.getElementById('la-notes').textContent = [   // English counterpart of L.notes, with the values taken from the same JSON
      `Data: Taiwan CDC open data, “Dengue daily confirmed cases since 1998” (${{S.dataset || 'dengue-daily-determined-cases-1998'}}, CC0)${{S.file_last_modified ? ', file updated ' + S.file_last_modified.slice(0,16).replace('T',' ') : ''}}; local confirmed cases by township of residence and onset date. The file holds the cases confirmed by that day and is used as the snapshot available on the origin day (origin = the day before the file date).`,
      T.pending14 == null ? 'The open data do not include cases pending test results, so that column is empty.' : '',
      'Cases are placed by residence, as in the backtest, because the place of infection is often missing for recent cases.',
      cwD ? `The completeness adjustment uses the reporting delays in the same file, for onsets ${{cwD[0]}}${{cwN ? ' (' + cwN[1] + ' cases)' : ''}}.` : '',
      'Probabilities are interpolated from 9 quantiles and are approximate (clipped to 0.02–0.98).',
      P.method && P.method !== 'tfm' ? `Flags use the mean of the TimesFM and neighbour KDE probabilities. The cut-offs (${{P.watch_p}} / ${{P.alert_p}}) were chosen from the two-tier workload table of the 274-township backtest (see “Operational use and workload” in the validation report).` : '',
      'Generated ' + L.generated_at + '.'].filter(Boolean).join(' ');
    const V = L.villages;
    if (V) {{
      document.getElementById('village-hotspots').hidden = false;
      const pc = v => (v==null) ? '—' : Math.round(v * 100) + '%';
      const B = V.backtest || {{}}, tk = B['台南高雄'] || {{}}, ot = B['其他縣市'] || {{}};
      document.getElementById('vh-kpis').innerHTML = [
        ['Villages with P ≥ 0.5 / ≥ 0.3', V.n_p50 + ' / ' + V.n_p30, 'of ' + V.n_villages.toLocaleString('en-US') + ' villages in Taiwan'],
        ['Villages with local cases, past 14 days', String(V.n_with_cases14), 'By residence and onset date'],
        ['Today’s list', V.list.length + (V.list.length === 1 ? ' village' : ' villages'), 'Top ' + V.list_k + ' with P ≥ ' + V.list_min_p],
        ['Backtest: hit rate of the daily top 30', pc(tk.precision_at_30), 'Tainan and Kaohsiung; other counties ' + pc(ot.precision_at_30)]
      ].map(([a,b,c]) => `<div class="kpi"><div class="label">${{a}}</div><div class="value">${{b}}</div><div class="sub">${{c}}</div></div>`).join('');
      document.getElementById('vh-sub').textContent = V.list.length ? `Sorted by P; only the top ${{V.list_k}} villages with P ≥ ${{V.list_min_p}} are listed (villages with P ≥ 0.01 or with cases in the past 14 days are in dengue_ewarn/outputs/latest/dengue_village_hotspots.csv)` : `No village currently has P ≥ ${{V.list_min_p}}.`;
      document.getElementById('vh-rows').innerHTML = V.list.map(x => `<tr class="${{x.p_ge2_14d >= 0.5 ? 'best' : ''}}"><td class="num">${{x.rank}}</td><td>${{PL.county(x.county)}}</td><td>${{PL.township(x)}}</td><td>${{PL.village(x)}}</td><td class="num">${{x.cases14}}</td><td>${{x.last_onset || '—'}}</td><td class="num"><b>${{f(x.p_ge2_14d)}}</b></td><td class="num">${{f(x.town_p_any14)}}</td></tr>`).join('');
      if (tk.precision_at_30 != null) document.getElementById('vh-bt').innerHTML = `<b>Backtest</b> (all villages × 12 years, June–December, one origin every 2 days, only data available on the origin day): of the 30 villages with the highest P each day, on average ${{pc(tk.precision_at_30)}} in Tainan and Kaohsiung did get ≥ 2 new cases within 14 days, covering ${{pc(tk.recall_at_30)}} of all events that day (top 100: ${{pc(tk.recall_at_100)}}); in other counties the figures are ${{pc(ot.precision_at_30)}} and ${{pc(ot.recall_at_30)}}. For villages with 0 current cases, the ranking AUC is ${{f(tk.auc_zero_case)}} in Tainan and Kaohsiung and ${{f(ot.auc_zero_case)}} in other counties; a village’s own series carries no information there (0.50).`;
      const C = V.calibration || [], cb = s => C.find(c => c.bin === s);
      const c1 = cb('(0.2, 0.3]'), c2 = cb('(0.5, 0.7]'), c3 = cb('(0.7, 0.9]'), c0 = cb('(0.05, 0.1]');
      if (c1 && c2 && c3 && c0) document.getElementById('vh-cal').innerHTML = `<b>How to interpret the probability</b>: in the backtest, the event occurred in ${{pc(c1.obs)}} of villages with P of 0.2–0.3, ${{pc(c2.obs)}} at 0.5–0.7 and ${{pc(c3.obs)}} at 0.7–0.9, so high values are somewhat too high; at 0.05–0.1 it occurred in ${{pc(c0.obs)}}, so low values are somewhat too low. The ranking is more reliable than the value itself; read the list as the order in which to visit places.`;
      const A = V.assignment || {{}};
      document.getElementById('vh-notes').textContent = `Local confirmed cases in the past 60 days: ${{A.cases_60d}}. Matched by coordinates to the nearest village centre in the same township because the village name is not a current one: ${{A.by_nearest_centroid_60d}}; excluded because they have neither a village name nor coordinates: ${{A.unassigned_60d}}. Data and origin as above; model ${{V.model}} (PLAN_erakde §11).`;
    }}
  }}catch(e){{ console.warn('failed to load latest.json', e); }}
}})();
</script>
""")
    alert_hero = L("""<main>
  <div class="hero-kicker">Daily early warning · {L_ORIGIN}</div>
  <h1 class="page-title">登革熱鄉鎮預測式預警：<em>全台各鄉鎮，今天起 14 天</em></h1>
  <p class="lead">每天下載疾管署開放資料的登革熱確定病例個案檔，取本土病例的最新快照，經通報完整度校正後，以 TimesFM 3.0 與鄰近 KDE 的機率平均估計各鄉鎮未來 14 天內 7 日累計病例突破 EWARN 閾值的機率，依兩級門檻標示「注意」與「警示」。模型如何驗證、門檻怎麼選，見<a href="report.html">驗證報告</a>；資料與讀法見<a href="method.html">方法</a>。</p>
""", """<main>
  <div class="hero-kicker">Daily early warning · {L_ORIGIN}</div>
  <h1 class="page-title">Township-level predictive early warning for dengue: <em>every township in Taiwan, 14 days from today</em></h1>
  <p class="lead">Every day we download the Taiwan CDC open data file of confirmed dengue cases, take the latest snapshot of local cases and adjust it for reporting completeness. The mean of the TimesFM 3.0 and neighbour KDE probabilities then gives the chance that each township’s 7-day case count crosses the EWARN threshold within 14 days, flagged “Watch” or “Alert” at two cut-offs. For the validation and the choice of cut-offs, see the <a href="report.html">validation report</a>; for the data and how to read it, see <a href="method.html">Methods</a>.</p>
""").replace("{L_ORIGIN}", L("每日更新", "updated daily"))
    method_hero = L("""<main>
  <div class="hero-kicker">Method</div>
  <h1 class="page-title">登革熱預警的方法與資料</h1>
  <p class="lead">對應 CHG 情境一的驗證問題、使用的資料與回測設計，以及模型輸出（分位數、突破機率、行動門檻）該怎麼讀。驗證結果見<a href="report.html">驗證報告</a>，每日最新預警見<a href="index.html">預警</a>。</p>
""", """<main>
  <div class="hero-kicker">Method</div>
  <h1 class="page-title">Dengue early warning: methods and data</h1>
  <p class="lead">The validation question for CHG Scenario 1, the data and backtest design, and how to read the model output (quantiles, crossing probability, cut-offs for action). Results are in the <a href="report.html">validation report</a>; the latest daily warning is on <a href="index.html">Early warning</a>.</p>
""")
    places = f"""<script src="{UP}assets/places_en.js?v={ASSET_V}"></script>\n""" if EN else ""   # place names for latest.json
    H = lambda title, page: page_head(L(f"{title} · 登革熱 · 台灣重點傳染病預測", f"{title} · Dengue · {SITE_NAME}"), "dengue", page, extra_head="\n" + style + (places if page == "alert" else ""))
    end = "</main>\n" + footer
    return {"index.html": H(L("預警", "Early warning"), "alert") + alert_hero + alert_sec + village_sec + end + latest_js + "</body></html>",
            "report.html": H(L("驗證報告", "Validation report"), "report") + report_hero + report_secs + end + charts_js + "</body></html>",
            "method.html": H(L("方法", "Methods"), "method") + method_hero + method_secs + end + "</body></html>"}
