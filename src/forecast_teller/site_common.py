"""Shared pieces for the generated pages of the GitHub Pages site (docs/).

The navigation itself lives in docs/assets/nav.js (single source of truth); generated pages only emit an
empty <header class="masthead" data-disease=… data-page=…> followed by the nav.js tag. Method pages for all
four diseases use `method_page` so their layout stays identical.
"""
from __future__ import annotations

from pathlib import Path

from .i18n import EN, L

ASSET_V = "nav3"   # bump to bust browser caches of epi.css / charts.js / nav.js
FONTS = ('<link rel="preconnect" href="https://fonts.googleapis.com"><link href="https://fonts.googleapis.com/css2?'
         + L('', 'family=Noto+Sans:wght@400;500;600;700&family=Noto+Serif:wght@600;700&')   # Latin glyphs first on the English pages (curly quotes)
         + 'family=Noto+Sans+TC:'
         'wght@400;500;600;700&family=Noto+Serif+TC:wght@600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">')
DISEASE_NAME = {"flu": L("類流感", "Influenza-like illness"), "covid": L("新冠", "COVID-19"), "ev": L("腸病毒", "Enterovirus"), "dengue": L("登革熱", "Dengue")}


SITE_NAME = L("台灣重點傳染病預測", "Infectious Disease Forecasts for Taiwan")
UP = "../../" if EN else "../"   # from docs/<disease>/ or docs/en/<disease>/ back to docs/


def site_root(root: Path) -> Path:
    """Where this language's pages go: docs/ (Chinese) or docs/en/ (English)."""
    return Path(root) / "docs" / "en" if EN else Path(root) / "docs"


def relabel_backtest(bt: dict, ind: dict, config_labels: dict, seg_labels: dict, thr_note) -> dict:
    """The published Chinese backtest.json with every label in the current language, so both versions share one set of
    numbers (and the English build does not need the backtest parquet files). thr_note: target key → text."""
    for key, t in bt["targets"].items():
        t.update(ind[key], thr_note=thr_note(key), best_label=config_labels.get(t["best"], t["best"]))
        for seg, s in t["segments"].items():
            s["label"] = seg_labels[seg]
            for x in s["leaderboard"]:
                x["label"] = config_labels.get(x["config"], x["config"])
    return {**bt, "config_labels": config_labels, "seg_labels": seg_labels}


def masthead(disease: str, page: str, up: str = UP) -> str:
    return (f'<header class="masthead" data-disease="{disease}" data-page="{page}"></header>\n'
            f'<script src="{up}assets/nav.js?v={ASSET_V}"></script>')


def page_head(title: str, disease: str, page: str, up: str = UP, charts: bool = True, extra_head: str = "") -> str:
    """<!doctype> … <body> + masthead. `up` is the relative path from the page to docs/."""
    scripts = (f'<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>\n'
               f'<script src="{up}assets/charts.js?v={ASSET_V}" defer></script>') if charts else ""
    return f"""<!doctype html>
<html lang="{L('zh-Hant', 'en')}"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
{FONTS}
<link rel="stylesheet" href="{up}assets/epi.css?v={ASSET_V}">
{scripts}{extra_head}
</head><body>
{masthead(disease, page, up)}
"""


from .outlook import METHOD_NOTE as TREND_LINE  # noqa: E402


def reading_items(threshold_line: str) -> list[str]:
    """How to read a weekly quantile forecast; shared by the three weekly-forecast diseases."""
    return [
        L("<b>先看區間，不看單點。</b>模型對每個未來週輸出 9 個分位數（q10–q90）。中位數是「一半機會比它高、一半比它低」；q10–q90 為 80% 預測區間，q20–q80 為 60%。區間寬代表不確定，是資訊不是缺陷。", "<b>Look at the interval, not a single point.</b> For each future week the model outputs 9 quantiles (q10–q90). The median is the value the outcome is equally likely to fall above or below; q10–q90 is the 80% prediction interval and q20–q80 the 60% interval. A wide interval signals uncertainty; it is information, not a defect."),
        L("<b>預測起點是最新的完整申報週。</b>本週尚未結束、或申報明顯未齊的週不進入模型；各指標的起點可能不同（例如重症依發病週，通報較慢）。", "<b>The forecast origin is the latest complete reporting week.</b> Weeks that have not ended, or are clearly incompletely reported, do not enter the model; origins can differ across indicators (e.g. severe cases are counted by onset week and reported more slowly)."),
        L("<b>「下週續升機率」</b>是第 1 週分布高於起點週觀測值的比例，由 9 個分位數線性內插而得，上下限 5%–95%。", "<b>“Probability of a further rise next week”</b> is the share of the week-1 distribution above the observed value in the origin week, linearly interpolated from the 9 quantiles and capped at 5%–95%."),
        TREND_LINE,
        threshold_line,
        L("<b>「已驗證」</b>標記表示該目標週的實際值已公布，可直接比對；每週的預測都存檔（forecast_log），並與日後的實際值比對評估。", "<b>“Verified”</b> means the actual value for that target week has been published and can be compared directly; every weekly forecast is archived (forecast_log) and evaluated against the later actual values."),
        L("<b>1–2 週最可靠，3–4 週僅供規劃參考。</b>回測中誤差隨預測週數大致線性上升。", "<b>1–2 weeks ahead is most reliable; 3–4 weeks ahead is for planning only.</b> In the backtest, error rises roughly linearly with horizon."),
    ]


THRESHOLD_PROB_LINE = (L("<b>「未來 4 週內超過閾值的機率」</b>：模型只給每週各自的分布，沒有聯合路徑。主值取 4 週中最高的單週機率，等於假設各週誤差同向"
                       "（同一模型連續週的誤差高度正相關，這是合理近似）；另列各週獨立時的上界 1 − Π(1 − p<sub>h</sub>)。"
                       "指標已在閾值之上時，改報「4 週內降到閾值以下」的機率。", ("<b>“Probability of exceeding the threshold within the next 4 weeks”</b>: the model gives a separate distribution for each week, with no joint path. The headline value is the highest single-week probability among the 4 weeks, which assumes errors move together across weeks "
                       "(errors of the same model in consecutive weeks are strongly positively correlated, so this is a reasonable approximation); the upper bound under independent weeks, 1 − Π(1 − p<sub>h</sub>), is also shown. "
                       "When the indicator is already above the threshold, the probability of falling below it within 4 weeks is reported instead.")))


def method_page(disease: str, title: str, kicker: str, h1: str, lead: str, sections: list[tuple[str, str, str]], footer: str,
                up: str = UP) -> str:
    """sections: [(heading, english, html_body)]; numbered 01, 02, … ."""
    body = "".join(f"""
  <section>
    <div class="section-head"><span class="section-num">{i:02d}</span><h2>{h}</h2><span class="en">{en}</span></div>
    {html}
  </section>""" for i, (h, en, html) in enumerate(sections, 1))
    return page_head(title, disease, "method", up, charts=False) + f"""<main>
  <div class="hero-kicker">{kicker}</div>
  <h1 class="page-title">{h1}</h1>
  <p class="lead">{lead}</p>{body}
</main>
<footer class="site-footer">{footer}</footer>
</body></html>"""


def table(head: list[str], rows: list[list[str]], num_cols: tuple[int, ...] = ()) -> str:
    nc = ' class="num"'
    th = "".join(f"<th{nc if i in num_cols else ''}>{h}</th>" for i, h in enumerate(head))
    tr = "".join("<tr>" + "".join(f"<td{nc if i in num_cols else ''}>{c}</td>" for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f'<div class="tbl-wrap"><table class="tbl compact"><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table></div>'


def ul(items: list[str], cls: str = "findings") -> str:
    return f'<ul class="{cls}">' + "".join(f"<li>{x}</li>" for x in items) + "</ul>"


def od_source(cov: dict, dataset: str, title: str) -> str:
    """Data-source cell for an open-data file: title, dataset link and the file's last-modified time (coverage.json['opendata'])."""
    m = next((x for x in cov.get("opendata", []) if x["dataset"] == dataset), None)
    when = L(f"，檔案更新 {m['last_modified'].replace(' (UTC+8)', '')}", f"; file updated {m['last_modified'].replace(' (UTC+8)', '')}") if m else ""
    return L(f'{title}（開放資料 <a href="https://data.cdc.gov.tw/dataset/{dataset}"><code>{dataset}</code></a>{when}）', f'{title} (open data <a href="https://data.cdc.gov.tw/dataset/{dataset}"><code>{dataset}</code></a>{when})')
