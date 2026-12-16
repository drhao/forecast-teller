"""Language switch for the generated pages (docs/ in Chinese, docs/en/ in English).

`FT_LANG=en` in the environment selects English; anything else is Traditional Chinese. Every reader-facing string in
the page generators is written as ``L("中文", "English")`` so the two versions sit side by side and cannot drift apart:
when you change one, change the other. The variable is read once at import, so module-level label dicts work too, and
one process builds one language (the build scripts are run twice).
"""
from __future__ import annotations

import os
import re

LANG = "en" if os.environ.get("FT_LANG", "zh").lower().startswith("en") else "zh"
EN = LANG == "en"


def L(zh, en):
    """Pick the string for the language being built."""
    return en if EN else zh


# ---- names that come from data files -------------------------------------------------------------------------
COUNTY_EN = {
    "台北市": "Taipei City", "新北市": "New Taipei City", "桃園市": "Taoyuan City", "台中市": "Taichung City", "台南市": "Tainan City",
    "高雄市": "Kaohsiung City", "基隆市": "Keelung City", "新竹市": "Hsinchu City", "嘉義市": "Chiayi City", "新竹縣": "Hsinchu County",
    "苗栗縣": "Miaoli County", "彰化縣": "Changhua County", "南投縣": "Nantou County", "雲林縣": "Yunlin County", "嘉義縣": "Chiayi County",
    "屏東縣": "Pingtung County", "宜蘭縣": "Yilan County", "花蓮縣": "Hualien County", "台東縣": "Taitung County", "澎湖縣": "Penghu County",
    "金門縣": "Kinmen County", "連江縣": "Lienchiang County"}


def county(name: str) -> str:
    return COUNTY_EN.get(name.replace("臺", "台"), name) if EN else name


_HOLIDAYS_EN = [   # (substring in tw_holiday.csv name / category, English); order = order of output
    ("開國紀念日", "New Year’s Day"), ("小年夜", "Lunar New Year"), ("除夕", "Lunar New Year"), ("春節", "Lunar New Year"),
    ("和平紀念日", "Peace Memorial Day"), ("兒童節", "Children’s Day"), ("掃墓節", "Tomb-Sweeping Day"), ("清明節", "Tomb-Sweeping Day"),
    ("勞動節", "Labor Day"), ("端午節", "Dragon Boat Festival"), ("中秋節", "Mid-Autumn Festival"), ("孔子誕辰", "Teachers’ Day"),
    ("教師節", "Teachers’ Day"), ("國慶日", "National Day"), ("光復節", "Retrocession Day"), ("行憲紀念日", "Constitution Day"),
    ("補假", "compensatory holiday"), ("調整放假", "bridging holiday")]


def holiday_name(text: str) -> str:
    """Holiday name/category text from data/tw_holiday.csv in the current language."""
    if not EN:
        return text
    hits = list(dict.fromkeys(en for zh, en in _HOLIDAYS_EN if zh in text))
    return " / ".join(hits) if hits else "public holiday"


def closure_name(text: str) -> str:
    """Closure name from data/closures.csv; the typhoon's own name is only recorded in Chinese there."""
    return text if not EN else ("a typhoon work and school closure" if "颱風" in text else "a work and school closure")


def ordinal(v: float) -> str:
    """72 → 72nd (English percentile ranks)."""
    n = int(f"{v:.0f}")
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def days(n: int, what: str = "day") -> str:
    """1 day / 2 days (English sentences)."""
    return f"{n} {what}{'' if n == 1 else 's'}"


def press_date(source: str) -> str:
    """' of 2026-09-08' from a recorded source such as 疾管署新聞稿 2026-09-08（…）; '' when it carries no date."""
    m = re.search(r"\d{4}-\d{2}-\d{2}", str(source))
    return f" of {m[0]}" if m else ""


def drop_zh(x):
    """English build only: remove entries whose text is Chinese pipeline metadata (e.g. coverage.json sources, region lists)."""
    if not EN:
        return x
    zh = lambda v: isinstance(v, str) and re.search(r"[\u3000-\u303f\u3400-\u9fff]", v)
    if isinstance(x, dict):
        return {k: drop_zh(v) for k, v in x.items() if not zh(v)}
    return [drop_zh(v) for v in x if not zh(v)] if isinstance(x, list) else x
