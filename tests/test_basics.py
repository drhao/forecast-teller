"""Quick sanity checks (run: python tests/test_basics.py). No pytest dependency."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from forecast_teller.baselines import naive_last, seasonal_naive  # noqa: E402
from forecast_teller.covariates import future_covariates, holiday_weekly, seasonal_features  # noqa: E402
from forecast_teller.metrics import covered, wis  # noqa: E402
from forecast_teller.weeks import next_weeks, seasonal_phase, week_start, yw_of_date, yw_range  # noqa: E402
from forecast_teller.threshold_probs import prob_ge, threshold_outlook  # noqa: E402

# weeks
yws = yw_range("201601", "202553")
assert len(yws) == 522, len(yws)
assert yws[0] == "201601" and yws[-1] == "202553"
assert next_weeks("202553", 2) == ["202601", "202602"]
assert str(week_start("202505").date()) == "2025-01-26"
assert yw_of_date("2026-02-17") == "202607"
ph = seasonal_phase(yws)
assert ph.min() >= 0 and ph.max() < 1
assert abs(seasonal_phase(["202053"])[0] - (52.5 / 53)) < 1e-9  # 53-week year handled

# covariates
hw = holiday_weekly(yws + next_weeks("202553", 10))
assert hw.loc["202505", "cny_week"] == 1 and hw.loc["202505", "holiday_days"] == 5
assert hw.loc["202407", "cny_week"] == 1 and hw.loc["202607", "cny_week"] == 1
assert hw.loc["202510", "cny_week"] == 0
pf = future_covariates(yws, 4, kinds=("season", "cny", "holiday"))
assert pf.shape == (4, 526) and pf.dtype == np.float32
assert np.allclose(seasonal_features(yws)[0] ** 2 + seasonal_features(yws)[1] ** 2, 1, atol=1e-5)

# metrics: perfect forecast with degenerate quantiles scores 0; symmetric miss scores > 0
y = np.array([10.0, 20.0])
q = np.repeat(y[:, None], 9, axis=1)
assert np.allclose(wis(y, q), 0)
q2 = q + np.linspace(-5, 5, 9)[None, :]
assert (wis(y, q2) > 0).all() and covered(y, q2, 80).all()
assert not covered(np.array([100.0, 100.0]), q2, 80).any()

# baselines
ctx = np.abs(np.sin(np.arange(200) / 8.0)) * 100 + 5
m, qq = seasonal_naive(ctx, 4)
assert m.shape == (4,) and qq.shape == (4, 9) and (np.diff(qq, axis=1) >= 0).all()
m2, qq2 = naive_last(ctx, 4)
assert np.allclose(m2, ctx[-1], atol=50) and (qq2 >= 0).all()
# threshold-crossing probabilities over the horizon
mk = lambda c, w: {"yw": w, **{f"q{k}": c + (k - 50) / 10 for k in range(10, 100, 10)}}   # q10 = c-4 … q90 = c+4
fc = [mk(8, "202641"), mk(10, "202642"), mk(12, "202643"), mk(12, "202644")]
assert abs(prob_ge(mk(10, "x"), 10) - 0.5) < 1e-9 and prob_ge(mk(10, "x"), 20) == 0.05 and prob_ge(mk(10, "x"), 0) == 0.95
to = threshold_outlook(fc, 11.0, 9.0, "RODS%", "11%")
assert to["event"] == "exceed" and to["above_now"] is False and to["first_week"] == "202643"
assert abs(to["p"] - max(to["by_h"])) < 1e-9 and to["p_indep"] >= to["p"]
to2 = threshold_outlook(fc, 11.0, 12.0, "RODS%", "11%")
assert to2["event"] == "drop" and abs(to2["p"] - (1 - min(to2["by_h"]))) < 1e-9 and to2["first_week"] == "202641"
# threshold comparisons use unrounded values: a median of 10.98 is displayed as 11.0 but has not reached 11
from forecast_teller.threshold_probs import flag_threshold, raw_forecast  # noqa: E402
_rows = __import__("pandas").DataFrame([{"target_yw": "202652", "median": 10.98, **{f"q{k}": 10.98 + (k - 50) / 10 for k in range(10, 100, 10)}}])
_ind = {"threshold": 11.0, "forecast": [{"median": 11.0}], "raw": raw_forecast(_rows, 10.96)}
flag_threshold(_ind)
assert _ind["above_threshold"] is False and _ind["forecast"][0]["above_threshold"] is False
_to = threshold_outlook(_ind["raw"]["forecast"], 11.0, _ind["raw"]["last_observed"], "RODS%", "11%")
assert _to["first_week"] is None and _to["above_now"] is False and 0.45 < _to["p"] < 0.5
# sudden-drop check on the newest week: kept when the week has a holiday / closure, paused otherwise
from forecast_teller.panel import drop_check  # noqa: E402
import pandas as pd  # noqa: E402
base = [5.3e6, 5.6e6, 5.3e6, 5.8e6]
s_hol = pd.Series(base + [4.6e6], index=["202638", "202639", "202640", "202641", "202642"])   # 202642 has the 10/23 typhoon day
assert drop_check(s_hol, "202642")["action"] == "kept"
s_no = pd.Series(base + [4.6e6], index=["202637", "202638", "202639", "202640", "202641"])    # 202641 has no holiday
assert drop_check(s_no, "202641")["action"] == "paused"
assert drop_check(pd.Series(base + [5.2e6], index=["202637", "202638", "202639", "202640", "202641"]), "202641") is None
# a file extracted before the week ended holds a partial week, even when it passes the ratio test
from forecast_teller.panel import coverage_from_national  # noqa: E402
_nat = pd.DataFrame({"lab_tests": [100.0] * 10 + [68.0]}, index=[f"2026{w}" for w in range(39, 50)])
assert coverage_from_national(_nat, asof="2026-12-16")["lab"]["last_complete"] == "202649"
assert coverage_from_national(_nat, asof="2026-12-16", extracted={"lab": pd.Timestamp("2026-12-11")})["lab"]["last_complete"] == "202648"
assert coverage_from_national(_nat, asof="2026-12-16", extracted={"lab": pd.Timestamp("2026-12-15")})["lab"]["last_complete"] == "202649"
assert holiday_weekly(["202642"]).loc["202642", "closure_days"] == 1
print("all basic checks passed")


# --- outlook.path_shape: slope-based 4-week trend
from forecast_teller.outlook import path_shape, weekly_slope_pct
sh = path_shape(84860, [80625, 77614, 75882, 77507])          # flu origin 202643: wiggle up at week 4 is still a decline
assert sh["kind"] == "slow_down" and -3 < sh["slope_pct"] < -2, sh
assert path_shape(100, [101, 99, 100, 101])["kind"] == "flat"
assert path_shape(100, [110, 121, 133, 146])["kind"] == "up"
assert path_shape(100, [115, 120, 110, 100])["kind"] == "peak"
assert path_shape(100, [80, 70, 85, 100])["kind"] == "trough"
assert path_shape(100, [96, 99, 94, 90])["kind"] != "peak"    # interior high below the origin is not a peak
assert abs(weekly_slope_pct(100, [110, 121, 133.1, 146.41]) - 10) < 0.01
assert path_shape(1677, [1616, 0, 1634, 1832])["kind"] in ("trough", "flat", "slow_up", "slow_down", "up", "down")
