#!/usr/bin/env python
"""先導試驗（2026-12-21，負面結果，PLAN §17）：事件序列介面預測「下一個病例日多久出現」。

想法來自 Yeh et al., arXiv:2612.29573「Time Series Foundation Models Can Be Effective Forecasters for Irregular
Time Series」：不把稀疏事件補進規則時間格，而是把每個事件表示成 [數值, 與前一事件的間隔]，讓凍結的 TSFM
直接預測下一個事件的間隔。這裡的事件 = 鄉鎮的「病例日」（當日本土病例 ≥ 1），數值 = 當日病例數，
間隔 = 距上一個病例日的天數；預測起點 = 每個病例日，標的 = 距下一個病例日的天數（超過 CAP 天視為沒有下一例）。

方法：evt_log   間隔取 log1p 的單變量序列 → TimesFM 3.0 預測下一步（論文測的是 TimesFM 2.5）
      evt_raw   間隔原值
      evt_joint [當日病例數, 間隔] 兩變量一起（log1p）
      grid      現行做法：7 日累計日面板、脈絡 730 天、預測 14 天；P(7 日內有下一例) = P(S7[d+7] ≥ 1)
      emp       以前幾年、全鄉鎮合併，依（當下階段 × 上一個間隔）查經驗分布
      pers      沿用上一個間隔
      base      一律報該分層的實際比例（Brier 的參考線，事後才知道，僅供對照）

資料是最終發病日資料（final 模式），沒有模擬通報延遲，結果偏樂觀。群聚起點 = 7 日累計首次達 ONSET_THR 例、
之前 ≥ 14 天低於該值（沿用 alerts.episodes 與 EWARN 下限 3 例；定義待使用者確認）。

    python scripts/event_interval_pilot.py            # 約 25 分鐘（M1；事件序列的脈絡長短不一，比日面板慢）
    python scripts/event_interval_pilot.py --rescore  # 只用已存的逐起點預測重算分數

輸出 outputs/backtest/{tag}_rows.parquet（不進 git）、{tag}_scores.csv、{tag}_onset_checks.csv。
"""
import argparse, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dengue_ewarn import OUTPUT_DIR  # noqa: E402
from dengue_ewarn.alerts import auc, episodes, prob_ge  # noqa: E402
from dengue_ewarn.data import load_panel, rolling7  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--panel", default="dengue_all")
ap.add_argument("--tag", default="dengue_evt")
ap.add_argument("--test-start", default="2010-01-01")
ap.add_argument("--rescore", action="store_true", help="skip TimesFM, reuse {tag}_rows.parquet")
args = ap.parse_args()

CAP = 28          # 超過 CAP 天沒有下一個病例日 → 記為 CAP + 1
MIN_GAPS = 2      # 起點之前至少要有幾個間隔才納入評估
MAX_CTX = 512     # 事件序列脈絡的事件數上限
GRID_L, GRID_H = 730, 14
ONSET_THR = 3.0
STAGES = ["散發(1-2)", "群聚(3-9)", "流行(≥10)"]
OUT = OUTPUT_DIR / "backtest"
ROWS = OUT / f"{args.tag}_rows.parquet"

Cdf, _ = load_panel(args.panel); days = Cdf.index; C = Cdf.to_numpy().T.astype(float); S, T = C.shape
S7 = rolling7(C)
county = np.array([c.split("|")[0] for c in Cdf.columns])
t_test = int(np.searchsorted(days, pd.Timestamp(args.test_start)))

# ---------- 起點（每個病例日）與脈絡 ----------
rows, ctx_gap, ctx_cnt, ctx_grid = [], [], [], []
for s in range(S):
    e = np.flatnonzero(C[s] > 0)
    if len(e) < 2:
        continue
    g = np.diff(e).astype(float)                                        # g[j-1] = e[j] - e[j-1]
    onset = set(episodes(S7[s], np.full(T, ONSET_THR)))
    for j in range(1, len(e)):
        d = e[j]
        nxt = e[j + 1] - d if j + 1 < len(e) else np.inf
        if not np.isfinite(nxt) and T - 1 - d < CAP:                    # 面板結尾、追蹤不足 CAP 天
            continue
        rows.append(dict(s=s, series=Cdf.columns[s], d=d, date=days[d], year=days[d].year, n_gaps=j, last_gap=g[j - 1],
                         s7=S7[s, d], onset=d in onset, y=min(nxt, CAP + 1), test=(d >= t_test) and (j >= MIN_GAPS)))
        ctx_gap.append(g[max(0, j - MAX_CTX): j]); ctx_cnt.append(C[s, e[max(1, j - MAX_CTX + 1): j + 1]])
        ctx_grid.append(S7[s, max(0, d + 1 - GRID_L): d + 1])
df = pd.DataFrame(rows)
df["stage"] = pd.cut(df.s7, [0, 2.5, 9.5, 1e9], labels=STAGES).astype(str)
df["gbin"] = pd.cut(df.last_gap, [0, 1.5, 3.5, 7.5, 28.5, 1e9], labels=False)
print(f"起點 {len(df)}，測試 {int(df.test.sum())}，其中群聚起點 {int((df.test & df.onset).sum())}；"
      f"因歷史間隔 < {MIN_GAPS} 排除的群聚起點 {int(((df.d >= t_test) & df.onset & (df.n_gaps < MIN_GAPS)).sum())}", flush=True)

# ---------- 經驗基準：前幾年、全鄉鎮合併，依（階段 × 上一個間隔）查表 ----------
QL = np.arange(1, 10) / 10
emp_q = np.full((len(df), 9), np.nan); emp7 = np.full(len(df), np.nan); emp14 = emp7.copy()
for yr in sorted(df.year.unique()):
    tr = df[df.year < yr]
    if len(tr) < 100:
        continue
    cell = {k: v.y.to_numpy() for k, v in tr.groupby(["stage", "gbin"])}
    st = {k: v.y.to_numpy() for k, v in tr.groupby("stage")}
    for i in df.index[df.year == yr]:
        v = cell.get((df.stage[i], df.gbin[i]))
        if v is None or len(v) < 30:
            v = st.get(df.stage[i], tr.y.to_numpy())
        emp_q[i] = np.quantile(v, QL); emp7[i] = (v <= 7).mean(); emp14[i] = (v <= 14).mean()

# ---------- TimesFM ----------
te = df.index[df.test].to_numpy()
if args.rescore:
    D = pd.read_parquet(ROWS)
    assert len(D) == len(te) and (D.d.to_numpy() == df.d[te].to_numpy()).all(), "rows 檔與目前的起點不一致，請重跑"
else:
    from dengue_ewarn.model import TimesFM3Model
    m = TimesFM3Model(batch_size=32)

    def run(name, ctxs, h, pick, **kw):
        t0 = time.time(); out = []
        for i in range(0, len(ctxs), 1024):
            out.extend(m.forecast(ctxs[i:i + 1024], h, **kw))
        print(f"  {name}: {len(ctxs)} 個脈絡，{time.time() - t0:.0f}s", flush=True)
        return np.stack([pick(q) for _, q in out])

    Q = {"evt_log": run("evt_log", [ctx_gap[i] for i in te], 1, lambda q: q[0], log1p=True),
         "evt_raw": run("evt_raw", [ctx_gap[i] for i in te], 1, lambda q: q[0]),
         "evt_joint": run("evt_joint", [np.stack([ctx_cnt[i], ctx_gap[i]]) for i in te], 1, lambda q: q[1, 0], log1p=True)}
    G = run("grid", [ctx_grid[i] for i in te], GRID_H, lambda q: q)                # (n, 14, 9)
    D = df.loc[te].reset_index(drop=True); n = len(D)
    for k, q in Q.items():
        D[f"med_{k}"], D[f"q10_{k}"], D[f"q90_{k}"] = q[:, 4], q[:, 0], q[:, 8]
        D[f"p7_{k}"] = 1 - prob_ge(q, np.full(n, 7.5)); D[f"p14_{k}"] = 1 - prob_ge(q, np.full(n, 14.5))
    D["med_emp"], D["q10_emp"], D["q90_emp"] = emp_q[te, 4], emp_q[te, 0], emp_q[te, 8]
    D["p7_emp"], D["p14_emp"] = emp7[te], emp14[te]
    g7 = prob_ge(G[:, 6], np.full(n, 0.5)); g14 = prob_ge(G[:, 13], np.full(n, 0.5))
    D["p7_grid"], D["p14_grid"] = g7, np.maximum(g7, g14)                         # 14 日：兩個 7 日視窗取較大者
    D["med_pers"] = D.last_gap
    D.to_parquet(ROWS, index=False)

# ---------- 計分 ----------
y = D.y.to_numpy(); ok = D.p7_emp.notna().to_numpy()                     # 經驗基準要有前幾年資料的起點才比
D["ctx_len"] = pd.cut(D.n_gaps, [0, 7.5, 31.5, 1e9], labels=["歷史<8", "歷史8-31", "歷史≥32"]).astype(str)
cap = lambda a: np.minimum(np.asarray(a, dtype=float), CAP + 1)


def score(mask, label):
    out = []; yc = y[mask]; e7 = yc <= 7; e14 = yc <= 14
    head = dict(stratum=label, n=int(mask.sum()), rate7=e7.mean(), rate14=e14.mean())
    for k in ["evt_log", "evt_raw", "evt_joint", "grid", "emp", "pers"]:
        r = dict(head, method=k)
        if f"med_{k}" in D:
            med = cap(D[f"med_{k}"][mask]); r["mae_days"] = np.abs(med - yc).mean(); r["mae_log"] = np.abs(np.log1p(med) - np.log1p(yc)).mean()
        if f"q10_{k}" in D:
            r["cov80"] = ((yc >= cap(D[f"q10_{k}"][mask]) - 1e-9) & (yc <= cap(D[f"q90_{k}"][mask]) + 1e-9)).mean()
        if f"p7_{k}" in D:
            p7, p14 = D[f"p7_{k}"][mask].to_numpy(), D[f"p14_{k}"][mask].to_numpy()
            r.update(auc7=auc(e7, p7), brier7=((p7 - e7) ** 2).mean(), auc14=auc(e14, p14), brier14=((p14 - e14) ** 2).mean())
        out.append(r)
    out.append(dict(head, method="base", auc7=0.5, brier7=e7.mean() * (1 - e7.mean()), auc14=0.5, brier14=e14.mean() * (1 - e14.mean())))
    return out


tab = score(ok, "全部病例日")
for st_ in STAGES:
    tab += score(ok & (D.stage == st_).to_numpy(), st_)
on = ok & D.onset.to_numpy()
tab += score(on, "群聚起點")
for cl in ["歷史<8", "歷史8-31", "歷史≥32"]:
    tab += score(on & (D.ctx_len == cl).to_numpy(), f"群聚起點・{cl}")
R = pd.DataFrame(tab); R.to_csv(OUT / f"{args.tag}_scores.csv", index=False, float_format="%.4f")
pd.set_option("display.width", 250); print(R.round(3).to_string(index=False))

# ---------- 群聚起點：基準率與簡單資訊的鑑別力（看是模型不行，還是資訊本身不夠） ----------
O = D[on]; yo = O.y.to_numpy(); e7 = yo <= 7; e14 = yo <= 14
others = np.array([S7[county == county[s], d].sum() - S7[s, d] for s, d in zip(O.s, O.d)])   # 同縣市其他鄉鎮的 7 日病例
chk = [("n", len(O)), ("rate7", e7.mean()), ("rate14", e14.mean()), ("no_next_within_cap", (yo > CAP).mean())]
chk += [(f"days_q{int(q * 100)}", np.quantile(yo, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)]
chk += [("auc7_cluster_size", auc(e7, O.s7.to_numpy())), ("auc7_last_gap_short", auc(e7, -O.last_gap.to_numpy())),
        ("auc7_county_others", auc(e7, others)), ("auc14_county_others", auc(e14, others))]
for lab, lo, hi in [("0", -1, 0.5), ("1-9", 0.5, 9.5), ("10-99", 9.5, 99.5), ("100+", 99.5, 1e12)]:
    k = (others > lo) & (others <= hi)
    chk += [(f"county_others_{lab}_n", int(k.sum())), (f"county_others_{lab}_rate7", e7[k].mean()), (f"county_others_{lab}_rate14", e14[k].mean())]
K = pd.DataFrame(chk, columns=["check", "value"]); K.to_csv(OUT / f"{args.tag}_onset_checks.csv", index=False, float_format="%.4f")
print(K.round(3).to_string(index=False))
