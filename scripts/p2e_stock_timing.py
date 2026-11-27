"""P2-e: 개별 종목 타이밍 검증 — "패턴 그룹 신호대로 사고팔면, 같은 종목을 그냥 보유하는 것보다 나은가?"

walk-forward(2019~2026): 매년 그 이전 데이터로 KMeans 군집·군집별 통계·LightGBM을 학습 → 그 해 신호 생성.
신호 등급 (학습 구간 통계로만 결정):
  - 회피(AVOID): 학습 구간 '유니버스 대비 초과수익' 하위 3개 군집, 또는 LGB 순위 하위 20%
  - 매수(BUY):  회피가 아니고, 군집의 학습 구간 20일 비용후 기대값 > 0 이고 LGB 순위 상위 30%
  - 중립(NEUTRAL): 나머지
종목별 타이밍 시뮬레이션 (5거래일 단위 블록, 다음날 시가 진입, 전환 시 비용):
  - A. 회피만: 보유하다가 '회피'면 매도, 회피 해제되면 재매수
  - B. 매수 신호: '매수'일 때만 매수, 최소 보유 4블록(20일) 후 '매수' 아니면 매도
  - 기준: 같은 종목 계속 보유
  .venv\\Scripts\\python.exe -m scripts.p2e_stock_timing
"""
from __future__ import annotations

import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

import config
from core.clustering import PatternModel
from core.features import FEATURES
from scripts.p2_walkforward import HOLD, load

warnings.filterwarnings("ignore")
H20 = "x_T20_s0_t0"
YEARS = list(range(2019, 2027))
BUY_COST = config.COST["commission"] + config.COST["slippage"]
SELL_COST = config.COST["sell_tax"] + config.COST["commission"] + config.COST["slippage"]


def signals() -> pd.DataFrame:
    ds = load()
    ex = pd.read_parquet(config.DATA_DIR / "extra_features.parquet", columns=["date", "code", "mcap_true"])
    ds = ds.merge(ex, on=["date", "code"], how="left")
    out = []
    for y in YEARS:
        cut = pd.Timestamp(f"{y}-01-01")
        tr = ds[ds.date < cut - pd.Timedelta(days=config.EMBARGO_DAYS + 20)].copy()
        te = ds[(ds.date >= cut) & (ds.date < pd.Timestamp(f"{y+1}-01-01"))].copy()
        km = PatternModel(k=10).fit(tr)
        tr["cluster"], te["cluster"] = km.km_.labels_, km.predict(te)
        st = tr.groupby("cluster").agg(ex10=("ex10", "mean"), h20=(H20, "mean"))
        avoid = set(st.ex10.nsmallest(3).index)
        good = set(st.index[(st.h20 > 0)]) - avoid
        X = FEATURES + ["cluster"]
        sub = tr.sample(min(len(tr), 250_000), random_state=0)
        m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=31, min_child_samples=500,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5, verbose=-1, random_state=0)
        m.fit(sub[X], sub["ex10"].clip(-0.3, 0.3), categorical_feature=["cluster"])
        te["rank_"] = pd.Series(m.predict(te[X]), index=te.index).groupby(te.date).rank(pct=True)
        te["avoid"] = te.cluster.isin(avoid) | (te.rank_ < 0.2)
        te["buy"] = ~te.avoid & te.cluster.isin(good) & (te.rank_ >= 0.7)
        te["grade"] = np.where(te.avoid, "회피", np.where(te.buy, "매수", "중립"))
        out.append(te)
        print(f"{y}: 회피군 {sorted(avoid)}, 기대값+ 군집 {sorted(good)}", flush=True)
    return pd.concat(out, ignore_index=True)


def simulate(g: pd.DataFrame, mode: str, min_hold: int = 4) -> dict:
    """종목 1개. 블록 수익 = ret5 (다음날 시가 → 5일 후 종가)."""
    r = g["ret5"].to_numpy()
    av = g["avoid"].to_numpy()
    bu = g["buy"].to_numpy()
    n = len(r)
    pos = np.zeros(n, bool)
    held, h = False, 0
    for i in range(n):
        if mode == "A":
            held = not av[i]
        else:
            if not held and bu[i]:
                held, h = True, 0
            elif held and h >= min_hold and not bu[i]:
                held = False
        pos[i] = held
        h += 1 if held else 0
    sw = np.diff(np.r_[False, pos].astype(int))
    cost = np.where(sw[: n] > 0, BUY_COST, 0) + np.where(sw[: n] < 0, SELL_COST, 0)
    timed = pos * r - cost
    # 마지막에 보유 중이면 매도 비용
    if pos[-1]:
        timed[-1] -= SELL_COST
    bh = r.copy()
    bh[0] -= BUY_COST
    bh[-1] -= SELL_COST
    def stats(x):
        eq = np.cumprod(1 + x)
        yrs = max(n * 5 / 250, 0.25)
        return eq[-1] ** (1 / yrs) - 1, (eq / np.maximum.accumulate(eq) - 1).min()
    ct, mt = stats(timed)
    cb, mb = stats(bh)
    return {"cagr_t": ct, "mdd_t": mt, "cagr_b": cb, "mdd_b": mb, "expo": pos.mean(), "n": n,
            "switches": int((sw != 0).sum())}


def P(x):
    return f"{x:+.1%}" if isinstance(x, (float, np.floating)) and pd.notna(x) else x


def main():
    t0 = time.time()
    te = signals()
    te = te[te.ret5.notna()].sort_values(["code", "date"]).reset_index(drop=True)
    te["big"] = np.where(te.mcap_true >= 2e11, "시총2천억+", "시총2천억미만")
    md = ["# P2-e 개별 종목 타이밍 검증 — 같은 종목 보유 대비", "",
          f"- walk-forward 2019~2026, 5거래일 블록, 매수비용 {BUY_COST:.2%}/매도비용 {SELL_COST:.2%}", ""]

    # 1) 신호 등급별 이후 수익 (OOS)
    rows = []
    for grade in ("회피", "중립", "매수"):
        x = te[te.grade == grade]
        r = {"등급": grade, "표본": len(x), "비중": len(x) / len(te)}
        for h, col in ((5, "ret5"), (10, HOLD), (20, H20)):
            v = x[col] - (config.ROUND_TRIP_COST if col == "ret5" else 0)
            r[f"{h}일 평균(비용후)"] = v.mean()
            r[f"{h}일 중앙"] = v.median()
            r[f"{h}일 상승확률"] = (v > 0).mean()
        r["20일 MAE 중앙"] = x["mae10"].median()
        r["20일 MFE 중앙"] = x["mfe10"].median()
        yr = x.groupby(x.date.dt.year)[H20].mean()
        r["20일 평균>전체평균 연도"] = f"{(yr > te.groupby(te.date.dt.year)[H20].mean().reindex(yr.index)).sum()}/{len(yr)}"
        rows.append(r)
    md += ["## 1. 신호 등급별 이후 성과 (검증 구간, 비용 차감)", "", pd.DataFrame(rows).map(P).to_markdown(index=False), "",
           "등급 간 차이가 클수록 신호가 유용. '20일 평균>전체평균 연도'는 8년 중 몇 해 그 등급이 전체 평균보다 좋았는지.", ""]

    # 등급별 연도 표
    yt = te.groupby([te.date.dt.year, "grade"])[H20].mean().unstack()
    yt["전체"] = te.groupby(te.date.dt.year)[H20].mean()
    md += ["### 연도별 20일 평균(비용후)", "", yt.map(P).to_markdown(), ""]

    # 2) 종목별 타이밍 시뮬레이션
    for mode, lab in (("A", "A. 회피 신호만 (회피면 매도)"), ("B", "B. 매수 신호 (매수 시 진입, 최소 20일 보유)")):
        res = []
        for code, g in te.groupby("code", sort=False):
            if len(g) < 26:                                  # 최소 반년치 블록
                continue
            s = simulate(g, mode)
            s["code"], s["big"] = code, g["big"].iloc[-1]
            res.append(s)
        R = pd.DataFrame(res)
        R["d_cagr"] = R.cagr_t - R.cagr_b
        R["d_mdd"] = R.mdd_t - R.mdd_b
        summ = []
        for bucket, x in [("전체", R)] + list(R.groupby("big")):
            summ.append({"구분": bucket, "종목수": len(x),
                         "보유 대비 수익률 개선 종목 비율": (x.d_cagr > 0).mean(),
                         "CAGR 차이 중앙": x.d_cagr.median(),
                         "타이밍 CAGR 중앙": x.cagr_t.median(), "보유 CAGR 중앙": x.cagr_b.median(),
                         "MDD 개선 종목 비율": (x.d_mdd > 0).mean(), "MDD 차이 중앙": x.d_mdd.median(),
                         "평균 보유비중": x.expo.mean(), "연평균 매매횟수": (x.switches / (x.n * 5 / 250)).mean()})
        md += [f"## 2-{mode}. {lab}", "", pd.DataFrame(summ).map(lambda v: P(v) if not isinstance(v, (int, np.integer)) else v).to_markdown(index=False), ""]
        # 무작위 타이밍 대조: 같은 보유비중으로 무작위 보유했을 때 기대 수익 ≈ 보유비중 × 보유 수익 → 신호의 순수 가치
        held_ret = []
        for code, g in te.groupby("code", sort=False):
            pass
    # 3) 신호 판별력: 보유 블록 vs 미보유 블록 평균 수익 (A 기준: 회피 vs 비회피)
    d1 = te.groupby(te.avoid)["ret5"].mean()
    d2 = te.groupby(te.buy)["ret5"].mean()
    md += ["## 3. 신호 판별력 (5일 블록 평균 수익, 비용 전)", "",
           f"- 회피 블록 {d1.get(True, np.nan):+.2%} vs 비회피 블록 {d1.get(False, np.nan):+.2%}",
           f"- 매수 블록 {d2.get(True, np.nan):+.2%} vs 비매수 블록 {d2.get(False, np.nan):+.2%}", ""]
    path = config.REPORT_DIR / "p2e_stock_timing.md"
    path.write_text("\n".join(md), encoding="utf-8")
    te[["date", "code", "cluster", "rank_", "grade", "ret5", HOLD, H20, "mae10", "mfe10", "mcap_true"]].to_parquet(
        config.REPORT_DIR / "p2e_signals.parquet", index=False)
    print("\n".join(md))
    print(f"저장: {path} ({time.time()-t0:.0f}초)")


if __name__ == "__main__":
    main()
