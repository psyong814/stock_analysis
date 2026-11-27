"""P2-2: 연 단위 walk-forward 검증 (확장 윈도우).

연도 Y 검증 = Y년 1월 1일 이전 데이터(엠바고 30일)만으로 군집·회피군·LightGBM·청산규칙을 정하고,
Y년 데이터에 그대로 적용. 2019~2026의 검증 결과를 이어 붙이면 '미래를 모르는' 연속 OOS 성과가 된다.

  .venv\\Scripts\\python.exe -m scripts.p2_walkforward
출력: reports/p2_walkforward.md, reports/p2_picks.parquet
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
from core.labels import EXIT_VARIANTS, exit_name
from scripts.p2_build_exits import EXITS_PATH

warnings.filterwarnings("ignore")
COST = config.ROUND_TRIP_COST
EXITS = [exit_name(*v) for v in EXIT_VARIANTS]
HOLD = "x_T10_s0_t0"
YEARS = list(range(2019, 2027))
N_AVOID = 3          # 학습 구간 초과수익 하위 군집 수 → 회피
MAX_POS = 5


def load() -> pd.DataFrame:
    ds = pd.read_parquet(config.DATASET_PATH)
    ex = pd.read_parquet(EXITS_PATH)
    ds["code"] = ds["code"].astype(str)
    ex["code"] = ex["code"].astype(str)
    ds = ds.merge(ex, on=["date", "code"], how="inner")
    ds = ds[ds[HOLD].notna()].reset_index(drop=True)
    gap = (ds[HOLD] - ds["ret10"]).abs().max()
    assert gap < 1e-4, f"청산 그리드와 기존 라벨 불일치: {gap}"
    for c in EXITS:
        ds[c] = ds[c] - COST                                         # 비용 차감
    ds["mkt10"] = ds.groupby("date")[HOLD].transform("mean")          # 같은 날 유니버스 평균
    ds["ex10"] = ds[HOLD] - ds["mkt10"]                               # 시장 대비 초과
    ds["atr_rank"] = ds.groupby("date")["atr_pct"].rank(pct=True)     # 같은 날 변동성 순위(0=가장 낮음)
    return ds


STRATS = {
    "전체(기준선)":                lambda d: np.ones(len(d), bool),
    "회피 적용(하위군집·하위20% 제외)": lambda d: ~d.avoid & (d.rank_ >= 0.2),
    "과매도 5일≤-10%":            lambda d: d.r5 <= -0.10,
    "과매도 5일≤-15%":            lambda d: d.r5 <= -0.15,
    "과매도≤-10% + 회피군 제외":     lambda d: (d.r5 <= -0.10) & ~d.avoid,
    "과매도≤-10% + 200일선 상승":   lambda d: (d.r5 <= -0.10) & (d.ma200_slope > 0),
    "과매도≤-10% + LGB 상위50%":   lambda d: (d.r5 <= -0.10) & (d.rank_ >= 0.5),
    "LGB 상위 10%":               lambda d: d.rank_ >= 0.9,
    "LGB 상위 5%":                lambda d: d.rank_ >= 0.95,
    "LGB 하위 20% (회피 대상)":     lambda d: d.rank_ < 0.2,
    # v2: 극단 변동 종목(떨어지는 칼날·복권형) 배제
    "과매도 -10~-25% + 저변동 + 회피":  lambda d: d.r5.between(-0.25, -0.10) & (d.atr_rank < 0.5) & ~d.avoid,
    "과매도 -10~-25% + 저변동 + LGB≥50%": lambda d: d.r5.between(-0.25, -0.10) & (d.atr_rank < 0.5) & (d.rank_ >= 0.5),
    "LGB 상위 10% + 저변동 + 회피":     lambda d: (d.rank_ >= 0.9) & (d.atr_rank < 0.5) & ~d.avoid,
    "회피 적용 + 저변동":              lambda d: ~d.avoid & (d.rank_ >= 0.2) & (d.atr_rank < 0.5),
}


def fit_fold(train: pd.DataFrame, test: pd.DataFrame, seed=0):
    km = PatternModel(k=10).fit(train)
    train = train.assign(cluster=km.km_.labels_)
    test = test.assign(cluster=km.predict(test))
    cl_ex = train.groupby("cluster")["ex10"].mean()
    avoid = set(cl_ex.nsmallest(N_AVOID).index)
    train["avoid"] = train.cluster.isin(avoid)
    test["avoid"] = test.cluster.isin(avoid)

    X = FEATURES + ["cluster"]
    sub = train.sample(min(len(train), 250_000), random_state=seed)
    mdl = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=31, min_child_samples=500,
                            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5,
                            verbose=-1, random_state=seed)
    mdl.fit(sub[X], sub["ex10"].clip(-0.3, 0.3), categorical_feature=["cluster"])
    for d in (train, test):
        d["score"] = mdl.predict(d[X])
        d["rank_"] = d.groupby("date")["score"].rank(pct=True)
    return train, test, avoid


def main():
    t0 = time.time()
    ds = load()
    print(f"샘플 {len(ds):,}, 비용 {COST:.2%}")
    rows, grid_rows, picks = [], [], []
    for y in YEARS:
        cut = pd.Timestamp(f"{y}-01-01")
        train = ds[ds.date < cut - pd.Timedelta(days=config.EMBARGO_DAYS)].copy()
        test = ds[(ds.date >= cut) & (ds.date < pd.Timestamp(f"{y+1}-01-01"))].copy()
        if test.empty:
            continue
        train, test, avoid = fit_fold(train, test)
        for name, f in STRATS.items():
            mtr, mte = f(train), f(test)
            tr, te = train[mtr], test[mte]
            if len(tr) < 200 or len(te) < 30:
                continue
            means = tr[EXITS].mean()
            best = means.idxmax()                         # 청산 규칙은 학습 구간에서만 선택
            rows.append({"year": y, "strategy": name, "n_test": len(te), "best_exit": best,
                         "train_best": means[best], "test_best_exit": te[best].mean(),
                         "test_hold10": te[HOLD].mean(), "test_ex10": te["ex10"].mean(),
                         "test_med10": te[HOLD].median(),
                         "test_trim10": te[HOLD].clip(*te[HOLD].quantile([0.05, 0.95])).mean(),
                         "test_win10": (te[HOLD] > 0).mean()})
            for e in EXITS:
                grid_rows.append({"year": y, "strategy": name, "exit": e, "mean": te[e].mean(), "n": len(te)})
            sel = te[["date", "code", "r5", "rank_", "atr_pct", HOLD, "ex10", "mkt10"]].copy()
            sel["strategy"] = name
            picks.append(sel)
        print(f"{y} 완료 (학습 {len(train):,} / 검증 {len(test):,}, 회피군 {sorted(avoid)}) {time.time()-t0:.0f}초", flush=True)

    res = pd.DataFrame(rows)
    grid = pd.DataFrame(grid_rows)
    pk = pd.concat(picks, ignore_index=True)
    pk.to_parquet(config.REPORT_DIR / "p2_picks.parquet", index=False)
    res.to_csv(config.REPORT_DIR / "p2_walkforward_years.csv", index=False)

    # ---------------- 요약: 연도별 평균(연도 동일가중) & 양(+)인 연도 수
    def agg(g):
        return pd.Series({
            "검증 n": int(g.n_test.sum()),
            "10일보유 평균(연평균)": g.test_hold10.mean(),
            "중앙값": g.test_med10.mean(),
            "5%절사평균": g.test_trim10.mean(),
            "시장대비 초과(연평균)": g.test_ex10.mean(),
            "학습선택 청산규칙 평균": g.test_best_exit.mean(),
            "10일보유 +연도": f"{(g.test_hold10 > 0).sum()}/{len(g)}",
            "초과 +연도": f"{(g.test_ex10 > 0).sum()}/{len(g)}",
            "승률(10일)": g.test_win10.mean(),
        })
    summ = res.groupby("strategy", sort=False).apply(agg, include_groups=False)
    year_tab = res.pivot(index="strategy", columns="year", values="test_hold10").reindex(summ.index)
    gmean = grid.groupby(["strategy", "exit"]).apply(lambda g: np.average(g["mean"]), include_groups=False).unstack()
    gmean = gmean.reindex(summ.index)

    # ---------------- 코호트 포트폴리오 시뮬레이션 (10거래일마다 최대 5종목 동일비중, 10일 보유)
    dates = np.sort(ds.date.unique())
    dates = dates[dates >= np.datetime64(f"{YEARS[0]}-01-01")]
    coh_dates = dates[::2]                                  # 샘플 간격 5일 × 2 = 10거래일
    # 종목 선택: 후보 중 LGB 점수 순 상위 5. 비중 = §6-4 위험 기반 사이징
    #   w = 위험 1% ÷ (2×ATR%) , 종목당 상한 20% → 변동성 큰 종목일수록 적게 (나머지 현금)
    sim = {}
    for name in STRATS:
        p = pk[(pk.strategy == name) & pk.date.isin(coh_dates)]
        if name == "전체(기준선)":
            r = p.groupby("date")[HOLD].mean()              # 기준선 = 유니버스 전체 동일가중
        else:
            top = p.sort_values(["date", "rank_"], ascending=[True, False]).groupby("date").head(MAX_POS)
            w = (0.01 / (2 * top["atr_pct"])).clip(upper=1 / MAX_POS)
            r = (w * top[HOLD]).groupby(top["date"]).sum()
        sim[name] = r.reindex(coh_dates, fill_value=0.0)
    idx = pd.read_parquet(config.INDEX_PATH)
    k = idx[idx["index"] == "KOSPI"].set_index("date")["close"]
    kr = (k.shift(-10) / k - 1).reindex(pd.DatetimeIndex(coh_dates))
    sim["(참고) KOSPI 지수"] = pd.Series(kr.to_numpy(), index=coh_dates)
    sim = pd.DataFrame(sim).fillna(0.0)
    per_year = len(coh_dates) / ((coh_dates[-1] - coh_dates[0]) / np.timedelta64(365, "D"))
    perf = []
    for name, r in sim.items():
        eq = (1 + r).cumprod()
        yrs = len(r) / per_year
        dd = (eq / eq.cummax() - 1).min()
        if name in STRATS and name != "전체(기준선)":
            p = pk[(pk.strategy == name) & pk.date.isin(coh_dates)]
            top = p.sort_values(["date", "rank_"], ascending=[True, False]).groupby("date").head(MAX_POS)
            inv = ((0.01 / (2 * top["atr_pct"])).clip(upper=1 / MAX_POS).groupby(top["date"]).sum()
                   .reindex(coh_dates, fill_value=0)).mean()
        else:
            inv = 1.0
        perf.append({"전략": name, "누적수익": eq.iloc[-1] - 1, "연환산(CAGR)": eq.iloc[-1] ** (1 / yrs) - 1,
                     "최대낙폭(MDD)": dd, "코호트 승률": (r > 0).mean(), "평균 투자비중": inv})
    perf = pd.DataFrame(perf)
    eq_year = (1 + sim).groupby(pd.DatetimeIndex(sim.index).year).prod() - 1

    def P(x):
        return f"{x:+.2%}" if isinstance(x, (float, np.floating)) and pd.notna(x) else x

    md = ["# P2 walk-forward 리포트", "",
          f"- 검증 연도 {YEARS[0]}~{YEARS[-1]}: 각 연도는 그 이전 데이터만으로 군집·회피군·LightGBM·청산규칙 결정",
          f"- 모든 수익률은 비용 {COST:.2%} 차감, 진입 = 신호 다음날 시가", "",
          "## 1. 전략별 요약 (거래 1회당, 연도 평균)", "",
          summ.map(P).to_markdown(), "",
          "## 2. 연도별 10일 보유 평균 (비용 후)", "",
          year_tab.map(P).to_markdown(), "",
          "## 3. 청산 규칙별 평균 (검증 전 연도 평균, 비용 후)", "",
          "열 이름: x_T{보유일}_s{손절ATR, 0=없음}_t{목표ATR, 0=없음}", "",
          gmean.map(P).to_markdown(), "",
          f"## 4. 포트폴리오 시뮬레이션 (10거래일마다 LGB 점수 상위 최대 {MAX_POS}종목, 10일 보유)", "",
          "비중 = 위험 1% ÷ (2×ATR%), 종목당 상한 20%, 나머지 현금. 기준선 = 유니버스 전체 동일가중.", "",
          perf.set_index("전략").map(P).to_markdown(), "",
          "### 연도별 수익률", "", eq_year.T.map(P).to_markdown(), ""]
    path = config.REPORT_DIR / "p2_walkforward.md"
    path.write_text("\n".join(md), encoding="utf-8")
    sim.to_csv(config.REPORT_DIR / "p2_cohort_returns.csv")
    print("\n".join(md))
    print(f"\n저장: {path} ({time.time()-t0:.0f}초)")


if __name__ == "__main__":
    main()
