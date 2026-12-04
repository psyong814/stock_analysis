"""P2-i: "무엇을 살까" 전략 비교 (research.md §7-N, 사전 등록 기준 그대로).

후보 S1~S6 를 같은 계좌 시뮬레이터(scripts.p2h_portfolio.Sim)로 2019~2026 walk-forward 평가 →
합격 기준(연수익>KOSPI, 샤프≥KOSPI, MDD>−50%, 두 구간 모두 연수익>0) → 합격 중 샤프 최고 선택.

  .venv\\Scripts\\python.exe -m scripts.p2i_selection
출력: reports/p2i_selection.md, reports/p2i_equity.csv, reports/p2i_scores.parquet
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
from scripts import p2h_portfolio as P

warnings.filterwarnings("ignore")
YEARS = list(range(2019, 2027))
LARGE = 2e11
FUND = ["bp", "ep", "sp", "roe", "op_margin", "debt_ratio", "rev_growth", "op_growth", "neg_equity"]
SCORES_PATH = config.REPORT_DIR / "p2i_scores.parquet"
LGB_KW = dict(n_estimators=300, learning_rate=0.03, num_leaves=31, min_child_samples=500, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.8, reg_lambda=5, verbose=-1, random_state=0)


# ------------------------------------------------------------------ 라벨: 다음날 시가 → H거래일 종가
def forward_returns(H_list=(20, 60)) -> pd.DataFrame:
    p = pd.read_parquet(config.PANEL_PATH, columns=["date", "code", "open", "close"])
    p["code"] = p.code.astype(str)
    p = p.sort_values(["code", "date"])
    last_date = p.date.max()
    out = []
    for code, g in p.groupby("code", sort=False):
        o, c = g.open.to_numpy("float64"), g.close.to_numpy("float64")
        n = len(c)
        delisted = g.date.iloc[-1] < last_date - pd.Timedelta(days=10)
        jr = np.abs(np.concatenate([[0], c[1:] / c[:-1] - 1]))
        jr = np.where(np.isfinite(jr), jr, 0)
        res = {"date": g.date.to_numpy(), "code": code}
        entry = np.concatenate([o[1:], [np.nan]])
        entry = np.where(entry > 0, entry, np.nan)
        for H in H_list:
            idx = np.arange(n) + H
            ex = np.where(idx < n, c[np.minimum(idx, n - 1)], c[-1] if delisted else np.nan)
            jmax = pd.Series(jr[::-1]).rolling(H, min_periods=1).max().to_numpy()[::-1]   # [i..i+H-1]
            jfwd = np.concatenate([jmax[1:], [0]])                                          # (i+1..i+H)
            r = ex / entry - 1
            r[jfwd > config.UNIVERSE["max_daily_move"]] = np.nan
            res[f"f{H}"] = r
        out.append(pd.DataFrame(res))
    return pd.concat(out, ignore_index=True)


def frame() -> pd.DataFrame:
    """학습용 전체 표본: 기술 특성 + 재무 9 + 실제 시총 + 20/60일 수익 + 대형주 안 날짜별 순위 라벨."""
    from scripts.p2_walkforward import load
    ds = load()
    ex = pd.read_parquet(config.DATA_DIR / "extra_features.parquet")
    ex["code"] = ex.code.astype(str)
    ds = ds.merge(ex[["date", "code", "mcap_true"] + FUND], on=["date", "code"], how="left")
    fr = forward_returns()
    ds = ds.merge(fr, on=["date", "code"], how="left")
    ds["L"] = ds.mcap_true >= LARGE
    for H in (20, 60):
        m = ds.L & ds[f"f{H}"].notna()
        ds.loc[m, f"y{H}"] = ds[m].groupby("date")[f"f{H}"].rank(pct=True)
    return ds


def build() -> pd.DataFrame:
    if SCORES_PATH.exists():
        return pd.read_parquet(SCORES_PATH)
    t0 = time.time()
    ds = frame()
    sig = pd.read_parquet(config.REPORT_DIR / "p2e_signals.parquet", columns=["date", "code", "grade"])
    ds = ds.merge(sig, on=["date", "code"], how="left")
    print(f"데이터 {len(ds):,}행, 대형 {int(ds.L.sum()):,} ({time.time() - t0:.0f}초)", flush=True)

    # S4 멀티팩터 (학습 없음): 대형주·자본잠식 아님·흑자(E/P>0) 안에서 날짜별 순위 평균
    ds["mom"] = ds.r250 - ds.r20
    ds["lowvol"] = -ds.vol60
    elig = ds.L & (ds.neg_equity != 1) & (ds.ep > 0)
    parts = []
    for col in ["bp", "ep", "roe", "op_margin", "mom", "lowvol"]:
        parts.append(ds[elig].groupby("date")[col].rank(pct=True))
    R = pd.concat(parts, axis=1)
    ds.loc[elig, "s4"] = R.mean(axis=1).where(R.notna().sum(axis=1) >= 4)

    # S2/S3 walk-forward LightGBM (대형주, 날짜 내 순위 라벨)
    out = []
    for y in YEARS:
        cut = pd.Timestamp(f"{y}-01-01")
        te = ds[(ds.date >= cut) & (ds.date < pd.Timestamp(f"{y + 1}-01-01")) & ds.L].copy()
        base_tr = ds[ds.date < cut - pd.Timedelta(days=config.EMBARGO_DAYS + 20)]
        km = PatternModel(k=10).fit(base_tr)                          # P2-e 와 같은 연도별 군집
        for H, name, feats in ((20, "s2", FEATURES + ["cluster"]), (60, "s3", FEATURES + ["cluster"] + FUND)):
            tr = ds[(ds.date < cut - pd.Timedelta(days=config.EMBARGO_DAYS + int(H * 1.5))) & ds.L & ds[f"y{H}"].notna()].copy()
            tr["cluster"] = km.predict(tr)
            te["cluster"] = km.predict(te)
            sub = tr.sample(min(len(tr), 300_000), random_state=0)
            m = lgb.LGBMRegressor(**LGB_KW).fit(sub[feats], sub[f"y{H}"], categorical_feature=["cluster"])
            te[name] = m.predict(te[feats])
        out.append(te)
        print(f"  {y} 학습 완료 ({time.time() - t0:.0f}초)", flush=True)
    te = pd.concat(out)
    keep = ["date", "code", "close", "atr_pct", "cluster", "grade", "f20", "f60", "s2", "s3"]
    res = te[keep].merge(ds[["date", "code", "s4"]], on=["date", "code"], how="left")
    res.to_parquet(SCORES_PATH, index=False)
    return res


# ------------------------------------------------------------------ 평가
def decile_table(sc: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, H in (("s2", 20), ("s3", 60), ("s4", 60)):
        x = sc[sc[name].notna() & sc[f"f{H}"].notna()].copy()
        x["ex"] = x[f"f{H}"] - x.groupby("date")[f"f{H}"].transform("mean")
        x["d"] = (x.groupby("date")[name].rank(pct=True) * 10).clip(upper=9.999).astype(int) + 1
        t = x.groupby(["d", "date"]).ex.mean().groupby("d").mean()
        yrs = x[x.d == 10].groupby(x.date.dt.year).ex.mean()
        rows.append({"점수": name, "보유": H, **{f"D{k}": t.get(k) for k in (1, 5, 10)},
                     "상위10% 초과>0 연도": f"{int((yrs > 0).sum())}/{len(yrs)}"})
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    sc = build()
    print(f"점수 {len(sc):,}행", flush=True)
    sc["conf"], sc["mae_med"], sc["mfe_med"], sc["rank_"] = 0.5, np.nan, np.nan, 0.5
    sim = P.Sim(sc.assign(**{P.H20: sc.f20}))
    base = sim.c.copy()
    strategies = {
        "S2 대형 스윙 ML (20일)": ("s2", "f20", 20, False),
        "S3 대형 중기 ML (60일)": ("s3", "f60", 60, False),
        "S4 대형 멀티팩터 (60일)": ("s4", "f60", 60, False),
        "S5 멀티팩터 + 회피 제외 (60일)": ("s4", "f60", 60, True),
        "S6 중기 ML + 회피 제외 (60일)": ("s3", "f60", 60, True),
    }
    rows, curves, ylist, picks_n = [], {}, {}, {}

    def record(name, eq, ex=None, tr=None, sharpe_ok=True):
        m, h = P.metrics(eq, ex, tr), P.half_metrics(eq)
        if not sharpe_ok:
            m["샤프"] = np.nan
        rows.append({"전략": name, **m, **{f"{k} CAGR": v[0] for k, v in h.items()}, **{f"{k} MDD": v[1] for k, v in h.items()}})
        curves[name], ylist[name] = eq, P.yearly(eq)

    for name, (col, fcol, hold, no_avoid) in strategies.items():
        c = base[base[col].notna()].copy()
        c["score"], c["valid"] = c[col], c[fcol].notna()
        if no_avoid:
            c = c[c.grade != "회피"]
        sim.c = c
        eq, ex, tr = sim.run(P.Cfg(name, slots=10, order="score", universe="given", hold=hold))
        record(name, eq, ex, tr)
        print(f"  {name:<28} CAGR {rows[-1]['연수익(CAGR)']:+.1%}  MDD {rows[-1]['최대낙폭']:+.1%}  샤프 {rows[-1]['샤프']:.2f}", flush=True)
    # 대형주 전체 동일가중 (20일 코호트)
    c = base.copy()
    c["valid"] = c.f20.notna()
    sim.c = c
    eq, ex, _ = sim.run(P.Cfg("[기준] 대형주 전체 동일가중", universe="given", cohort=True, order="score" if False else "rank", hold=20))
    record("[기준] 대형주 전체 동일가중", eq, ex)
    # S1 현행 (§7-M 기본, 전체 유니버스)
    cands = P.prep()
    s1 = P.Sim(cands)
    eq, ex, tr = s1.run(P.Cfg("S1"))
    record("S1 현행: 매수 등급 점수순 (20일)", eq, ex, tr)
    idx = curves["S2 대형 스윙 ML (20일)"].index
    k = sim.kospi.loc[idx[0]:idx[-1]]
    record("[기준] KOSPI 보유", k / k.iloc[0] * P.CAPITAL)

    res = pd.DataFrame(rows).set_index("전략")
    kos = res.loc["[기준] KOSPI 보유"]
    res["합격"] = [(not n.startswith("[")) and r["연수익(CAGR)"] > kos["연수익(CAGR)"] and r["샤프"] >= kos["샤프"]
                  and r["최대낙폭"] > -0.50 and r["2019~2022 CAGR"] > 0 and r["2023~2026 CAGR"] > 0
                  for n, r in res.iterrows()]
    passed = res[res.합격]
    winner = passed["샤프"].idxmax() if len(passed) else None
    pd.DataFrame(curves).to_csv(config.REPORT_DIR / "p2i_equity.csv", encoding="utf-8-sig")
    Y = pd.DataFrame(ylist).T
    write_report(res, Y, decile_table(sc), winner, time.time() - t0)
    strat = res[~res.index.str.startswith("[")]
    ref = winner or strat["샤프"].idxmax()
    summary = {"asof": str(pd.Timestamp.now().date()), "winner": winner, "ref": ref,
               "rows": [{"name": n, "cagr": r["연수익(CAGR)"], "mdd": r["최대낙폭"], "sharpe": r["샤프"],
                         "h1": r["2019~2022 CAGR"], "h2": r["2023~2026 CAGR"], "passed": bool(r["합격"])} for n, r in res.iterrows()],
               "yearly": {n: {str(k): v for k, v in r.items()} for n, r in Y.iterrows()}}
    import json
    (config.REPORT_DIR / "p2i_summary.json").write_text(json.dumps(summary, ensure_ascii=False, default=float, indent=1), encoding="utf-8")
    print(f"선택: {winner or '합격 없음 → 지수 ETF'}  ({time.time() - t0:.0f}초)")


def write_report(res, Y, dec, winner, secs):
    f = P.fmt
    L = ["# P2-i 리포트: '무엇을 살까' 전략 비교 (사전 등록 §7-N)", "",
         "- 1,000만 원 · 10칸 · 다음날 시가 정수 주 · 시간 청산 · 왕복 0.43% · 2019-01 ~ 2026-11 walk-forward",
         "- 합격: 연수익 > KOSPI, 샤프 ≥ KOSPI, MDD > −50%, 2019~22·2023~26 모두 연수익 > 0", "",
         "## 1. 결과", "",
         "| 전략 | 연수익 | 최대낙폭 | 샤프 | 투자비중 | 거래수 | 승률 | 거래당 | 19~22 | 23~26 | 합격 |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, r in res.iterrows():
        L.append(f"| {n} | {f(r['연수익(CAGR)'])} | {f(r['최대낙폭'])} | {f(r['샤프'], False)} | {f(r.get('평균 투자비중'), d=0)} | "
                 f"{'' if pd.isna(r.get('거래수')) else int(r['거래수'])} | {f(r.get('승률'), d=0)} | {f(r.get('거래당 평균'))} | "
                 f"{f(r['2019~2022 CAGR'])} | {f(r['2023~2026 CAGR'])} | {'✅' if r['합격'] else ''} |")
    L += ["", f"**선택**: {winner if winner else '합격 전략 없음 → 검증상 최선은 지수(KOSPI) 보유. 앱은 샤프 최고 전략을 참고(미검증)로만 표시'}", "",
          "## 2. 연도별 수익", "", "| 전략 | " + " | ".join(str(c) for c in Y.columns) + " |", "|---|" + "---|" * len(Y.columns)]
    for n, r in Y.iterrows():
        L.append(f"| {n} | " + " | ".join(f(v) for v in r) + " |")
    L += ["", "## 3. 점수 10분위별 같은 날 대형주 평균 대비 초과수익 (날짜 가중)", "",
          "| 점수 | 보유 | 하위 10% | 중간 | 상위 10% | 상위 10% 초과>0 연도 |", "|---|---|---|---|---|---|"]
    for _, r in dec.iterrows():
        L.append(f"| {r['점수']} | {r['보유']}일 | {f(r['D1'])} | {f(r['D5'])} | {f(r['D10'])} | {r['상위10% 초과>0 연도']} |")
    L += ["", f"_실행 {secs:.0f}초. 재현: `.venv\\Scripts\\python.exe -m scripts.p2i_selection`_"]
    (config.REPORT_DIR / "p2i_selection.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
