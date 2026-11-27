"""P2-b: (1) 시총 구간별 유니버스 재검증, (2) 시장 노출 관리(레짐·현금→지수·코어/위성), (3) 패닉 반등 모듈.

  .venv\\Scripts\\python.exe -m scripts.p2b_universe_exposure
출력: reports/p2b_report.md

전략은 P2에서 살아남은 '회피 + 저변동 + LGB 상위 10%' (+ 비교용 LGB 상위 10%).
모든 모델·회피군·임계값은 해당 연도 이전 데이터로만 결정 (walk-forward).
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd

import config
from scripts.p2_walkforward import HOLD, MAX_POS, YEARS, fit_fold, load

warnings.filterwarnings("ignore")

UNIVERSES = {
    "전체(현행: 시총 500억+)": lambda d: np.ones(len(d), bool),
    "시총 3천억+":           lambda d: d.mcap >= 3e11,
    "시총 1조+":             lambda d: d.mcap >= 1e12,
    "날짜별 시총 상위 300":    lambda d: d.groupby("date")["mcap"].rank(ascending=False) <= 300,
}
STRATS = {
    "회피+저변동+LGB상위10%": lambda d: (d.rank_ >= 0.9) & (d.atr_rank < 0.5) & ~d.avoid,
    "LGB상위10%":            lambda d: d.rank_ >= 0.9,
}


# ------------------------------------------------------------------ 공통
def kospi_info():
    idx = pd.read_parquet(config.INDEX_PATH)
    k = idx[idx["index"] == "KOSPI"].set_index("date")["close"].sort_index()
    fwd10 = k.shift(-10) / k - 1                       # 참고용: 종가→10일 후 종가
    bull = (k > k.rolling(200).mean()).astype(float)
    return fwd10, bull


def perf(r: pd.Series, per_year: float) -> dict:
    eq = (1 + r).cumprod()
    yrs = len(r) / per_year
    vol = r.std() * np.sqrt(per_year)
    return {"CAGR": eq.iloc[-1] ** (1 / yrs) - 1, "MDD": (eq / eq.cummax() - 1).min(),
            "변동성(연)": vol, "샤프(무위험0)": (r.mean() * per_year) / vol if vol > 0 else np.nan}


def P(x):
    return f"{x:+.1%}" if isinstance(x, (float, np.floating)) and pd.notna(x) else x


def run_universe(ds: pd.DataFrame, umask) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = ds[np.asarray(umask(ds))].copy()
    d["mkt10"] = d.groupby("date")[HOLD].transform("mean")
    d["ex10"] = d[HOLD] - d["mkt10"]
    d["atr_rank"] = d.groupby("date")["atr_pct"].rank(pct=True)
    picks = []
    for y in YEARS:
        cut = pd.Timestamp(f"{y}-01-01")
        train = d[d.date < cut - pd.Timedelta(days=config.EMBARGO_DAYS)].copy()
        test = d[(d.date >= cut) & (d.date < pd.Timestamp(f"{y+1}-01-01"))].copy()
        if test.empty or len(train) < 5000:
            continue
        _, test, _ = fit_fold(train, test)
        for s, f in STRATS.items():
            sel = test[f(test)][["date", "code", "rank_", "atr_pct", HOLD, "ex10"]].copy()
            sel["strategy"] = s
            picks.append(sel)
    return pd.concat(picks, ignore_index=True), d


def cohort(picks, strat, coh, weighting):
    p = picks[(picks.strategy == strat) & picks.date.isin(coh)]
    top = p.sort_values(["date", "rank_"], ascending=[True, False]).groupby("date").head(MAX_POS)
    w = (0.01 / (2 * top["atr_pct"])).clip(upper=1 / MAX_POS) if weighting == "risk" else pd.Series(1 / MAX_POS, index=top.index)
    r = (w * top[HOLD]).groupby(top["date"]).sum().reindex(coh, fill_value=0.0)
    inv = w.groupby(top["date"]).sum().reindex(coh, fill_value=0.0)
    return r, inv


# ------------------------------------------------------------------ main
def main():
    t0 = time.time()
    ds = load()
    k10, bull = kospi_info()
    dates = np.sort(ds.date.unique())
    coh = dates[(dates >= np.datetime64(f"{YEARS[0]}-01-01"))][::2]
    coh_idx = pd.DatetimeIndex(coh)
    per_year = len(coh) / ((coh[-1] - coh[0]) / np.timedelta64(365, "D"))
    k = pd.Series(k10.reindex(coh_idx).to_numpy(), index=coh).fillna(0.0)
    b = pd.Series(bull.reindex(coh_idx).to_numpy(), index=coh).fillna(1.0)

    md = ["# P2-b 리포트: 유니버스 · 시장 노출 · 패닉 반등", "",
          f"- walk-forward {YEARS[0]}~{YEARS[-1]}, 10거래일마다 최대 {MAX_POS}종목 10일 보유, 비용 {config.ROUND_TRIP_COST:.2%} 차감",
          "- KOSPI 수익률은 종가 기준 참고치(ETF 보수·비용 미반영)", ""]

    # ---------------- (1) 유니버스별
    rows, series = [], {}
    series["KOSPI 지수"] = k
    for uname, um in UNIVERSES.items():
        picks, d = run_universe(ds, um)
        ew = d[d.date.isin(coh)].groupby("date")[HOLD].mean().reindex(coh, fill_value=0.0)
        rows.append({"유니버스": uname, "전략": "유니버스 동일가중(기준선)", "비중": "-",
                     "평균 종목수/일": d[d.date.isin(coh)].groupby("date").size().mean(), **perf(ew, per_year), "평균투자": 1.0})
        for s in STRATS:
            for wt in ("risk", "eq"):
                r, inv = cohort(picks, s, coh, wt)
                series[f"{uname} | {s} | {wt}"] = r
                series[f"{uname} | {s} | {wt} | inv"] = inv
                ex = picks[picks.strategy == s].groupby("date")["ex10"].mean()
                rows.append({"유니버스": uname, "전략": s, "비중": "위험기반" if wt == "risk" else "동일20%",
                             "평균 종목수/일": np.nan, **perf(r, per_year), "평균투자": inv.mean(),
                             "초과(날짜평균)": ex.mean(), "초과+연도": f"{(ex.groupby(ex.index.year).mean() > 0).sum()}/{ex.index.year.nunique()}"})
        print(f"[유니버스] {uname} 완료 {time.time()-t0:.0f}초", flush=True)
    rows.insert(0, {"유니버스": "-", "전략": "KOSPI 지수 보유", "비중": "-", **perf(k, per_year), "평균투자": 1.0})
    t1 = pd.DataFrame(rows)
    md += ["## 1. 유니버스(시총 구간)별 성과", "", t1.map(P).to_markdown(index=False), ""]

    # ---------------- (2) 시장 노출 관리 — 각 유니버스의 주력 전략(회피+저변동+LGB상위10%)
    rows2, yearly = [], {}
    for uname, sname in [(u, s) for u in UNIVERSES for s in STRATS]:
        base = f"{uname} | {sname}"
        r_risk, inv_risk = series[f"{base} | risk"], series[f"{base} | risk | inv"]
        r_eq = series[f"{base} | eq"]
        variants = {
            "A. 전략만(위험기반, 나머지 현금)": r_risk,
            "B. 전략(위험기반) + 남는 현금은 KOSPI": r_risk + (1 - inv_risk) * k,
            "C. B + 약세장(KOSPI<200일선)엔 전략 비중 1/3": np.where(b > 0, r_risk + (1 - inv_risk) * k,
                                                             r_risk / 3 + (1 - inv_risk / 3) * 0.0),
            "D. 코어/위성 50:50 (KOSPI 50% + 전략 동일비중 50%)": 0.5 * k + 0.5 * r_eq,
            "E. 코어/위성 70:30": 0.7 * k + 0.3 * r_eq,
        }
        for vname, r in variants.items():
            r = pd.Series(np.asarray(r, dtype=float), index=coh)
            rows2.append({"유니버스": uname, "전략": sname, "구성": vname, **perf(r, per_year),
                          "KOSPI 대비 CAGR": perf(r, per_year)["CAGR"] - perf(k, per_year)["CAGR"]})
            if vname[:1] in ("A", "B", "D"):
                yearly[f"{uname[:8]} | {sname[:6]} | {vname[:2]}"] = r
    t2 = pd.DataFrame(rows2)
    yearly["KOSPI"] = k
    ytab = ((1 + pd.DataFrame(yearly)).groupby(pd.DatetimeIndex(coh).year).prod() - 1).T
    pd.DataFrame({k_: v for k_, v in series.items()}).to_csv(config.REPORT_DIR / "p2b_series.csv")
    md += ["## 2. 시장 노출 관리 (전략 × 유니버스)", "",
           "C의 약세장 판단은 신호일 KOSPI 종가 vs 200일 이동평균 (과거 정보만 사용).", "",
           t2.map(P).to_markdown(index=False), "", "### 연도별 수익률", "", ytab.map(P).to_markdown(), ""]

    # ---------------- (3) 패닉 반등 모듈: 과매도 종목 비율 급증일 → 시장 전체 매수
    share = ds.groupby("date").apply(lambda g: (g.r5 <= -0.10).mean(), include_groups=False).sort_index()
    mkt = ds.groupby("date")[HOLD].mean().sort_index()                 # 유니버스 동일가중 10일(비용 후)
    thr = share.expanding(min_periods=50).quantile(0.95).shift(1)       # 과거 분포의 95% 분위 (미래 미사용)
    ev = share[(share > thr)]
    ev = ev[ev.index >= pd.Timestamp("2017-01-01")]
    k20 = None
    idx = pd.read_parquet(config.INDEX_PATH)
    kc = idx[idx["index"] == "KOSPI"].set_index("date")["close"].sort_index()
    kq = idx[idx["index"] == "KOSDAQ"].set_index("date")["close"].sort_index()
    evt = pd.DataFrame({
        "과매도 비율": ev,
        "임계값": thr.reindex(ev.index),
        "유니버스 10일(비용후)": mkt.reindex(ev.index),
        "KOSPI 10일": (kc.shift(-10) / kc - 1).reindex(ev.index),
        "KOSPI 20일": (kc.shift(-20) / kc - 1).reindex(ev.index),
        "KOSDAQ 10일": (kq.shift(-10) / kq - 1).reindex(ev.index),
    })
    uncond = pd.Series({
        "유니버스 10일(비용후)": mkt[mkt.index >= "2017-01-01"].mean(),
        "KOSPI 10일": (kc.shift(-10) / kc - 1)[kc.index >= "2017-01-01"].mean(),
        "KOSPI 20일": (kc.shift(-20) / kc - 1)[kc.index >= "2017-01-01"].mean(),
        "KOSDAQ 10일": (kq.shift(-10) / kq - 1)[kq.index >= "2017-01-01"].mean(),
    })
    summ = pd.DataFrame({"패닉일 평균": evt.drop(columns=["과매도 비율", "임계값"]).mean(),
                         "패닉일 중앙": evt.drop(columns=["과매도 비율", "임계값"]).median(),
                         "패닉일 승률": (evt.drop(columns=["과매도 비율", "임계값"]) > 0).mean(),
                         "평상시 평균(전체)": uncond})
    evt_out = evt.copy()
    evt_out.index = evt_out.index.date
    md += ["## 3. 패닉 반등 모듈", "",
           "신호: 5일 −10% 이하 종목 비율이 과거 분포 95% 분위 초과 (2017~, 5거래일 간격 샘플 날짜 기준)", "",
           f"- 신호 발생 {len(ev)}회", "", summ.map(P).to_markdown(), "", "### 신호 발생일", "",
           evt_out.map(P).to_markdown(), ""]

    path = config.REPORT_DIR / "p2b_report.md"
    path.write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print(f"\n저장: {path} ({time.time()-t0:.0f}초)")


if __name__ == "__main__":
    main()
