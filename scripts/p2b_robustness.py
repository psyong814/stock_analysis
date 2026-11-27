"""P2-b 강건성 점검: 'LGB 상위 10%' 성과가 시총 임계값·리밸런싱 시작일·난수 시드에 따라 유지되는지.

뾰족한 최적점(특정 임계값에서만 좋음) = 과적합 신호, 고른 고원(plateau) = 실재 가능성.
"""
import time
import warnings

import numpy as np
import pandas as pd

import config
from scripts.p2_walkforward import HOLD, MAX_POS, YEARS, fit_fold, load
from scripts.p2b_universe_exposure import kospi_info, perf

warnings.filterwarnings("ignore")
THRESH = [1e11, 2e11, 3e11, 5e11, 7e11, 1e12]


def picks_for(ds, thr, seed):
    d = ds[ds.mcap >= thr].copy()
    d["mkt10"] = d.groupby("date")[HOLD].transform("mean")
    d["ex10"] = d[HOLD] - d["mkt10"]
    d["atr_rank"] = d.groupby("date")["atr_pct"].rank(pct=True)
    out = []
    for y in YEARS:
        cut = pd.Timestamp(f"{y}-01-01")
        tr = d[d.date < cut - pd.Timedelta(days=config.EMBARGO_DAYS)].copy()
        te = d[(d.date >= cut) & (d.date < pd.Timestamp(f"{y+1}-01-01"))].copy()
        _, te, _ = fit_fold(tr, te, seed=seed)
        out.append(te[te.rank_ >= 0.9][["date", "rank_", "atr_pct", HOLD, "ex10"]])
    return pd.concat(out), d


def main():
    t0 = time.time()
    ds = load()
    k10, _ = kospi_info()
    dates = np.sort(ds.date.unique())
    dates = dates[dates >= np.datetime64(f"{YEARS[0]}-01-01")]
    rows = []
    for thr in THRESH:
        for seed in (0, 1):
            pk, d = picks_for(ds, thr, seed)
            for off in (0, 1):                                   # 리밸런싱 시작일 짝/홀
                coh = dates[off::2]
                per_year = len(coh) / ((coh[-1] - coh[0]) / np.timedelta64(365, "D"))
                k = pd.Series(k10.reindex(pd.DatetimeIndex(coh)).to_numpy(), index=coh).fillna(0)
                p = pk[pk.date.isin(coh)]
                top = p.sort_values(["date", "rank_"], ascending=[True, False]).groupby("date").head(MAX_POS)
                w = (0.01 / (2 * top.atr_pct)).clip(upper=0.2)
                r_risk = (w * top[HOLD]).groupby(top.date).sum().reindex(coh, fill_value=0)
                r_eq = (0.2 * top[HOLD]).groupby(top.date).sum().reindex(coh, fill_value=0)
                ew = d[d.date.isin(coh)].groupby("date")[HOLD].mean().reindex(coh, fill_value=0)
                ex = pk.groupby("date")["ex10"].mean()
                rows.append({
                    "시총≥(억)": int(thr / 1e8), "seed": seed, "시작": "짝" if off == 0 else "홀",
                    "유니버스 EW CAGR": perf(ew, per_year)["CAGR"],
                    "전략(위험) CAGR": perf(r_risk, per_year)["CAGR"], "전략(위험) MDD": perf(r_risk, per_year)["MDD"],
                    "전략(동일) CAGR": perf(r_eq, per_year)["CAGR"],
                    "코어위성50 CAGR": perf(0.5 * k + 0.5 * r_eq, per_year)["CAGR"],
                    "KOSPI CAGR": perf(k, per_year)["CAGR"],
                    "초과(날짜평균)": ex.mean(),
                    "초과+연도": int((ex.groupby(ex.index.year).mean() > 0).sum()),
                })
        print(f"시총≥{thr/1e8:.0f}억 완료 {time.time()-t0:.0f}초", flush=True)
    out = pd.DataFrame(rows)
    fmt = out.copy()
    for c in fmt.columns[3:-1]:
        fmt[c] = fmt[c].map(lambda x: f"{x:+.1%}")
    summ = out.groupby("시총≥(억)")[["전략(위험) CAGR", "전략(동일) CAGR", "코어위성50 CAGR", "KOSPI CAGR", "초과(날짜평균)"]].agg(["mean", "min"])
    summ.columns = [f"{a} {('평균' if b == 'mean' else '최저')}" for a, b in summ.columns]
    md = ["# P2-b 강건성 점검: LGB 상위 10%", "",
          "시총 임계값 × 모델 시드(0,1) × 리밸런싱 시작(짝/홀) = 각 임계값당 4회", "",
          "## 임계값별 요약 (4회 평균 / 최저)", "", summ.map(lambda x: f"{x:+.1%}").to_markdown(), "",
          "## 전체", "", fmt.to_markdown(index=False)]
    path = config.REPORT_DIR / "p2b_robustness.md"
    path.write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md[:7]))
    print(f"저장: {path} ({time.time()-t0:.0f}초)")


if __name__ == "__main__":
    main()
