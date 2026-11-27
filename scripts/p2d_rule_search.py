"""P2-d: 기술적 규칙(볼린저·RSI·이동평균·모멘텀·거래량) 조합 탐색 + KOSPI 타이밍 + 결합.

핵심 원칙 — 과적합 방지:
  수천 개 규칙 중 '과거 최고'는 운일 가능성이 높다. 그래서 매년 Y에 대해
  'Y 이전 데이터만으로 가장 좋았던 규칙'을 고르고 Y에 적용(중첩 walk-forward).
  이렇게 이어 붙인 성과 = 이 탐색 방법을 실제로 썼을 때 기대할 수 있는 성과.
  비교용으로 '전 기간 사후 최고 규칙'(인샘플, 낙관적)도 함께 보고한다.

포트폴리오: 실제 시총 유니버스, 최대 10종목 동일비중(후보 부족 시 현금), 보유 10/20일, 비용 0.43% 차감,
           리밸런싱 시작일(위상) 전부 평균.
  .venv\\Scripts\\python.exe -m scripts.p2d_rule_search
"""
from __future__ import annotations

import itertools
import json
import time
import warnings

import numpy as np
import pandas as pd

import config
from scripts.p2_walkforward import HOLD, load

warnings.filterwarnings("ignore")
H20 = "x_T20_s0_t0"
K = config.MAX_POSITIONS
TEST_YEARS = list(range(2019, 2027))
MIN_AVG_PICKS = 5            # 학습 구간 평균 종목 수가 이보다 적은 규칙은 선택 제외(분산 부족)
UNIVERSE_MCAP = {"시총1천억+": 1e11, "시총2천억+": 2e11}
ETF_COST = 0.001             # 지수 ETF 전환 1회 왕복 비용 가정 (ETF는 거래세 없음)


# ------------------------------------------------------------------ 데이터
def prep(min_mcap: float) -> pd.DataFrame:
    ds = load()
    ex = pd.read_parquet(config.DATA_DIR / "extra_features.parquet", columns=["date", "code", "mcap_true"])
    ds = ds.merge(ex, on=["date", "code"], how="left")
    ds["mcap"] = ds["mcap_true"].fillna(ds["mcap"])
    ds = ds[(ds.mcap >= min_mcap) & ds[H20].notna()].copy()
    g = ds.groupby("date")
    ds["r120_rk"] = g["r120"].rank(pct=True)
    ds["bbw_rk"] = g["bb_width"].rank(pct=True)
    ds["atr_rk"] = g["atr_pct"].rank(pct=True)
    return ds.sort_values("date").reset_index(drop=True)


def components(d: pd.DataFrame):
    T = {  # 추세
        "T0": np.ones(len(d), bool),
        "T1_종가>200일선": d.ma_dist_200 > 0,
        "T2_정배열(20>60>120)": (d.ma_dist_20 > 0) & (d.ma_dist_60 > d.ma_dist_20) & (d.ma_dist_120 > d.ma_dist_60),
        "T3_200일선위+상승": (d.ma_dist_200 > 0) & (d.ma200_slope > 0),
        "T4_60일선위+상승": (d.ma_dist_60 > 0) & (d.ma60_slope > 0),
    }
    M = {  # 모멘텀
        "M0": np.ones(len(d), bool),
        "M1_RS120>0": d.rs_120 > 0,
        "M2_120일수익 상위30%": d.r120_rk >= 0.7,
        "M3_52주고점-10%내": d.dd_250 > -0.10,
    }
    E = {  # 진입 신호
        "E0": np.ones(len(d), bool),
        "E1_RSI14<40": d.rsi14 < 40,
        "E2_RSI2<15": d.rsi2 < 15,
        "E3_BB하단(%B<0.2)": d.bb_pctb < 0.2,
        "E4_스퀴즈후상단(%B>0.8,폭하위30%)": (d.bb_pctb > 0.8) & (d.bbw_rk < 0.3),
        "E5_MACD히스토>0": d.macd_hist > 0,
        "E6_RSI14 50~70": d.rsi14.between(50, 70),
        "E7_20일선 눌림(-3~0%)": d.ma_dist_20.between(-0.03, 0),
    }
    V = {  # 거래량
        "V0": np.ones(len(d), bool),
        "V1_거래량증가(5/60>1.2)": d.vol_ratio_5_60 > 1.2,
        "V2_거래량감소(5/60<0.8)": d.vol_ratio_5_60 < 0.8,
    }
    R = {  # 후보 중 10종목 고르는 순서 (큰 값 우선이 되도록 부호 조정)
        "R1_상대강도높은순": d.rs_120.to_numpy(),
        "R2_단기많이눌린순": -d.r20.to_numpy(),
        "R3_변동성낮은순": -d.atr_pct.to_numpy(),
        "R4_RSI낮은순": -d.rsi14.to_numpy(),
    }
    return T, M, E, V, R


# ------------------------------------------------------------------ 고속 평가
def cohort_matrix(d: pd.DataFrame, ret_col: str):
    T, M, E, V, R = components(d)
    dates = np.sort(d.date.unique())
    did = np.searchsorted(dates, d.date.to_numpy())
    ret = d[ret_col].to_numpy("float64")
    orders = {}
    for rk, key in R.items():                                      # 날짜 오름차순, 키 내림차순
        orders[rk] = np.lexsort((-np.nan_to_num(key, nan=-1e9), did))
    names, rows, counts = [], [], []
    for (tn, tm), (mn, mm), (en, em), (vn, vm) in itertools.product(T.items(), M.items(), E.items(), V.items()):
        mask = np.asarray(tm) & np.asarray(mm) & np.asarray(em) & np.asarray(vm)
        if mask.sum() < 500:
            continue
        for rk, order in orders.items():
            sel = order[mask[order]]
            dd = did[sel]
            first = np.r_[0, np.flatnonzero(np.diff(dd)) + 1] if len(dd) else np.array([], int)
            starts = np.repeat(first, np.diff(np.r_[first, len(dd)]))
            keep = (np.arange(len(dd)) - starts) < K
            s = np.bincount(dd[keep], weights=ret[sel][keep], minlength=len(dates))
            c = np.bincount(dd[keep], minlength=len(dates))
            names.append(" | ".join([tn, mn, en, vn, rk]))
            rows.append(s / K)                                     # 빈 슬롯 = 현금(0%)
            counts.append(c)
    return names, np.array(rows), np.array(counts), dates


def perf(r: np.ndarray, dts: np.ndarray) -> dict:
    if len(r) < 2:
        return {"CAGR": np.nan, "MDD": np.nan, "Sharpe": np.nan}
    eq = np.cumprod(1 + r)
    yrs = (dts[-1] - dts[0]) / np.timedelta64(365, "D") + (dts[1] - dts[0]) / np.timedelta64(365, "D")
    per_year = len(r) / yrs
    sd = r.std()
    return {"CAGR": eq[-1] ** (1 / yrs) - 1, "MDD": (eq / np.maximum.accumulate(eq) - 1).min(),
            "Sharpe": r.mean() / sd * np.sqrt(per_year) if sd > 0 else np.nan}


def nested_select(R: np.ndarray, C: np.ndarray, dates: np.ndarray, step: int, phase: int, top_n: int = 1):
    """연도별: 그 이전 리밸런싱 수익만으로 샤프 상위 규칙 선택 → 해당 연도 적용. 반환: OOS 수익, 선택 기록."""
    idx = np.arange(phase, len(dates), step)
    dts = dates[idx]
    Rp, Cp = R[:, idx], C[:, idx]
    out_r, out_d, picks = [], [], {}
    for y in TEST_YEARS:
        cut = np.datetime64(f"{y}-01-01") - np.timedelta64(30, "D")
        tr = dts < cut
        te = (dts >= np.datetime64(f"{y}-01-01")) & (dts < np.datetime64(f"{y+1}-01-01"))
        if tr.sum() < 20 or te.sum() == 0:
            continue
        mu = Rp[:, tr].mean(1)
        sd = Rp[:, tr].std(1)
        sh = np.where((sd > 0) & (Cp[:, tr].mean(1) >= MIN_AVG_PICKS), mu / sd, -np.inf)
        best = np.argsort(-sh)[:top_n]
        out_r.append(Rp[best][:, te].mean(0))
        out_d.append(dts[te])
        picks[y] = best.tolist()
    return np.concatenate(out_r), np.concatenate(out_d), picks


# ------------------------------------------------------------------ 지수 타이밍
def index_rules(k: pd.DataFrame) -> dict[str, pd.Series]:
    c = k["close"]
    rules = {"KOSPI 보유(항상)": pd.Series(1.0, index=c.index)}
    for n in (20, 50, 60, 100, 120, 150, 200):
        ma = c.rolling(n).mean()
        for b in (0.0, 0.01, 0.02):
            on = pd.Series(np.nan, index=c.index)
            on[c > ma * (1 + b)] = 1.0
            on[c < ma * (1 - b)] = 0.0
            rules[f"종가>MA{n} (버퍼{b:.0%})"] = on.ffill().fillna(0.0)
    for s, l in ((5, 20), (10, 50), (20, 60), (20, 120), (50, 200)):
        rules[f"MA{s}>MA{l} 골든크로스 구간"] = (c.rolling(s).mean() > c.rolling(l).mean()).astype(float)
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rsi = 100 - 100 / (1 + up / dn)
    rules["RSI14>50"] = (rsi > 50).astype(float)
    rules["종가>MA200 & RSI14>45"] = ((c > c.rolling(200).mean()) & (rsi > 45)).astype(float)
    ma20, sd20 = c.rolling(20).mean(), c.rolling(20).std()
    rules["BB 중심선 위"] = (c > ma20).astype(float)
    # 평균회귀형: 볼린저 하단 이탈 시 매수 → 상단 도달 시 매도
    on = pd.Series(np.nan, index=c.index)
    on[c < ma20 - 2 * sd20] = 1.0
    on[c > ma20 + 2 * sd20] = 0.0
    rules["BB 하단매수-상단매도"] = on.ffill().fillna(1.0)
    return rules


def timed_daily(k: pd.DataFrame, sig: pd.Series) -> pd.Series:
    """신호는 당일 종가에 확인 → 다음 날부터 반영. 전환 시 비용."""
    pos = sig.shift(1).fillna(0.0)
    r = k["close"].pct_change().fillna(0.0)
    return pos * r - pos.diff().abs().fillna(0.0) * ETF_COST / 2


def nested_index(k: pd.DataFrame, rules: dict) -> tuple[pd.Series, pd.Series, dict]:
    """연도별: 그 이전(2002~) 일별 성과 샤프 최고 규칙을 그 해 적용. 반환: OOS 일별 수익, OOS 포지션, 선택."""
    daily = {n: timed_daily(k, s) for n, s in rules.items()}
    D = pd.DataFrame(daily)
    S = pd.DataFrame({n: s.shift(1).fillna(0.0) for n, s in rules.items()})
    out, pos, picks = [], [], {}
    for y in TEST_YEARS:
        tr = D[(D.index >= "2002-01-01") & (D.index < f"{y}-01-01")]
        sh = tr.mean() / tr.std() * np.sqrt(252)
        best = sh.idxmax()
        te = (D.index >= f"{y}-01-01") & (D.index < f"{y+1}-01-01")
        out.append(D.loc[te, best])
        pos.append(S.loc[te, best])
        picks[y] = best
    return pd.concat(out), pd.concat(pos), picks


def period_returns(daily: pd.Series, starts: np.ndarray, hold: int) -> np.ndarray:
    """리밸런싱일 t의 종가 → hold 거래일 후 종가까지 누적 수익."""
    eq = (1 + daily).cumprod()
    pos = eq.index.searchsorted(pd.DatetimeIndex(starts))
    out = []
    for p in pos:
        q = min(p + hold, len(eq) - 1)
        out.append(eq.iloc[q] / eq.iloc[p] - 1 if p < len(eq) else 0.0)
    return np.array(out)


def P(x):
    return f"{x:+.1%}" if isinstance(x, (float, np.floating)) and pd.notna(x) else x


# ------------------------------------------------------------------ main
def main():
    t0 = time.time()
    k = pd.read_parquet(config.DATA_DIR / "kospi_long.parquet")
    irules = index_rules(k)
    i_oos, i_pos, i_picks = nested_index(k, irules)
    bh = k["close"].pct_change().fillna(0.0)
    md = ["# P2-d 규칙 탐색 리포트", "",
          "- 모든 '선택'은 해당 연도 이전 데이터만 사용(중첩 walk-forward). 검증 2019~2026, 10종목, 비용 반영.",
          f"- 규칙 수: 종목 규칙 = 추세5 × 모멘텀4 × 진입8 × 거래량3 × 정렬4 (표본 부족 조합 제외), 지수 규칙 {len(irules)}개", ""]

    # ---- 1) 지수 타이밍 단독 (일별)
    rows = []
    span = (i_oos.index >= "2019-01-01")
    for name, r in [("KOSPI 보유(항상)", bh[bh.index >= "2019-01-01"]), ("지수 타이밍 (매년 과거 최고 규칙)", i_oos[span])]:
        eq = (1 + r).cumprod()
        yrs = (eq.index[-1] - eq.index[0]).days / 365
        rows.append({"전략": name, "CAGR": eq.iloc[-1] ** (1 / yrs) - 1, "MDD": (eq / eq.cummax() - 1).min(),
                     "Sharpe": r.mean() / r.std() * np.sqrt(252), "평균 투자비중": i_pos[span].mean() if "타이밍" in name else 1.0})
    # 전 기간(2019~) 사후 최고 지수 규칙 (참고)
    allD = pd.DataFrame({n: timed_daily(k, s) for n, s in irules.items()})
    a = allD[allD.index >= "2019-01-01"]
    best_is = (a.mean() / a.std()).idxmax()
    eq = (1 + a[best_is]).cumprod()
    rows.append({"전략": f"(사후 최고·낙관) {best_is}", "CAGR": eq.iloc[-1] ** (365 / (eq.index[-1] - eq.index[0]).days) - 1,
                 "MDD": (eq / eq.cummax() - 1).min(), "Sharpe": a[best_is].mean() / a[best_is].std() * np.sqrt(252), "평균 투자비중": np.nan})
    md += ["## 1. KOSPI 타이밍 (지수 ETF 보유/현금)", "", pd.DataFrame(rows).map(P).to_markdown(index=False), "",
           "연도별 선택 규칙: " + ", ".join(f"{y}: {v}" for y, v in i_picks.items()), ""]
    print(f"지수 타이밍 완료 {time.time()-t0:.0f}초", flush=True)

    # ---- 2) 종목 규칙 + 결합
    res, yearly, chosen = [], {}, {}
    for uname, mc in UNIVERSE_MCAP.items():
        d = prep(mc)
        for hold, col, step in ((20, H20, 4), (10, HOLD, 2)):
            names, R, C, dates = cohort_matrix(d, col)
            print(f"{uname} {hold}일: 규칙 {len(names)}개 평가 {time.time()-t0:.0f}초", flush=True)
            for top_n in (1, 5):
                agg = {k_: [] for k_ in ("stock", "gate", "mix", "kospi")}
                for ph in range(step):
                    r, dts, picks = nested_select(R, C, dates, step, ph, top_n)
                    kp = period_returns(bh, dts, hold)                      # KOSPI 같은 기간
                    ip = period_returns(i_oos.reindex(bh.index).fillna(0.0) if True else None, dts, hold)
                    on = i_pos.reindex(pd.DatetimeIndex(dts), method="ffill").fillna(1.0).to_numpy()
                    variants = {"stock": r, "gate": r * (on > 0.5), "mix": 0.5 * r + 0.5 * ip, "kospi": kp}
                    for v, x in variants.items():
                        agg[v].append(perf(x, dts))
                    if ph == 0:
                        yearly[f"{uname}|{hold}일|top{top_n}|종목"] = pd.Series(r, index=dts)
                        yearly[f"{uname}|{hold}일|top{top_n}|게이팅"] = pd.Series(r * (on > 0.5), index=dts)
                        yearly[f"{uname}|{hold}일|top{top_n}|50:50"] = pd.Series(0.5 * r + 0.5 * ip, index=dts)
                        chosen[f"{uname}|{hold}일|top{top_n}"] = {y: [names[i] for i in v] for y, v in picks.items()}
                lab = {"stock": "종목규칙만", "gate": "종목규칙 + 지수타이밍 OFF면 현금", "mix": "50% 지수타이밍 + 50% 종목규칙", "kospi": "KOSPI 보유"}
                for v, lst in agg.items():
                    if v == "kospi" and top_n == 5:
                        continue
                    res.append({"유니버스": uname, "보유": f"{hold}일", "규칙 선택": f"상위{top_n}개 평균", "구성": lab[v],
                                "CAGR 평균": np.mean([x["CAGR"] for x in lst]), "CAGR 최저": np.min([x["CAGR"] for x in lst]),
                                "MDD 평균": np.mean([x["MDD"] for x in lst]), "Sharpe 평균": np.mean([x["Sharpe"] for x in lst])})
            # 사후 최고 종목 규칙 (낙관적 상한, 2019~ 전체에서 고름)
            idx = np.arange(0, len(dates), step)
            m = dates[idx] >= np.datetime64("2019-01-01")
            Rp = R[:, idx][:, m]
            ok = C[:, idx][:, m].mean(1) >= MIN_AVG_PICKS
            sh = np.where(ok, Rp.mean(1) / Rp.std(1), -np.inf)
            b = int(np.argmax(sh))
            pf = perf(Rp[b], dates[idx][m])
            res.append({"유니버스": uname, "보유": f"{hold}일", "규칙 선택": "(사후 최고·낙관)", "구성": names[b],
                        "CAGR 평균": pf["CAGR"], "CAGR 최저": np.nan, "MDD 평균": pf["MDD"], "Sharpe 평균": pf["Sharpe"]})
    t = pd.DataFrame(res)
    md += ["## 2. 종목 규칙 + 결합 (중첩 walk-forward OOS, 위상 평균)", "",
           "'(사후 최고·낙관)'은 2019~2026 전체를 보고 고른 규칙 = 실제로는 미리 알 수 없는 상한선(과적합 정도 비교용)", "",
           t.map(P).to_markdown(index=False), ""]
    yt = pd.DataFrame({k_: (1 + v).groupby(pd.DatetimeIndex(v.index).year).prod() - 1 for k_, v in yearly.items()}).T
    ky = (1 + bh).groupby(bh.index.year).prod() - 1
    yt.loc["KOSPI"] = ky.reindex(yt.columns)
    md += ["## 3. 연도별 (위상 0)", "", yt.map(P).to_markdown(), ""]
    md += ["## 4. 연도별로 선택된 종목 규칙 (상위1, 위상 0)", ""]
    for key, v in chosen.items():
        if key.endswith("top1"):
            md.append(f"**{key}**")
            md += [f"- {y}: {r_[0]}" for y, r_ in v.items()]
            md.append("")
    (config.REPORT_DIR / "p2d_chosen_rules.json").write_text(json.dumps(chosen, ensure_ascii=False, indent=1), encoding="utf-8")
    path = config.REPORT_DIR / "p2d_rule_search.md"
    path.write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print(f"저장: {path} ({time.time()-t0:.0f}초)")


if __name__ == "__main__":
    main()
