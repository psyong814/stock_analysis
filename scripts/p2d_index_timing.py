"""P2-d-2: KOSPI 추세 타이밍 장기 검증 (2005~2026 OOS, 중첩 walk-forward).

- 규칙: 종가>MA(n) (n=20~250, 버퍼 0~3%), 골든크로스 구간, RSI, 볼린저, 듀얼 모멘텀(12개월 수익>0)
- 자산: 1배(KOSPI 추종 ETF) / 2배(레버리지 ETF, 일간 2배 + 보수) / OFF 구간은 현금(연 금리)
- 매년 그 이전(2001~) 데이터만으로 샤프 최고 규칙 선택 → 그 해 적용 (선택 자체의 운을 배제)
- 신호: 당일 종가 확인 → 다음 거래일부터 반영, 전환 시 비용
  .venv\\Scripts\\python.exe -m scripts.p2d_index_timing
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config

CASH_RATE = 0.025          # OFF 구간 현금(MMF/CMA) 연 수익률 가정
ETF_COST = 0.001           # 전환 1회 왕복(매수+매도) 비용: 수수료+호가 (ETF는 거래세 없음)
FEE = {1: 0.0015, 2: 0.0064}   # 연 총보수 가정 (1배 ~0.15%, 2배 레버리지 ~0.64%)
TEST_START = 2005


def rules(c: pd.Series) -> dict[str, pd.Series]:
    out = {}
    for n in (20, 50, 60, 100, 120, 150, 200, 250):
        ma = c.rolling(n).mean()
        for b in (0.0, 0.01, 0.02, 0.03):
            on = pd.Series(np.nan, index=c.index)
            on[c > ma * (1 + b)] = 1.0
            on[c < ma * (1 - b)] = 0.0
            out[f"종가>MA{n}(버퍼{b:.0%})"] = on.ffill().fillna(0.0)
    for s, l in ((5, 20), (10, 50), (20, 60), (20, 120), (50, 200)):
        out[f"MA{s}>MA{l}"] = (c.rolling(s).mean() > c.rolling(l).mean()).astype(float)
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rsi = 100 - 100 / (1 + up / dn)
    out["RSI14>50"] = (rsi > 50).astype(float)
    out["12개월 수익>0 (절대모멘텀)"] = (c / c.shift(250) - 1 > 0).astype(float)
    out["MA200위 & 12개월수익>0"] = ((c > c.rolling(200).mean()) & (c / c.shift(250) > 1)).astype(float)
    ma20, sd20 = c.rolling(20).mean(), c.rolling(20).std()
    on = pd.Series(np.nan, index=c.index)
    on[c < ma20 - 2 * sd20] = 1.0
    on[c > ma20 + 2 * sd20] = 0.0
    out["BB 하단매수-상단매도"] = on.ffill().fillna(1.0)
    out["항상 보유"] = pd.Series(1.0, index=c.index)
    return out


def daily_returns(c: pd.Series, sig: pd.Series, lev: int) -> pd.Series:
    r = c.pct_change().fillna(0.0)
    pos = sig.shift(1).fillna(0.0)                                  # 다음 날부터 반영
    asset = lev * r - FEE[lev] / 252
    cash = CASH_RATE / 252
    return pos * asset + (1 - pos) * cash - pos.diff().abs().fillna(0.0) * ETF_COST / 2


def stats(r: pd.Series) -> dict:
    eq = (1 + r).cumprod()
    yrs = (r.index[-1] - r.index[0]).days / 365.25
    yr = (1 + r).groupby(r.index.year).prod() - 1
    return {"CAGR": eq.iloc[-1] ** (1 / yrs) - 1, "MDD": (eq / eq.cummax() - 1).min(),
            "Sharpe": (r.mean() - CASH_RATE / 252) / r.std() * np.sqrt(252),
            "최악 연도": yr.min(), "플러스 연도": f"{(yr > 0).sum()}/{len(yr)}"}


def nested(D: pd.DataFrame, S: pd.DataFrame, years: list[int], candidates: list[str]):
    out, pos, picks = [], [], {}
    for y in years:
        tr = D[(D.index >= "2001-01-01") & (D.index < f"{y}-01-01")][candidates]
        sh = (tr.mean() - CASH_RATE / 252) / tr.std()
        best = sh.idxmax()
        te = (D.index >= f"{y}-01-01") & (D.index < f"{y+1}-01-01")
        out.append(D.loc[te, best])
        pos.append(S.loc[te, best])
        picks[y] = best
    return pd.concat(out), pd.concat(pos), picks


def P(x):
    return f"{x:+.1%}" if isinstance(x, (float, np.floating)) and pd.notna(x) else x


def main():
    k = pd.read_parquet(config.DATA_DIR / "kospi_long.parquet")
    c = k["close"]
    R = rules(c)
    years = list(range(TEST_START, 2027))
    md = ["# P2-d-2: KOSPI 추세 타이밍 장기 검증", "",
          f"- OOS {TEST_START}~2026 (22년), 매년 그 이전 데이터만으로 규칙 선택 (샤프 기준)",
          f"- 현금 금리 연 {CASH_RATE:.1%}, 전환 비용 {ETF_COST:.1%}/왕복, 보수 1배 {FEE[1]:.2%}·2배 {FEE[2]:.2%}/년, 2배는 일간 2배 복리(변동성 손실 포함)",
          f"- 규칙 {len(R)}개", ""]
    rows, yearly, all_picks = [], {}, {}
    for lev in (1, 2):
        D = pd.DataFrame({n: daily_returns(c, s, lev) for n, s in R.items()})
        S = pd.DataFrame({n: s.shift(1).fillna(0.0) for n, s in R.items()})
        timing = [n for n in R if n != "항상 보유"]
        oos, pos, picks = nested(D, S, years, timing)
        bh = D["항상 보유"][D.index >= f"{TEST_START}-01-01"]
        for period, start in (("2005~2026", f"{TEST_START}-01-01"), ("2019~2026", "2019-01-01")):
            for name, r in ((f"{lev}배 항상 보유", bh), (f"{lev}배 + 추세 타이밍(매년 선택)", oos)):
                rr = r[r.index >= start]
                pp = pos[pos.index >= start].mean() if "타이밍" in name else 1.0
                rows.append({"기간": period, "전략": name, **stats(rr), "평균 투자비중": pp})
        # 고정 규칙(선택 없이 미리 정한 대표 규칙) — 선택 과정의 운을 완전히 배제한 기준
        for fixed in ("종가>MA120(버퍼1%)", "종가>MA200(버퍼0%)"):
            rr = D[fixed][D.index >= f"{TEST_START}-01-01"]
            rows.append({"기간": "2005~2026", "전략": f"{lev}배 + 고정 {fixed}", **stats(rr),
                         "평균 투자비중": S[fixed][S.index >= f"{TEST_START}-01-01"].mean()})
        yearly[f"{lev}배 보유"] = (1 + bh).groupby(bh.index.year).prod() - 1
        yearly[f"{lev}배 타이밍"] = (1 + oos).groupby(oos.index.year).prod() - 1
        all_picks[lev] = picks
    t = pd.DataFrame(rows)
    md += ["## 결과", "", t.map(P).to_markdown(index=False), "",
           "## 연도별", "", pd.DataFrame(yearly).map(P).to_markdown(), "",
           "## 연도별 선택 규칙 (1배)", "", ", ".join(f"{y}: {v}" for y, v in all_picks[1].items()), ""]
    path = config.REPORT_DIR / "p2d_index_timing.md"
    path.write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
