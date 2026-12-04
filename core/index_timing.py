"""KOSPI 추세 타이밍 전략 (P2-d 결론, research.md §7-I).

규칙 후보(이동평균·버퍼·크로스·RSI·볼린저·절대모멘텀) 중 '작년 말까지의 데이터로 샤프가 가장 높았던 규칙'을
그 해에 적용한다(매년 1월 재선택). 신호는 종가 확인 후 다음 거래일 반영.
  - 1배 모드(기본): KOSPI200 추종 ETF ↔ 현금(MMF/CMA)
  - 2배 모드(선택): KOSPI200 레버리지 ETF ↔ 현금  ※ 낙폭 매우 큼, 레버리지 ETF 거래 요건 확인 필요
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config

KOSPI_PATH = config.DATA_DIR / "kospi_long.parquet"
CASH_RATE = 0.025
ETF_COST = 0.001
FEE = {1: 0.0015, 2: 0.0064}
SELECT_FROM = "2001-01-01"


def update_kospi() -> pd.Series:
    """KOSPI 일별 종가 갱신 (요청 1회)."""
    import FinanceDataReader as fdr
    k = fdr.DataReader("KS11", "2000-01-01").rename(columns=str.lower)[["open", "high", "low", "close"]]
    k.index = pd.to_datetime(k.index).tz_localize(None)
    try:                                                       # FDR 지수는 하루 늦을 때가 있어 최근 30일은 네이버로 보완
        from core.data_loader import naver_daily
        nv = naver_daily("KOSPI", 30)[["open", "high", "low", "close"]]
        k = pd.concat([k[~k.index.isin(nv.index)], nv]).sort_index()
    except Exception:  # noqa: BLE001
        pass
    k.index.name = "date"
    k.to_parquet(KOSPI_PATH)
    return k["close"]


def load_kospi() -> pd.Series:
    return pd.read_parquet(KOSPI_PATH)["close"]


def _ma_rule(c, n, b):
    ma = c.rolling(n).mean()
    on = pd.Series(np.nan, index=c.index)
    on[c > ma * (1 + b)] = 1.0
    on[c < ma * (1 - b)] = 0.0
    return on.ffill().fillna(0.0)


def rules(c: pd.Series) -> dict[str, pd.Series]:
    out = {}
    for n in (20, 50, 60, 100, 120, 150, 200, 250):
        for b in (0.0, 0.01, 0.02, 0.03):
            out[f"종가>MA{n}(버퍼{b:.0%})"] = _ma_rule(c, n, b)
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
    return out


def daily_returns(c: pd.Series, sig: pd.Series, lev: int) -> pd.Series:
    r = c.pct_change().fillna(0.0)
    pos = sig.shift(1).fillna(0.0)
    return pos * (lev * r - FEE[lev] / 252) + (1 - pos) * CASH_RATE / 252 - pos.diff().abs().fillna(0.0) * ETF_COST / 2


def select_rule(c: pd.Series, year: int, lev: int = 1) -> tuple[str, pd.Series]:
    """year 에 적용할 규칙: year 이전 데이터만으로 샤프 최고. 반환: (규칙명, 규칙별 샤프)."""
    R = rules(c)
    tr = {n: daily_returns(c, s, lev) for n, s in R.items()}
    D = pd.DataFrame(tr)
    D = D[(D.index >= SELECT_FROM) & (D.index < f"{year}-01-01")]
    sh = ((D.mean() - CASH_RATE / 252) / D.std() * np.sqrt(252)).sort_values(ascending=False)
    return sh.index[0], sh


def current_signal(c: pd.Series, lev: int = 1) -> dict:
    """오늘(마지막 종가) 기준 상태. 다음 거래일 행동 = target."""
    today = c.index[-1]
    rule, sh = select_rule(c, today.year, lev)
    sig = rules(c)[rule]
    state = int(sig.iloc[-1])
    prev = int(sig.iloc[-2])
    info = {"date": today.date(), "close": float(c.iloc[-1]), "rule": rule, "rule_sharpe": float(sh.iloc[0]),
            "runner_up": list(sh.index[1:4]), "state": "ON(보유)" if state else "OFF(현금)",
            "changed_today": state != prev, "lev": lev}
    if rule.startswith("종가>MA"):
        n = int(rule.split("MA")[1].split("(")[0])
        b = float(rule.split("버퍼")[1].rstrip("%)")) / 100
        ma = float(c.rolling(n).mean().iloc[-1])
        info.update({"ma": ma, "buy_above": ma * (1 + b), "sell_below": ma * (1 - b),
                     "distance_to_switch": (ma * (1 + b) / c.iloc[-1] - 1) if not state else (ma * (1 - b) / c.iloc[-1] - 1)})
    # 최근 전환 이력
    ch = sig.diff().fillna(0)
    info["last_switches"] = [(d.date(), "ON" if v > 0 else "OFF") for d, v in ch[ch != 0].tail(5).items()]
    return info
