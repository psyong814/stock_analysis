"""유니버스 필터 (research.md §3-1). 모든 조건은 해당 날짜까지의 정보만 사용(point-in-time)."""
from __future__ import annotations

import pandas as pd

import config


def add_universe_flags(panel: pd.DataFrame, rules: dict | None = None) -> pd.DataFrame:
    """panel(code, date 정렬)에 value_20d, age, zero_vol_20d, in_universe 열을 추가해 반환."""
    r = {**config.UNIVERSE, **(rules or {})}
    g = panel.groupby("code", observed=True, sort=False)

    panel["value_20d"] = g["value"].transform(
        lambda s: s.rolling(20, min_periods=20).mean()).astype("float32")
    panel["zero_vol_20d"] = (panel["volume"] == 0).groupby(panel["code"], observed=True).transform(
        lambda s: s.rolling(20, min_periods=1).sum()).astype("int16")
    panel["age"] = g.cumcount().astype("int32")

    # 비정상 점프: 일간 ±30% 가격제한폭을 넘는 변동 = 미조정 감자/병합, 거래재개 첫날 등 데이터 왜곡.
    # 최근 N일 안에 있으면 차트 모양·수익률이 오염되므로 제외.
    ret = g["close"].pct_change()
    jump = (ret.abs() > r["max_daily_move"]).astype("int8")
    panel["jump_recent"] = jump.groupby(panel["code"], observed=True).transform(
        lambda s: s.rolling(r["jump_lookback"], min_periods=1).sum()).astype("int16")

    panel["in_universe"] = (
        (panel["value_20d"] >= r["min_value_20d"])
        & (panel["mcap"] >= r["min_mcap"])
        & (panel["close"] >= r["min_price"])
        & (panel["age"] >= r["min_age_days"])
        & (panel["zero_vol_20d"] <= r["max_zero_volume_20d"])
        & (panel["jump_recent"] == 0)
    )
    return panel


def universe_summary(panel: pd.DataFrame) -> pd.DataFrame:
    """연도별 유니버스 종목 수(일평균)와 시장 구성."""
    u = panel[panel["in_universe"]]
    daily = u.groupby(["date", "market"], observed=True).size().unstack(fill_value=0)
    return daily.groupby(daily.index.year).mean().round(0).astype(int)
