"""윈도우 특성 생성 (P1). 모든 특성은 기준일 t 종가까지의 정보만 사용한다(룩어헤드 없음).

- FEATURES: 클러스터링 입력 (가격·추세·변동성·거래량·상대강도, 약 30개)
- 형태(shape) 벡터: 최근 120일 로그종가를 z-정규화 후 3일 평균 → 40포인트 (P2/P5 형태 클러스터링용)
- 시장 맥락(지수 200일선 등)은 클러스터링에 넣지 않고 조건부 통계(레짐)용 열로 보관
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config

FEATURES = [
    "r5", "r20", "r60", "r120", "r250",
    "vol20", "vol60", "vol_ratio", "atr_pct",
    "ma_dist_20", "ma_dist_60", "ma_dist_120", "ma_dist_200",
    "ma20_slope", "ma60_slope", "ma200_slope",
    "pos_250", "dd_250", "dd_60",
    "rsi14", "rsi2", "macd_hist", "bb_pctb", "bb_width",
    "vol_ratio_5_60", "value_ratio_20_120", "close_loc5",
    "rs_60", "rs_120",
]
INDEX_COLS = ["idx_r20", "idx_r60", "idx_r120", "idx_ma200_dist", "regime"]


def _rsi(c: pd.Series, n: int) -> pd.Series:
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + up / dn)


def atr(h: pd.Series, l: pd.Series, c: pd.Series, n: int = 14) -> pd.Series:
    prev = c.shift(1)
    tr = pd.concat([h - l, (h - prev).abs(), (l - prev).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def index_features(index_df: pd.DataFrame) -> pd.DataFrame:
    """지수별 날짜 단위 맥락 특성. index: (market, date)"""
    out = []
    for name, g in index_df.groupby("index"):
        g = g.sort_values("date").set_index("date")
        c = g["close"]
        lc = np.log(c)
        f = pd.DataFrame(index=g.index)
        f["idx_r20"] = lc - lc.shift(20)
        f["idx_r60"] = lc - lc.shift(60)
        f["idx_r120"] = lc - lc.shift(120)
        f["idx_ma200_dist"] = c / c.rolling(200).mean() - 1
        f["regime"] = np.where(f["idx_ma200_dist"].isna(), np.nan, (f["idx_ma200_dist"] > 0).astype(float))
        f["market"] = name
        out.append(f.reset_index())
    return pd.concat(out).set_index(["market", "date"]).sort_index()


def stock_features(d: pd.DataFrame, idx: pd.DataFrame | None) -> tuple[pd.DataFrame, pd.Series]:
    """종목 1개(날짜 정렬)의 전 구간 특성. 반환: (특성 DataFrame, ATR 시리즈)"""
    c = d["close"].astype("float64")
    h = d["high"].astype("float64")
    l = d["low"].astype("float64")
    v = d["volume"].astype("float64")
    val = d["value"].astype("float64")
    lc = np.log(c)
    lr = lc.diff()

    f = pd.DataFrame(index=d.index)
    for n in (5, 20, 60, 120, 250):
        f[f"r{n}"] = lc - lc.shift(n)
    f["vol20"] = lr.rolling(20).std()
    f["vol60"] = lr.rolling(60).std()
    f["vol_ratio"] = f["vol20"] / f["vol60"]
    a = atr(h, l, c)
    f["atr_pct"] = a / c

    mas = {n: c.rolling(n).mean() for n in (20, 60, 120, 200)}
    for n, ma in mas.items():
        f[f"ma_dist_{n}"] = c / ma - 1
    f["ma20_slope"] = mas[20] / mas[20].shift(5) - 1
    f["ma60_slope"] = mas[60] / mas[60].shift(20) - 1
    f["ma200_slope"] = mas[200] / mas[200].shift(20) - 1

    hi250, lo250 = h.rolling(250).max(), l.rolling(250).min()
    f["pos_250"] = (c - lo250) / (hi250 - lo250)
    f["dd_250"] = c / hi250 - 1
    f["dd_60"] = c / h.rolling(60).max() - 1

    f["rsi14"] = _rsi(c, 14)
    f["rsi2"] = _rsi(c, 2)
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    f["macd_hist"] = (macd - macd.ewm(span=9, adjust=False).mean()) / c
    sd20 = c.rolling(20).std()
    f["bb_pctb"] = (c - (mas[20] - 2 * sd20)) / (4 * sd20)
    f["bb_width"] = 4 * sd20 / mas[20]

    f["vol_ratio_5_60"] = v.rolling(5).mean() / v.rolling(60).mean()
    f["value_ratio_20_120"] = val.rolling(20).mean() / val.rolling(120).mean()
    rng = (h - l).replace(0, np.nan)
    f["close_loc5"] = ((c - l) / rng).rolling(5).mean()

    if idx is not None:
        f["rs_60"] = f["r60"] - idx["idx_r60"].to_numpy()
        f["rs_120"] = f["r120"] - idx["idx_r120"].to_numpy()
    else:
        f["rs_60"] = np.nan
        f["rs_120"] = np.nan

    f = f.replace([np.inf, -np.inf], np.nan)
    return f, a


def shape_vectors(close: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """rows(정수 위치)마다 최근 SHAPE_LEN일 로그종가 z-정규화 → SHAPE_POINTS 다운샘플."""
    L, P = config.SHAPE_LEN, config.SHAPE_POINTS
    lc = np.log(close.astype("float64"))
    out = np.full((len(rows), P), np.nan, dtype="float32")
    if len(lc) < L:
        return out
    win = np.lib.stride_tricks.sliding_window_view(lc, L)   # win[i] = lc[i:i+L]
    for j, t in enumerate(rows):
        if t < L - 1:
            continue
        w = win[t - L + 1]
        sd = w.std()
        if sd > 0:
            out[j] = ((w - w.mean()) / sd).reshape(P, L // P).mean(axis=1)
    return out
