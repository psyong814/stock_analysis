"""사후 결과 라벨 (P1). 진입 = 신호일(t) 다음날 시가. 학습·통계 전용이며 신호 계산에는 쓰지 않는다.

- ret{h}: t+h일 종가 / 진입가 − 1 (h = 5, 10, 20)
- 트리플 배리어(10일): 목표 +2×ATR, 손절 −1.5×ATR, 먼저 닿는 쪽. 같은 날 둘 다 닿으면 손절(보수적).
  갭으로 배리어를 넘어 시작하면 그날 시가로 체결.
- mfe10 / mae10: 보유 10일 중 최대 유리/불리 폭
- 상장폐지로 창이 잘리면 마지막 종가로 청산(생존편향 방지). 패널 끝(아직 미래)이면 NaN.
- 미래 창 안에 ±31% 초과 점프(데이터 왜곡)가 있으면 NaN.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

import config


def _fwd(a: np.ndarray, H: int) -> np.ndarray:
    """row t → a[t+1 .. t+H] (부족분 NaN)."""
    pad = np.concatenate([a[1:], np.full(H, np.nan)])
    return np.lib.stride_tricks.sliding_window_view(pad, H)[: len(a)]


def _ffill_rows(m: np.ndarray) -> np.ndarray:
    m = m.copy()
    for j in range(1, m.shape[1]):
        nan = np.isnan(m[:, j])
        m[nan, j] = m[nan, j - 1]
    return m


def stock_labels(d: pd.DataFrame, atr_s: pd.Series, delisted: bool) -> pd.DataFrame:
    cfg = config.LABEL
    H = max(cfg["horizons"])
    o = d["open"].to_numpy("float64")
    h = d["high"].to_numpy("float64")
    l = d["low"].to_numpy("float64")
    c = d["close"].to_numpy("float64")
    N = len(c)

    Ow, Hw, Lw, Cw = _fwd(o, H), _fwd(h, H), _fwd(l, H), _fwd(c, H)
    entry = Ow[:, 0]
    entry = np.where(entry > 0, entry, np.nan)

    # 상폐 종목은 잘린 창을 마지막 종가로 채움 (보유 중 상폐 = 마지막 가격에 청산)
    Cf = _ffill_rows(Cw) if delisted else Cw

    # 미래 창 데이터 왜곡(점프) 체크: t+1..t+H 일간 종가 변동
    jr = np.abs(np.concatenate([[np.nan], c[1:] / c[:-1] - 1]))
    jump_fwd = np.nanmax(np.where(np.isnan(_fwd(jr, H)), 0, _fwd(jr, H)), axis=1) > config.UNIVERSE["max_daily_move"]

    out = pd.DataFrame(index=d.index)
    for hz in cfg["horizons"]:
        out[f"ret{hz}"] = Cf[:, hz - 1] / entry - 1

    # 트리플 배리어
    T = cfg["tb_horizon"]
    atrp = (atr_s.to_numpy("float64") / c)
    up = entry * (1 + cfg["tb_up_atr"] * atrp)
    dn = entry * (1 - cfg["tb_dn_atr"] * atrp)
    Hb, Lb, Ob = Hw[:, :T], Lw[:, :T], Ow[:, :T]
    with np.errstate(invalid="ignore"):
        hit_up = Hb >= up[:, None]
        hit_dn = Lb <= dn[:, None]
    BIG = 10_000
    f_up = np.where(hit_up.any(1), hit_up.argmax(1), BIG)
    f_dn = np.where(hit_dn.any(1), hit_dn.argmax(1), BIG)
    rows = np.arange(N)
    is_dn = (f_dn <= f_up) & (f_dn < BIG)
    is_up = (f_up < f_dn) & (f_up < BIG)
    o_up = Ob[rows, np.minimum(f_up, T - 1)]
    o_dn = Ob[rows, np.minimum(f_dn, T - 1)]
    px_up = np.where(o_up >= up, o_up, up)          # 갭 상승 시 시가(더 유리)
    px_dn = np.where(o_dn <= dn, o_dn, dn)          # 갭 하락 시 시가(더 불리)
    px_to = Cf[:, T - 1]
    exit_px = np.where(is_up, px_up, np.where(is_dn, px_dn, px_to))
    out["tb_outcome"] = np.where(is_up, 1, np.where(is_dn, -1, 0)).astype("float32")
    out["tb_ret"] = exit_px / entry - 1
    out["tb_days"] = np.where(is_up, f_up + 1, np.where(is_dn, f_dn + 1, T)).astype("float32")
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # 창 전체 NaN(데이터 끝) → NaN 결과가 정상
        out["mfe10"] = np.nanmax(Hb, axis=1) / entry - 1
        out["mae10"] = np.nanmin(Lb, axis=1) / entry - 1

    # 무효 처리: 진입 불가, 미완성 창(상장 중), 점프
    incomplete = np.isnan(Cw[:, H - 1]) & (not delisted)
    invalid = np.isnan(entry) | np.isnan(atrp) | incomplete | jump_fwd
    out.loc[invalid] = np.nan
    if delisted:
        out["truncated"] = np.isnan(Cw[:, T - 1]) & ~invalid
    else:
        out["truncated"] = False
    return out


# ------------------------------------------------------------------ P2: 청산 규칙 그리드
# (보유일 T, 손절 ATR 배수 또는 None, 목표 ATR 배수 또는 None)
EXIT_VARIANTS = [(T, s, t) for T in (5, 10, 20) for s in (None, 2.0, 3.0) for t in (None, 3.0)]


def exit_name(T, s, t) -> str:
    return f"x_T{T}_s{s if s else 0}_t{t if t else 0}"


def exit_grid(d: pd.DataFrame, atr_s: pd.Series, delisted: bool) -> pd.DataFrame:
    """청산 규칙 변형별 수익률(비용 전). 같은 날 손절·목표 동시 도달 시 손절 우선, 갭은 시가 체결."""
    H = 20
    o, h, l, c = (d[k].to_numpy("float64") for k in ("open", "high", "low", "close"))
    N = len(c)
    Ow, Hw, Lw, Cw = _fwd(o, H), _fwd(h, H), _fwd(l, H), _fwd(c, H)
    entry = np.where(Ow[:, 0] > 0, Ow[:, 0], np.nan)
    Cf = _ffill_rows(Cw) if delisted else Cw
    atrp = atr_s.to_numpy("float64") / c
    jr = np.abs(np.concatenate([[np.nan], c[1:] / c[:-1] - 1]))
    jf = _fwd(jr, H)
    jump_fwd = np.where(np.isnan(jf), 0, jf).max(axis=1) > config.UNIVERSE["max_daily_move"]
    incomplete = np.isnan(Cw[:, H - 1]) & (not delisted)
    invalid = np.isnan(entry) | np.isnan(atrp) | incomplete | jump_fwd
    rows = np.arange(N)
    BIG = 10_000

    out = {}
    for T, s, t in EXIT_VARIANTS:
        Hb, Lb, Ob = Hw[:, :T], Lw[:, :T], Ow[:, :T]
        up = entry * (1 + t * atrp) if t else np.full(N, np.inf)
        dn = entry * (1 - s * atrp) if s else np.full(N, -np.inf)
        with np.errstate(invalid="ignore"):
            hit_up, hit_dn = Hb >= up[:, None], Lb <= dn[:, None]
        f_up = np.where(hit_up.any(1), hit_up.argmax(1), BIG)
        f_dn = np.where(hit_dn.any(1), hit_dn.argmax(1), BIG)
        is_dn = (f_dn <= f_up) & (f_dn < BIG)
        is_up = (f_up < f_dn) & (f_up < BIG)
        o_up = Ob[rows, np.minimum(f_up, T - 1)]
        o_dn = Ob[rows, np.minimum(f_dn, T - 1)]
        px = np.where(is_up, np.where(o_up >= up, o_up, up),
                      np.where(is_dn, np.where(o_dn <= dn, o_dn, dn), Cf[:, T - 1]))
        r = px / entry - 1
        r[invalid] = np.nan
        out[exit_name(T, s, t)] = r.astype("float32")
    return pd.DataFrame(out, index=d.index)
