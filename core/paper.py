"""가상 계좌 (모의 포트폴리오): 🎯 매수 대상을 매일 실제로 샀다면? (사용자 결정 2026-12-04, 12-05 A 하나로 단순화)

규칙 그대로 운영 (자금 제한 없음): 매수 대상이 나오면 전부 종목당 PER 원
  - 기록일 다음 거래일 시가 매수(정수 주) → 기록일 + 20거래일 종가 매도, 비용 반영
  - 손절·목표·분할매수 없음 (§7-M: 손절은 모든 변형에서 악화, 분할 계획은 미검증)
  - 이미 보유 중인 종목이 다시 대상이 되면 추가 매수하지 않음
비교: 같은 날 같은 금액으로 KOSPI 를 사서 같은 날 팔았다면 (지수는 매수일 시가 → 매도일/오늘 종가, 비용 없음)
입력은 성과 기록 스냅샷뿐 → 매일 갱신 때 다시 계산(data/tracking/paper.json).
"""
from __future__ import annotations

import json
import math
from datetime import datetime

import numpy as np
import pandas as pd

import config
from core import tracking

PATH = tracking.TRACK_DIR / "paper.json"
PER, HOLD = 1_000_000, 20
BUY_C = config.COST["commission"] + config.COST["slippage"]
SELL_C = config.COST["sell_tax"] + config.COST["commission"] + config.COST["slippage"]


def picks() -> pd.DataFrame:
    """스냅샷 → 날짜별 매수 대상 (asof, code, name, buy_rank, an8_pos)."""
    if not tracking.SNAP_PATH.exists():
        return pd.DataFrame()
    s = pd.read_parquet(tracking.SNAP_PATH)
    s["asof"] = pd.to_datetime(s["asof"])
    s["code"] = s["code"].astype(str)
    out = []
    for _, g in s.groupby("asof"):
        g = g.copy()
        g["pick"] = tracking.pick_flags(g)
        b = g[g.grade == "매수"].sort_values("rank_", ascending=False)
        b["buy_rank"] = np.arange(1, len(b) + 1)
        out.append(b[b.pick][["asof", "code", "name", "buy_rank", "an8_pos", "close"]])
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def run(panel: pd.DataFrame | None = None) -> dict:
    P = picks()
    if P.empty:
        return _save({"ready": False, "message": "아직 매수 대상 기록이 없습니다 (사례 기록은 2026-12-02부터)."})
    if panel is None:
        panel = tracking.load_panel(["date", "code", "open", "close"])
    cal = pd.Index(sorted(panel["date"].unique()))
    cal = cal[cal >= P["asof"].min()]
    panel = panel[panel["code"].astype(str).isin(set(P["code"]))].assign(code=lambda d: d["code"].astype(str))
    O = panel.pivot(index="date", columns="code", values="open").reindex(cal)
    C = panel.pivot(index="date", columns="code", values="close").reindex(cal).ffill()
    KO, KC = _kospi(cal)
    sig = {t: g.sort_values("buy_rank").to_dict("records") for t, g in P.groupby("asof")}

    pos, closed, skipped, curve, pending = {}, [], [], [], []
    realized = 0.0
    for i, t in enumerate(cal):
        for r in pending:                                     # 시가 매수
            code = r["code"]
            if code in pos:
                continue
            o = O.at[t, code] if code in O else np.nan
            qty = math.floor(PER / (o * (1 + BUY_C))) if o > 0 else 0
            if qty <= 0:
                skipped.append({"date": t, "code": code, "name": r["name"], "why": "시가 없음" if not o > 0 else "1주 가격이 종목당 금액 초과"})
                continue
            pos[code] = {"code": code, "name": r["name"], "signal": r["asof"], "rank": int(r["buy_rank"]),
                         "an8": None if pd.isna(r["an8_pos"]) else int(r["an8_pos"]), "buy_date": t, "buy": float(o), "qty": qty,
                         "cost": qty * o * (1 + BUY_C), "exit_i": cal.get_loc(r["asof"]) + HOLD, "k_buy": KO.get(t)}
        pending = sig.get(t, [])
        for code in [c for c, p in pos.items() if p["exit_i"] <= i]:   # 종가 매도
            p = pos.pop(code)
            px = float(C.at[t, code])
            proceeds = p["qty"] * px * (1 - SELL_C)
            realized += proceeds - p["cost"]
            closed.append({**p, "sell_date": t, "sell": px, "pnl": proceeds - p["cost"], "ret": proceeds / p["cost"] - 1,
                           "k_ret": _kret(p["k_buy"], KC.get(t))})
        unreal = sum(p["qty"] * float(C.at[t, c]) * (1 - SELL_C) - p["cost"] for c, p in pos.items())
        curve.append({"date": str(t.date()), "pnl": realized + unreal, "invested": sum(p["cost"] for p in pos.values())})

    last = cal[-1]
    k_last = KC.dropna().index[-1] if KC.notna().any() else None
    open_pos = []
    for c, p in pos.items():
        now = float(C.at[last, c])
        open_pos.append({**p, "last": now, "ret": now * p["qty"] * (1 - SELL_C) / p["cost"] - 1,
                         "pnl": now * p["qty"] * (1 - SELL_C) - p["cost"], "days_left": max(int(p["exit_i"] - (len(cal) - 1)), 0),
                         "k_ret": _kret(p["k_buy"], KC.get(k_last) if k_last is not None else None)})
    allp = closed + open_pos
    cost = sum(x["cost"] for x in allp)
    pnl = sum(x["pnl"] for x in allp)
    k_ok = [x for x in allp if x["k_ret"] is not None]
    k_pnl = sum(x["cost"] * x["k_ret"] for x in k_ok)
    out = {"ready": True, "start": str(cal[0].date()), "last": str(last.date()), "per": PER, "hold": HOLD,
           "updated": datetime.now().isoformat(timespec="seconds"), "rule": {"top": tracking.N_TOP, "an8_min": tracking.AN8_MIN},
           "kospi_last": str(k_last.date()) if k_last is not None else None,
           "stats": {"n_buys": len(allp), "n_open": len(open_pos), "n_closed": len(closed), "invested": cost, "pnl": pnl,
                     "ret": pnl / cost if cost else None, "realized": realized, "unrealized": pnl - realized,
                     "kospi_ret": (k_pnl / sum(x["cost"] for x in k_ok)) if k_ok else None,
                     "win_rate": (sum(x["ret"] > 0 for x in closed) / len(closed)) if closed else None,
                     "max_invested": max((x["invested"] for x in curve), default=0), "now_invested": curve[-1]["invested"]},
           "open": [_j(x) for x in sorted(open_pos, key=lambda x: (x["buy_date"], -x["rank"]), reverse=True)],
           "closed": [_j(x) for x in sorted(closed, key=lambda x: x["sell_date"], reverse=True)],
           "skipped": [_j(x) for x in skipped][::-1][:50], "curve": curve}
    return _save(out)


def load() -> dict:
    try:
        return json.loads(PATH.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {"ready": False, "message": "가상 계좌가 아직 계산되지 않았습니다 (다음 데이터 갱신 때 계산)."}


def _kospi(cal):
    """매일 수집되는 지수(data/index.parquet)의 KOSPI 시가·종가. 하루 늦게 들어오면 그날은 비교에서 빠짐."""
    try:
        ix = pd.read_parquet(config.INDEX_PATH)
        k = ix[ix["index"] == "KOSPI"].assign(date=lambda d: pd.to_datetime(d["date"])).set_index("date")
        return k["open"].astype(float).reindex(cal), k["close"].astype(float).reindex(cal)
    except Exception:  # noqa: BLE001
        e = pd.Series(np.nan, index=cal)
        return e, e


def _kret(a, b):
    return float(b / a - 1) if a is not None and b is not None and pd.notna(a) and pd.notna(b) and a > 0 else None


def _save(out: dict) -> dict:
    PATH.write_text(json.dumps(out, ensure_ascii=False, default=_num), encoding="utf-8")
    return out


def _j(p: dict) -> dict:
    return {k: (str(v.date()) if isinstance(v, pd.Timestamp) else v) for k, v in p.items() if k not in ("exit_i", "k_buy")}


def _num(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return str(o.date()) if isinstance(o, pd.Timestamp) else str(o)
