"""가상 계좌 (모의 포트폴리오): 🎯 매수 대상을 매일 실제로 샀다면? (사용자 결정 2026-12-04)

두 계좌를 같은 신호로 함께 굴린다.
  A. 규칙 그대로   : 매수 대상이 나오면 전부 종목당 PER 원 (자금 제한 없음) → 규칙 자체의 성과
  B. 1,000만 원 계좌: 시작 CAPITAL 원, 현금이 있을 때만 종목당 PER 원 (모자라면 그날 순위순으로 사고 나머지 건너뜀)
공통 (검증과 같은 방식): 기록일 다음 거래일 시가 매수(정수 주) → 기록일 + 20거래일 종가 매도, 비용 반영,
손절·목표·분할매수 없음, 이미 보유 중인 종목이 다시 대상이 되면 추가 매수하지 않음.
입력은 성과 기록 스냅샷(data/tracking/snapshots.parquet)뿐 → 결과는 매일 갱신 때 다시 계산(data/tracking/paper.json).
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
CAPITAL, PER, HOLD = 10_000_000, 1_000_000, 20
BUY_C = config.COST["commission"] + config.COST["slippage"]
SELL_C = config.COST["sell_tax"] + config.COST["commission"] + config.COST["slippage"]


def picks() -> pd.DataFrame:
    """스냅샷 → 날짜별 매수 대상 (asof, code, name, buy_rank, an8)."""
    if not tracking.SNAP_PATH.exists():
        return pd.DataFrame()
    s = pd.read_parquet(tracking.SNAP_PATH)
    s["asof"] = pd.to_datetime(s["asof"])
    s["code"] = s["code"].astype(str)
    out = []
    for t, g in s.groupby("asof"):
        g = g.copy()
        g["pick"] = tracking.pick_flags(g)
        b = g[g.grade == "매수"].sort_values("rank_", ascending=False)
        b["buy_rank"] = np.arange(1, len(b) + 1)
        out.append(b[b.pick][["asof", "code", "name", "buy_rank", "an8_pos", "group_name"]])
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def run(panel: pd.DataFrame | None = None) -> dict:
    P = picks()
    if P.empty:
        res = {"ready": False, "message": "아직 매수 대상 기록이 없습니다 (사례 기록은 2026-12-02부터)."}
        PATH.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
        return res
    codes = set(P.code)
    if panel is None:
        panel = tracking.load_panel(["date", "code", "open", "close"])
    cal = pd.Index(sorted(panel["date"].unique()))
    panel = panel[panel["code"].astype(str).isin(codes)].assign(code=lambda d: d["code"].astype(str))
    cal = cal[cal >= P["asof"].min()]
    O = panel.pivot(index="date", columns="code", values="open").reindex(cal)
    C = panel.pivot(index="date", columns="code", values="close").reindex(cal).ffill()
    sig = {t: g.sort_values("buy_rank") for t, g in P.groupby("asof")}

    acc = {k: {"cash": float(CAPITAL) if k == "B" else 0.0, "pos": {}, "closed": [], "skipped": [], "invested": 0.0, "curve": []}
           for k in ("A", "B")}
    pending = []                                              # 전날 기록 → 오늘 시가 매수
    for i, t in enumerate(cal):
        # 1) 시가 매수 (기록일 다음 거래일)
        for r in pending:
            o = O.at[t, r["code"]] if r["code"] in O else np.nan
            for k, a in acc.items():
                if r["code"] in a["pos"]:
                    continue                                  # 이미 보유: 추가 매수 없음
                if not (o > 0):
                    a["skipped"].append({"date": t, "code": r["code"], "name": r["name"], "why": "시가 없음(거래정지 등)"})
                    continue
                qty = math.floor(PER / (o * (1 + BUY_C)))
                cost = qty * o * (1 + BUY_C)
                if qty <= 0:
                    a["skipped"].append({"date": t, "code": r["code"], "name": r["name"], "why": "1주 가격이 종목당 금액 초과"})
                    continue
                if k == "B" and cost > a["cash"]:
                    a["skipped"].append({"date": t, "code": r["code"], "name": r["name"], "why": "자금 부족"})
                    continue
                a["cash"] -= cost
                a["invested"] += cost
                a["pos"][r["code"]] = {"code": r["code"], "name": r["name"], "signal": r["asof"], "buy_date": t, "buy": float(o),
                                    "qty": qty, "cost": cost, "exit_i": cal.get_loc(r["asof"]) + HOLD if r["asof"] in cal else i + HOLD - 1,
                                    "rank": int(r["buy_rank"]), "an8": None if pd.isna(r["an8_pos"]) else int(r["an8_pos"])}
        pending = list(sig[t].itertuples(index=False)) if t in sig else []
        pending = [pd.Series(x._asdict()) for x in pending]
        # 2) 종가 매도 (기록일 + 20거래일)
        for k, a in acc.items():
            for code in [c for c, p in a["pos"].items() if p["exit_i"] <= i]:
                p = a["pos"].pop(code)
                px = float(C.at[t, code])
                proceeds = p["qty"] * px * (1 - SELL_C)
                a["cash"] += proceeds
                a["closed"].append({**p, "sell_date": t, "sell": px, "pnl": proceeds - p["cost"], "ret": proceeds / p["cost"] - 1})
            val = sum(p["qty"] * float(C.at[t, c]) for c, p in a["pos"].items())
            a["curve"].append({"date": t, "value": val, "cash": a["cash"], "n": len(a["pos"])})

    last = cal[-1]
    kospi = _kospi(cal)
    out = {"ready": True, "start": str(cal[0].date()), "last": str(last.date()), "capital": CAPITAL, "per": PER, "hold": HOLD,
           "updated": datetime.now().isoformat(timespec="seconds"), "rule": {"top": tracking.N_TOP, "an8_min": tracking.AN8_MIN}}
    for k, a in acc.items():
        open_pos = [{**_j(p), "last": float(C.at[last, c]), "now_ret": float(C.at[last, c]) * (1 - SELL_C) * p["qty"] / p["cost"] - 1,
                     "days_left": max(int(p["exit_i"] - (len(cal) - 1)), 0)} for c, p in a["pos"].items()]
        unreal = sum(p["qty"] * float(C.at[last, c]) * (1 - SELL_C) - p["cost"] for c, p in a["pos"].items())
        real = sum(x["pnl"] for x in a["closed"])
        cl = a["closed"]
        stats = {"n_buys": len(cl) + len(open_pos), "n_closed": len(cl), "n_open": len(open_pos), "n_skipped": len(a["skipped"]),
                 "realized": real, "unrealized": unreal, "pnl": real + unreal, "invested": a["invested"],
                 "win_rate": (sum(x["ret"] > 0 for x in cl) / len(cl)) if cl else None,
                 "avg_ret": (float(np.mean([x["ret"] for x in cl])) if cl else None)}
        if k == "A":
            stats["ret_on_invested"] = (real + unreal) / a["invested"] if a["invested"] else None
            curve = [{"date": str(x["date"].date()), "pnl": None} for x in a["curve"]]
        else:
            eq = pd.Series([x["cash"] + x["value"] for x in a["curve"]], index=cal)
            stats.update(equity=float(eq.iloc[-1]), cash=float(a["cash"]), ret=float(eq.iloc[-1] / CAPITAL - 1), mdd=float((eq / eq.cummax() - 1).min()),
                         exposure=float(np.mean([x["value"] / (x["cash"] + x["value"]) for x in a["curve"]])),
                         kospi_ret=float(kospi.dropna().iloc[-1] / kospi.dropna().iloc[0] - 1) if kospi is not None and kospi.notna().any() else None,
                         kospi_last=str(kospi.dropna().index[-1].date()) if kospi is not None and kospi.notna().any() else None)
            curve = [{"date": str(d.date()), "equity": float(v), "kospi": float(CAPITAL * kospi.loc[d] / kospi.dropna().iloc[0]) if kospi is not None and pd.notna(kospi.loc[d]) else None,
                      "n": x["n"]} for (d, v), x in zip(eq.items(), a["curve"])]
        out[k] = {"stats": stats, "open": sorted(open_pos, key=lambda x: x["buy_date"], reverse=True),
                  "closed": [_j(x) for x in sorted(cl, key=lambda x: x["sell_date"], reverse=True)],
                  "skipped": [_j(x) for x in a["skipped"]][-50:][::-1], "curve": curve}
    PATH.write_text(json.dumps(out, ensure_ascii=False, default=_num), encoding="utf-8")
    return out


def load() -> dict:
    try:
        return json.loads(PATH.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {"ready": False, "message": "가상 계좌가 아직 계산되지 않았습니다 (다음 데이터 갱신 때 계산)."}


def _kospi(cal) -> pd.Series | None:
    try:                                                      # 매일 수집되는 지수(data/index.parquet)의 KOSPI 종가
        ix = pd.read_parquet(config.INDEX_PATH)
        k = ix[ix["index"] == "KOSPI"].set_index("date")["close"].astype(float)
        k.index = pd.to_datetime(k.index)
        return k.reindex(cal)                                 # 지수 수집이 하루 늦으면 마지막 날은 비움(NaN)
    except Exception:  # noqa: BLE001
        return None


def _j(p: dict) -> dict:
    return {k: (str(v.date()) if isinstance(v, pd.Timestamp) else v) for k, v in p.items() if k != "exit_i"}


def _num(o):
    """JSON 변환: numpy 숫자 → 파이썬 숫자, 날짜 → 문자열."""
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return str(o.date()) if isinstance(o, pd.Timestamp) else str(o)
