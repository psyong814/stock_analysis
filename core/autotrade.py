"""KIS 모의 계좌 자동 주문 (방식 C: 아침 출근 전 앱 버튼으로 실행, 사용자 결정 2026-12-04).

모의투자는 예약주문 API 를 지원하지 않아(공식 샘플 기준 실전 전용) 아침에 직접 실행한다.
  매수: 전 거래일 저녁 갱신의 🎯 매수 대상(상위 10 중 사례 7/8+) 중 아직 없는 종목, 종목당 약 PER 원, 시장가
        → 08:30~09:00 장전 동시호가에 넣으면 시가 체결 (가상 계좌 규칙과 동일)
  매도: 기록일 + 20거래일이 지난 보유분, 시장가 → 21거래일째 시가 체결 (가상 계좌는 20거래일째 종가 — 하룻밤 차이)
안전장치: 모의 서버에서만 주문, 하루 한 번(같은 날 중복 실행 차단), 전 거래일 갱신이 없으면 매수 생략, 1회 최대 MAX_BUYS 건.
장부: data/kis_mock/ledger.json (주문·체결 기록), runs.json (실행 이력). 체결가는 카드 열 때 체결 내역으로 맞춘다.
"""
from __future__ import annotations

import json
import math
from datetime import datetime

import pandas as pd

import config
from core import paper

DIR = config.DATA_DIR / "kis_mock"
DIR.mkdir(exist_ok=True)
LEDGER, RUNS = DIR / "ledger.json", DIR / "runs.json"
PER, HOLD, MAX_BUYS = paper.PER, paper.HOLD, 10
BUY_C = paper.BUY_C


def _load(p, default):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return default


def _save(p, obj):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    tmp.replace(p)


def trading_days() -> list[str]:
    """최근 거래일 목록 (네이버 KOSPI 일봉 날짜). 장 시작 전이면 오늘은 없음."""
    from core.data_loader import naver_daily
    return [d.strftime("%Y-%m-%d") for d in naver_daily("KOSPI", 60).index]


def plan(kis=None) -> dict:
    """오늘 아침 주문 계획 (주문은 내지 않음)."""
    today = datetime.now().strftime("%Y-%m-%d")
    days = trading_days()
    prev = [d for d in days if d < today][-1]                   # 전 거래일
    ledger = _load(LEDGER, [])
    held = {x["code"]: x for x in ledger if x["status"] in ("ordered", "held")}
    notes = []
    # 매수: 전 거래일 기록의 매수 대상
    P = paper.picks()
    buys = []
    if P.empty or str(P["asof"].max().date()) < prev:
        notes.append(f"전 거래일({prev[5:]}) 저녁 데이터 갱신 기록이 없어 매수는 건너뜁니다 (오래된 신호로 사지 않음).")
    else:
        for r in P[P["asof"] == pd.Timestamp(prev)].sort_values("buy_rank").itertuples():
            if r.code in held:
                notes.append(f"{r.name}: 이미 보유 중 → 추가 매수 없음")
                continue
            buys.append({"code": r.code, "name": r.name, "signal": prev, "rank": int(r.buy_rank),
                         "an8": None if pd.isna(r.an8_pos) else int(r.an8_pos), "est_price": float(r.close),
                         "qty": math.floor(PER / (float(r.close) * (1 + BUY_C))) if r.close > 0 else 0})
        buys = buys[:MAX_BUYS]
    # 매도: 기록일 + 20거래일 경과
    sells = []
    for x in held.values():
        if x["status"] != "held" or x["signal"] not in days:
            continue
        n = days.index(prev) - days.index(x["signal"])
        if n >= HOLD:
            sells.append({**x, "held_days": n})
    if kis is not None:                                         # 주문 직전: 수량 = PER / 현재가(장 전이면 전일 종가)
        for b in buys:
            try:
                px = kis.price(b["code"])["price"]
                b["est_price"] = px
                b["qty"] = math.floor(PER / (px * (1 + BUY_C))) if px > 0 else 0
            except Exception as e:  # noqa: BLE001
                b["qty"], b["error"] = 0, str(e)
    runs = _load(RUNS, [])
    done_today = any(r["date"] == today for r in runs)
    return {"today": today, "prev_day": prev, "buys": buys, "sells": sells, "notes": notes, "done_today": done_today,
            "market_open_soon": _phase()}


def _phase() -> str:
    n = datetime.now()
    if n.weekday() >= 5:
        return "주말"
    hm = n.hour * 60 + n.minute
    if hm < 8 * 60 + 30:
        return "장전 (08:30부터 주문 접수)"
    if hm < 9 * 60:
        return "장전 동시호가 (시가 체결)"
    if hm < 15 * 60 + 20:
        return "장중 (현재가 체결)"
    if hm < 15 * 60 + 30:
        return "장마감 동시호가 (종가 체결)"
    return "장 마감"


def execute(kis) -> dict:
    """계획대로 모의 주문 전송. 하루 한 번."""
    if not kis.mock:
        raise RuntimeError("모의투자에서만 실행할 수 있습니다.")
    p = plan(kis)
    if p["done_today"]:
        return {"ok": False, "message": "오늘은 이미 주문을 실행했습니다 (중복 주문 방지)."}
    ph = p["market_open_soon"]
    if ph.startswith("주말") or ph.startswith("장 마감") or ph.startswith("장전 (08:30"):
        return {"ok": False, "message": f"지금은 주문할 수 없는 시간입니다 ({ph}). 평일 08:30~15:20 에 실행하세요."}
    ledger = _load(LEDGER, [])
    now = datetime.now().isoformat(timespec="seconds")
    results = []
    for s in p["sells"]:
        try:
            r = kis.order("sell", s["code"], s["qty"])
            for x in ledger:
                if x["code"] == s["code"] and x["status"] == "held":
                    x.update(status="sell_ordered", sell_order_no=r["order_no"], sell_date=p["today"])
            results.append(f"매도 {s['name']} {s['qty']}주 주문 ({r['order_no']})")
        except Exception as e:  # noqa: BLE001
            results.append(f"매도 {s['name']} 실패: {e}")
    for b in p["buys"]:
        if not b.get("qty"):
            results.append(f"매수 {b['name']} 건너뜀: {b.get('error') or '수량 0 (1주 가격이 종목당 금액 초과)'}")
            continue
        try:
            r = kis.order("buy", b["code"], b["qty"])
            ledger.append({"code": b["code"], "name": b["name"], "signal": b["signal"], "rank": b["rank"], "an8": b["an8"],
                           "status": "ordered", "qty": b["qty"], "buy_order_no": r["order_no"], "buy_date": p["today"],
                           "est_price": b.get("est_price"), "buy_price": None, "ordered_at": now})
            results.append(f"매수 {b['name']} {b['qty']}주 주문 ({r['order_no']})")
        except Exception as e:  # noqa: BLE001
            results.append(f"매수 {b['name']} 실패: {e}")
    _save(LEDGER, ledger)
    runs = _load(RUNS, [])
    runs.append({"date": p["today"], "at": now, "phase": ph, "results": results})
    _save(RUNS, runs)
    return {"ok": True, "message": "\n".join(results) if results else "오늘 주문할 종목이 없습니다.", "phase": ph}


def sync(kis) -> list[dict]:
    """체결 내역으로 장부의 체결가·상태를 맞춘다."""
    ledger = _load(LEDGER, [])
    pend = [x for x in ledger if x["status"] in ("ordered", "sell_ordered")]
    if not pend:
        return ledger
    start = min(x.get("sell_date") or x["buy_date"] for x in pend).replace("-", "")
    fills = {o["order_no"]: o for o in kis.orders_today(start)}
    for x in ledger:
        if x["status"] == "ordered" and x.get("buy_order_no") in fills:
            f = fills[x["buy_order_no"]]
            if f["filled"] > 0:
                x.update(status="held", qty=f["filled"], buy_price=f["avg"])
            elif x["buy_date"] < datetime.now().strftime("%Y-%m-%d"):
                x.update(status="unfilled")                     # 그날 안에 체결 안 됨 (거래정지 등)
        elif x["status"] == "sell_ordered" and x.get("sell_order_no") in fills:
            f = fills[x["sell_order_no"]]
            if f["filled"] >= x["qty"]:
                x.update(status="closed", sell_price=f["avg"],
                         ret=(f["avg"] * (1 - paper.SELL_C)) / (x["buy_price"] * (1 + BUY_C)) - 1 if x.get("buy_price") else None)
    _save(LEDGER, ledger)
    return ledger


def status() -> dict:
    """화면용: 실제 잔고 + 오늘 계획 + 장부 + 실행 이력."""
    from core.kis import KIS, KISError
    try:
        k = KIS(mock=True)
    except KISError as e:
        return {"ready": False, "message": str(e)}
    out = {"ready": True}
    try:
        out["ledger"] = sync(k)
        out["balance"] = k.balance()
        out["plan"] = plan(None)                                # 화면용: 전일 종가로 수량 추정 (모의 서버가 느려 현재가 조회 생략)
    except Exception as e:  # noqa: BLE001
        out.update(error=str(e), ledger=_load(LEDGER, []))
    try:                                                        # 보유분 경과 거래일·남은 일수
        days = trading_days()
        today = datetime.now().strftime("%Y-%m-%d")
        prev = [d for d in days if d < today][-1]
        for x in out.get("ledger", []):
            if x["signal"] in days and x["status"] in ("ordered", "held", "sell_ordered"):
                x["held_days"] = days.index(prev) - days.index(x["signal"])
                x["days_left"] = max(HOLD - x["held_days"], 0)
    except Exception:  # noqa: BLE001
        pass
    out["runs"] = _load(RUNS, [])[-10:][::-1]
    return out
