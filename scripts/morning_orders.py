"""아침 자동 주문 (KIS 모의 계좌) — Windows 예약 작업이 평일 08:35 에 PC 를 절전에서 깨워 실행 (사용자 결정 2026-12-04).

앱의 '▶ 오늘 주문 실행 (모의)' 버튼과 똑같은 동작(core.autotrade.execute): 하루 한 번, 모의 서버에서만, 1회 최대 10건,
전 거래일 저녁 갱신이 없으면 매수 생략. 결과는 logs/morning_orders.log 와 앱의 🏦 카드 '실행 기록'에 남는다.

  .venv\\Scripts\\python.exe -m scripts.morning_orders            # 실제 실행 (모의 주문)
  .venv\\Scripts\\python.exe -m scripts.morning_orders --dry-run  # 계획만 출력 (주문 안 함)
"""
from __future__ import annotations

import argparse
import logging
import sys
import time

import config

LOG = config.LOG_DIR / "morning_orders.log"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="주문하지 않고 계획만 기록")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(LOG, encoding="utf-8")] + ([logging.StreamHandler(sys.stdout)] if sys.stdout else []))
    log = logging.getLogger("morning")
    from core import autotrade
    from core.data_loader import network_ok
    from core.kis import KIS
    for i in range(12):                                         # 절전에서 깬 직후 네트워크 연결 대기 (최대 2분)
        if network_ok("openapivts.koreainvestment.com", port=29443):
            break
        time.sleep(10)
    else:
        log.info("인터넷 연결이 안 되어 오늘 아침 주문을 하지 못했습니다.")
        return
    try:
        k = KIS(mock=True)
        if a.dry_run:
            p = autotrade.plan(k)
            log.info("[계획만] %s · 매수 %s · 매도 %s · %s", p["market_open_soon"],
                     ", ".join(f"{b['name']} {b.get('qty')}주" for b in p["buys"]) or "없음",
                     ", ".join(f"{s['name']} {s['qty']}주" for s in p["sells"]) or "없음", " / ".join(p["notes"]))
            return
        r = autotrade.execute(k)
        log.info("%s %s", "실행" if r.get("ok") else "실행 안 함", r.get("message", "").replace("\n", " · "))
        time.sleep(20)                                          # 체결 반영 후 장부 동기화
        autotrade.sync(k)
    except Exception as e:  # noqa: BLE001
        log.info("오류: %s", e)


if __name__ == "__main__":
    main()
