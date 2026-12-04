"""참고용 현재가 (네이버 일봉 시세의 오늘 봉). 종목 화면을 열 때만 조회하고 60초 캐시.

분석·등급은 바꾸지 않는다(검증은 장 마감 종가 기준). 공식 API가 아니므로 요청을 최소화하고,
나중에 한국투자증권(KIS) 공식 API 키가 생기면 이 모듈만 바꾸면 된다.
"""
from __future__ import annotations

import re
import time
from datetime import datetime

import requests

URL = "https://fchart.stock.naver.com/sise.nhn"
TTL = 60
_cache: dict[str, tuple[float, dict]] = {}
_ITEM = re.compile(r'data="(\d{8})\|([\d.]+)\|([\d.]+)\|([\d.]+)\|([\d.]+)\|(\d+)"')


def quote(code: str) -> dict:
    c = _cache.get(code)
    if c and time.time() - c[0] < TTL:
        return c[1]
    try:
        r = requests.get(URL, params={"symbol": code, "timeframe": "day", "count": 2, "requestType": 0},
                         headers={"User-Agent": "Mozilla/5.0"}, timeout=4)
        items = _ITEM.findall(r.content.decode("euc-kr", errors="replace"))
        if not items:
            raise ValueError("시세 없음")
        d, o, h, lo, cl, v = items[-1]
        q = {"date": f"{d[:4]}-{d[4:6]}-{d[6:]}", "price": float(cl), "open": float(o), "high": float(h), "low": float(lo),
             "volume": int(v), "prev_close": float(items[-2][4]) if len(items) > 1 else None,
             "fetched": datetime.now().strftime("%H:%M"), "source": "네이버 시세"}
    except Exception as e:  # noqa: BLE001
        q = {"error": f"현재가 조회 실패: {e}"}
    _cache[code] = (time.time(), q)
    return q
