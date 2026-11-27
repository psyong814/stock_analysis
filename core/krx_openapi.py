"""KRX Open API (공식, openapi.krx.co.kr) — 일별매매정보로 실제 시가총액·상장주식수·거래대금.

- 인증: .env 의 KRX_OPENAPI_KEY (요청 헤더 AUTH_KEY)
- 서비스: 유가증권 일별매매정보(stk_bydd_trd), 코스닥 일별매매정보(ksq_bydd_trd) — 각각 이용 승인 필요
- 원칙: 필요한 날짜만, 호출 간 대기, 오류 응답(권한·한도 등)이면 즉시 중단(재시도 반복 금지)
저장: data/krx_openapi/daily.parquet (date, code, market, close, mcap, shares, value)
"""
from __future__ import annotations

import logging
import os
import time

import pandas as pd
import requests

import config

log = logging.getLogger(__name__)
BASE = "https://data-dbg.krx.co.kr/svc/apis/sto"
SERVICES = {"KOSPI": "stk_bydd_trd", "KOSDAQ": "ksq_bydd_trd"}
OUT_DIR = config.DATA_DIR / "krx_openapi"
OUT_DIR.mkdir(exist_ok=True)
DAILY_PATH = OUT_DIR / "daily.parquet"
SLEEP = 1.0


class KrxApiStop(RuntimeError):
    """권한·한도 등 계속 호출하면 안 되는 응답."""


def has_key() -> bool:
    return bool(os.environ.get("KRX_OPENAPI_KEY"))


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(",", ""), errors="coerce")


def fetch(market: str, day: pd.Timestamp) -> pd.DataFrame:
    r = requests.get(f"{BASE}/{SERVICES[market]}", params={"basDd": day.strftime("%Y%m%d")},
                     headers={"AUTH_KEY": os.environ["KRX_OPENAPI_KEY"]}, timeout=30)
    try:
        j = r.json()
    except ValueError:
        raise KrxApiStop(f"HTTP {r.status_code}, JSON 아님: {r.text[:120]}")
    if r.status_code != 200 or "OutBlock_1" not in j:
        raise KrxApiStop(f"HTTP {r.status_code}, {j.get('respCode')} {j.get('respMsg')}")
    rows = j["OutBlock_1"]
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    return pd.DataFrame({
        "date": day, "code": df["ISU_CD"].astype(str), "market": market,
        "close": _num(df["TDD_CLSPRC"]), "mcap": _num(df["MKTCAP"]),
        "shares": _num(df["LIST_SHRS"]), "value": _num(df["ACC_TRDVAL"]),
    })


def collect(dates: list[pd.Timestamp], save_every: int = 25) -> dict:
    """dates 중 아직 없는 날짜만 수집. 오류 응답 시 저장 후 중단."""
    old = pd.read_parquet(DAILY_PATH) if DAILY_PATH.exists() else pd.DataFrame()
    done = set(zip(pd.to_datetime(old["date"]), old["market"])) if len(old) else set()
    # 휴장 등으로 빈 응답이었던 날짜 기록 (재호출 방지)
    empty_path = OUT_DIR / "empty_days.csv"
    empty = set()
    if empty_path.exists():
        e = pd.read_csv(empty_path, parse_dates=["date"])
        empty = set(zip(e["date"], e["market"]))
    new, new_empty, calls = [], [], 0

    def flush():
        nonlocal old, new, new_empty
        if new:
            old = pd.concat([old, *new], ignore_index=True)
            old.to_parquet(DAILY_PATH, index=False)
            new = []
        if new_empty:
            pd.DataFrame(sorted(empty), columns=["date", "market"]).to_csv(empty_path, index=False)
            new_empty = []

    todo = [(pd.Timestamp(d), m) for d in dates for m in SERVICES if (pd.Timestamp(d), m) not in done | empty]
    log.info("KRX Open API: 필요 %d건 (이미 %d건)", len(todo), len(done))
    stopped = None
    for i, (d, m) in enumerate(todo):
        try:
            df = fetch(m, d)
        except KrxApiStop as e:
            stopped = f"{d.date()} {m}: {e}"
            log.error("중단: %s", stopped)
            break
        except requests.RequestException as e:      # 네트워크 일시 오류: 1회만 재시도
            time.sleep(5)
            try:
                df = fetch(m, d)
            except Exception as e2:
                stopped = f"{d.date()} {m}: 네트워크 {e2}"
                log.error("중단: %s", stopped)
                break
        calls += 1
        if df.empty:
            empty.add((d, m))
            new_empty.append((d, m))
        else:
            new.append(df)
        if (i + 1) % save_every == 0:
            flush()
            log.info("KRX Open API %d/%d (%s)", i + 1, len(todo), d.date())
        time.sleep(SLEEP)
    flush()
    return {"calls": calls, "todo": len(todo), "stopped": stopped}
