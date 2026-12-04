"""데이터 수집·캐시 (P0).

- 가격: FinanceDataReader(네이버 소스) 수정주가 일봉. 상장폐지 종목도 수집해 생존편향을 줄인다.
- 종목 목록: 현재 상장(KRX) + 수집 시작일 이후 상장폐지(KRX-DELISTING) 보통주.
- KRX 정보데이터시스템은 로그인이 필요해 기본 경로에서 사용하지 않는다.
  (시가총액은 '현재 주식수 × 수정종가' 근사치, 거래대금은 '종가 × 거래량' 근사치)
"""
from __future__ import annotations

import logging
import re
import socket
import time
from pathlib import Path

import pandas as pd
import FinanceDataReader as fdr

import config

log = logging.getLogger(__name__)

LISTING_PATH = config.META_DIR / "listing.parquet"


# ---------------------------------------------------------------- 종목 목록
def _is_common_stock(code: str, name: str) -> bool:
    """보통주만: 우선주(코드 끝자리 0 아님)·스팩·리츠 제외."""
    if not isinstance(code, str) or len(code) != 6 or not code.endswith("0"):
        return False
    name = str(name)
    if "스팩" in name or "기업인수목적" in name or "리츠" in name:
        return False
    return True


def _normalize_market(m: str) -> str | None:
    m = str(m).upper()
    if m.startswith("KOSDAQ"):
        return "KOSDAQ"
    if m == "KOSPI":
        return "KOSPI"
    return None  # KONEX 등 제외


def fetch_listing(force: bool = False) -> pd.DataFrame:
    """현재 상장 + 상장폐지 종목 목록. columns: code, name, market, shares, status, delist_date"""
    if LISTING_PATH.exists() and not force:
        return pd.read_parquet(LISTING_PATH)

    cur = fdr.StockListing("KRX")
    cur = pd.DataFrame({
        "code": cur["Code"].astype(str),
        "name": cur["Name"].astype(str),
        "market": cur["Market"].map(_normalize_market),
        "shares": pd.to_numeric(cur["Stocks"], errors="coerce"),
        "status": "listed",
        "delist_date": pd.NaT,
    })

    dl = fdr.StockListing("KRX-DELISTING")
    dl["DelistingDate"] = pd.to_datetime(dl["DelistingDate"], errors="coerce")
    dl = dl[dl["SecuGroup"].isin(["주권", "외국주권"]) & (dl["DelistingDate"] >= config.START_DATE)]
    dl = pd.DataFrame({
        "code": dl["Symbol"].astype(str),
        "name": dl["Name"].astype(str),
        "market": dl["Market"].map(_normalize_market),
        "shares": pd.to_numeric(dl["ListingShares"], errors="coerce"),
        "status": "delisted",
        "delist_date": dl["DelistingDate"],
    })
    dl = dl[~dl["code"].isin(cur["code"])]          # 코드 재사용 시 현재 상장 우선
    dl = dl.sort_values("delist_date").drop_duplicates("code", keep="last")

    lst = pd.concat([cur, dl], ignore_index=True)
    lst = lst[lst["market"].isin(config.MARKETS)]
    lst = lst[[_is_common_stock(c, n) for c, n in zip(lst["code"], lst["name"])]]
    lst = lst.reset_index(drop=True)
    lst.to_parquet(LISTING_PATH, index=False)
    log.info("listing saved: %d (listed %d, delisted %d)", len(lst),
             (lst.status == "listed").sum(), (lst.status == "delisted").sum())
    return lst


# ---------------------------------------------------------------- 가격
def _price_path(code: str) -> Path:
    return config.PRICE_DIR / f"{code}.parquet"


def _fetch_prices(code: str, start: str) -> pd.DataFrame:
    last_err = None
    for attempt in range(config.REQUEST_RETRIES):
        try:
            df = fdr.DataReader(code, start)
            break
        except Exception as e:  # 네트워크/일시 오류 재시도
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    else:
        raise RuntimeError(f"{code}: fetch failed: {last_err}")

    if df is None or df.empty:
        return pd.DataFrame()
    df = df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]]
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "date"
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df[["open", "high", "low", "close"]] = df[["open", "high", "low", "close"]].astype("float32")
    df["volume"] = df["volume"].astype("int64")
    return df


def update_prices(code: str, status: str = "listed", full: bool = False) -> int:
    """종목 하나 갱신. 반환: 저장된 행 수 (0 = 데이터 없음)."""
    path = _price_path(code)
    if path.exists() and not full:
        old = pd.read_parquet(path)
        if status == "delisted" or old.empty:
            return len(old)                      # 상폐 종목은 더 갱신할 것 없음
        start = (old.index.max() - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
        new = _fetch_prices(code, start)
        df = pd.concat([old, new])
        df = df[~df.index.duplicated(keep="last")].sort_index()
    else:
        df = _fetch_prices(code, config.START_DATE)
    if df.empty:
        return 0
    df.to_parquet(path)
    return len(df)


NAVER_HOST = "fchart.stock.naver.com"
NAVER_INDEX = {"KOSPI": "KOSPI", "KOSDAQ": "KOSDAQ"}
_ITEM = re.compile(r'data="(\d{8})\|([\d.]+)\|([\d.]+)\|([\d.]+)\|([\d.]+)\|(\d+)"')


def network_ok(host: str = NAVER_HOST, timeout: float = 3.0, port: int = 443) -> bool:
    """시세 서버 주소 확인 + 접속 가능 여부 (DNS 실패·인터넷 끊김 감지용)."""
    try:
        socket.setdefaulttimeout(timeout)
        socket.getaddrinfo(host, port)
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False
    finally:
        socket.setdefaulttimeout(None)


def naver_daily(symbol: str, count: int = 30) -> pd.DataFrame:
    """네이버 일봉 (종목코드 또는 KOSPI/KOSDAQ). 당일 봉까지 포함 — FDR 지수(KS11)는 하루 늦게 들어오는 경우가 있어 보완용."""
    import requests
    r = requests.get(f"https://{NAVER_HOST}/sise.nhn", params={"symbol": symbol, "timeframe": "day", "count": count, "requestType": 0},
                     headers={"User-Agent": "Mozilla/5.0"}, timeout=8)
    rows = _ITEM.findall(r.content.decode("euc-kr", errors="replace"))
    df = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume"])
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    return df.set_index("date").astype("float64")


def update_index() -> pd.DataFrame:
    frames = []
    for name, code in config.INDEX_CODES.items():
        df = fdr.DataReader(code, config.START_DATE).rename(columns=str.lower)
        df = df[["open", "high", "low", "close", "volume"]].astype("float64")
        df.index = pd.to_datetime(df.index).tz_localize(None)
        df.index.name = "date"
        try:                                                   # 최근 30일은 네이버 값으로 보완(당일 지수 포함)
            nv = naver_daily(NAVER_INDEX[name], 30)
            df = pd.concat([df[~df.index.isin(nv.index)], nv]).sort_index()
            df.index.name = "date"
        except Exception as e:  # noqa: BLE001
            log.warning("%s 지수 네이버 보완 실패(FDR 값만 사용): %s", name, e)
        df["index"] = name
        frames.append(df.reset_index())
    out = pd.concat(frames, ignore_index=True)
    out.to_parquet(config.INDEX_PATH, index=False)
    return out


# ---------------------------------------------------------------- 패널
def build_panel(listing: pd.DataFrame | None = None) -> pd.DataFrame:
    """종목별 parquet → 단일 패널(long format). 메모리 절약을 위해 float32/category 사용."""
    listing = fetch_listing() if listing is None else listing
    meta = listing.set_index("code")
    frames = []
    for path in sorted(config.PRICE_DIR.glob("*.parquet")):
        code = path.stem
        if code not in meta.index:
            continue
        df = pd.read_parquet(path)
        if df.empty:
            continue
        df = df.reset_index()
        df["code"] = code
        frames.append(df)
    if not frames:
        raise RuntimeError("수집된 가격 데이터가 없습니다. scripts/collect_data.py 를 먼저 실행하세요.")
    panel = pd.concat(frames, ignore_index=True)
    panel["market"] = panel["code"].map(meta["market"])
    shares = panel["code"].map(meta["shares"]).astype("float64")
    panel["value"] = (panel["close"].astype("float64") * panel["volume"]).astype("float32")   # 거래대금 근사
    panel["mcap"] = (panel["close"].astype("float64") * shares).astype("float32")           # 시가총액 근사
    panel["code"] = panel["code"].astype("category")
    panel["market"] = panel["market"].astype("category")
    panel = panel.sort_values(["code", "date"], kind="stable").reset_index(drop=True)
    panel.to_parquet(config.PANEL_PATH, index=False)
    return panel


def load_panel(columns: list[str] | None = None) -> pd.DataFrame:
    return pd.read_parquet(config.PANEL_PATH, columns=columns)
