"""KRX 정보데이터시스템 데이터 (pykrx, 로그인 필요: .env 의 KRX_ID/KRX_PW).

종목별 조회는 1종목당 약 1분(전체 48시간)이라, '날짜별 전 종목' 조회로 수집한다 (전체 약 30분):
- 시가총액·상장주식수: 샘플 날짜(5거래일 간격)마다 전 종목 1회 → data/krx/cap_by_date.parquet
- 투자자별 순매수 거래대금: 샘플 날짜 사이 5거래일 '블록' 합계를 시장(KOSPI/KOSDAQ)×투자자(외국인/기관/개인)별 1회
  → data/krx/flow_blocks.parquet  (20일 = 최근 4블록 합, 60일 = 최근 12블록 합)
모든 값은 그 날짜까지 공개된 정보만 사용 (point-in-time). 상장폐지 종목도 당시 응답에 포함된다.
"""
from __future__ import annotations

import logging
import os
import time

import numpy as np
import pandas as pd

import config

log = logging.getLogger(__name__)
KRX_DIR = config.DATA_DIR / "krx"
KRX_DIR.mkdir(exist_ok=True)
CAP_PATH = KRX_DIR / "cap_by_date.parquet"
FLOW_PATH = KRX_DIR / "flow_blocks.parquet"
INVESTORS = {"외국인": "net_frg", "기관합계": "net_inst", "개인": "net_ind"}


def has_login() -> bool:
    return bool(os.environ.get("KRX_ID") and os.environ.get("KRX_PW"))


def _ymd(d) -> str:
    return pd.Timestamp(d).strftime("%Y%m%d")


def _retry(fn, *a, **k):
    err = None
    for i in range(config.REQUEST_RETRIES):
        try:
            return fn(*a, **k)
        except Exception as e:
            err = e
            time.sleep(2 * (i + 1))
    raise RuntimeError(err)


def _load(path):
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


def collect_by_dates(sample_dates: list[pd.Timestamp], calendar: pd.DatetimeIndex, save_every: int = 20):
    """⛔ 사용 중지 (2026-11-22).

    KRX Data Marketplace 이용약관 제10조 제2호는 자동화 수단을 통한 정보 수집을 금지한다.
    pykrx 로그인 경로로 대량 조회 시 IP 접속이 제한됨을 확인했다.
    실제 시가총액 등은 공식 경로(KRX Open API: openapi.krx.co.kr, 화면 다운로드, 데이터 상품)로만 확보한다.
    """
    raise RuntimeError("KRX Data Marketplace 자동 수집은 약관상 금지되어 비활성화했습니다. "
                       "KRX Open API(openapi.krx.co.kr) 등 공식 경로를 사용하세요.")
    from pykrx import stock  # noqa: F401  (이하 코드는 기록용으로만 보존)

    cap_old, flow_old = _load(CAP_PATH), _load(FLOW_PATH)
    cap_done = set(pd.to_datetime(cap_old["date"]).unique()) if len(cap_old) else set()
    flow_done = set(pd.to_datetime(flow_old["date"]).unique()) if len(flow_old) else set()
    cap_new, flow_new = [], []
    pos = pd.Series(np.arange(len(calendar)), index=calendar)

    def flush():
        nonlocal cap_old, flow_old, cap_new, flow_new
        if cap_new:
            cap_old = pd.concat([cap_old, *cap_new], ignore_index=True)
            cap_old.to_parquet(CAP_PATH, index=False)
            cap_new = []
        if flow_new:
            flow_old = pd.concat([flow_old, *flow_new], ignore_index=True)
            flow_old.to_parquet(FLOW_PATH, index=False)
            flow_new = []

    failed = []
    for i, d in enumerate(sample_dates):
        d = pd.Timestamp(d)
        try:
            _collect_one(stock, d, cap_done, flow_done, pos, calendar, cap_new, flow_new)
        except Exception as e:                      # 빈 응답 등 → 건너뛰고 재실행 시 다시 시도
            failed.append(d)
            log.warning("KRX %s 실패(건너뜀): %s", d.date(), str(e)[:120])
            time.sleep(5)
        if (i + 1) % save_every == 0:
            flush()
            log.info("KRX 날짜별 %d/%d (%s), 실패 %d", i + 1, len(sample_dates), d.date(), len(failed))
    flush()
    log.info("KRX 완료: 실패 날짜 %d개 %s", len(failed), [str(x.date()) for x in failed[:10]])
    return failed


def _collect_one(stock, d, cap_done, flow_done, pos, calendar, cap_new, flow_new):
    if True:
        if d not in cap_done:
            c = _retry(stock.get_market_cap, _ymd(d), market="ALL")
            if c is not None and len(c):
                cap_new.append(pd.DataFrame({"date": d, "code": c.index.astype(str),
                                             "mcap_krx": c["시가총액"].astype("float64").to_numpy(),
                                             "shares_krx": c["상장주식수"].astype("float64").to_numpy()}))
        if d not in flow_done and d in pos.index:
            p = pos[d]
            start = calendar[max(p - config.SAMPLE_STEP + 1, 0)]          # 블록 = 직전 5거래일 (기준일 포함)
            block = None
            for mkt in ("KOSPI", "KOSDAQ"):
                parts = []
                for inv, col in INVESTORS.items():
                    time.sleep(config.REQUEST_SLEEP * 2)          # 서버 부하·차단 방지
                    f = _retry(stock.get_market_net_purchases_of_equities, _ymd(start), _ymd(d), mkt, inv)
                    if f is None or f.empty:
                        continue
                    parts.append(f["순매수거래대금"].astype("float64").rename(col))
                if parts:
                    m = pd.concat(parts, axis=1)
                    block = m if block is None else pd.concat([block, m])
            if block is not None:
                block = block.fillna(0.0)
                block.index = block.index.astype(str)
                flow_new.append(block.rename_axis("code").reset_index().assign(date=d))


def flow_features_all(flows: pd.DataFrame, value_20d: pd.Series, mcap: pd.Series) -> pd.DataFrame:
    """flows: (date, code, net_*) 5일 블록. value_20d/mcap: (date, code) MultiIndex 시리즈. 반환: (date, code) 특성."""
    f = flows.sort_values(["code", "date"]).set_index(["date", "code"])
    v20 = value_20d.reindex(f.index).replace(0, np.nan)
    mc = mcap.reindex(f.index).replace(0, np.nan)
    g = f.groupby(level="code")
    out = pd.DataFrame(index=f.index)
    for col, nm in (("net_frg", "frg"), ("net_inst", "inst"), ("net_ind", "ind")):
        s = f[col]
        s4 = g[col].transform(lambda x: x.rolling(4, min_periods=4).sum())
        s12 = g[col].transform(lambda x: x.rolling(12, min_periods=12).sum())
        out[f"{nm}5_v"] = s / (v20 * 5)
        out[f"{nm}20_v"] = s4 / (v20 * 20)
        out[f"{nm}60_mc"] = s12 / mc
    pos = (f["net_frg"] > 0).astype(float)
    out["frg_pos_blocks4"] = pos.groupby(level="code").transform(lambda x: x.rolling(4, min_periods=1).sum())
    out["both_buy_block"] = ((f["net_frg"] > 0) & (f["net_inst"] > 0)).astype(float)
    return out.replace([np.inf, -np.inf], np.nan)


FLOW_FEATURES = ["frg5_v", "frg20_v", "frg60_mc", "inst5_v", "inst20_v", "inst60_mc",
                 "ind5_v", "ind20_v", "ind60_mc", "frg_pos_blocks4", "both_buy_block"]
