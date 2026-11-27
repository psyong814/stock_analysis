"""OpenDART 재무 데이터 (키 필요: .env 의 DART_API_KEY).

다중회사 주요계정 API(fnlttMultiAcnt, 호출당 최대 100개사)로 2015~ 분기/연간 주요 계정을 수집하고,
'공시 가능일' 지연을 적용해 point-in-time 가치·품질 특성을 만든다.

공시 가능일(보수적): 1분기 → 5/16, 반기 → 8/15, 3분기 → 11/15, 사업보고서 → 다음해 4/1
"""
from __future__ import annotations

import io
import logging
import os
import re
import time
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pandas as pd
import requests

import config

log = logging.getLogger(__name__)
DART_DIR = config.DATA_DIR / "dart"
DART_DIR.mkdir(exist_ok=True)
API = "https://opendart.fss.or.kr/api"
REPORTS = {"11013": ("Q1", 5, 16), "11012": ("Q2", 8, 15), "11014": ("Q3", 11, 15), "11011": ("Q4", 4, 1)}
ACCOUNTS = {"매출액": "rev", "영업이익": "op", "당기순이익": "ni", "자산총계": "assets",
            "부채총계": "liab", "자본총계": "equity"}


def has_key() -> bool:
    return bool(os.environ.get("DART_API_KEY"))


def _key() -> str:
    return os.environ["DART_API_KEY"]


def corp_codes(force: bool = False) -> pd.DataFrame:
    """종목코드(6자리) ↔ DART 고유번호(corp_code)."""
    path = DART_DIR / "corp_codes.parquet"
    if path.exists() and not force:
        return pd.read_parquet(path)
    r = requests.get(f"{API}/corpCode.xml", params={"crtfc_key": _key()}, timeout=60)
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        root = ET.fromstring(z.read(z.namelist()[0]))
    rows = [{"corp_code": e.findtext("corp_code"), "code": (e.findtext("stock_code") or "").strip(),
             "corp_name": e.findtext("corp_name")} for e in root.iter("list")]
    df = pd.DataFrame(rows)
    df = df[df.code.str.len() == 6].drop_duplicates("code")
    df.to_parquet(path, index=False)
    return df


def _norm(name) -> str:
    """'당기순이익(손실)', '영업이익 (손실)' → '당기순이익', '영업이익'."""
    return re.sub(r"\(.*?\)", "", str(name or "")).replace(" ", "")


def _amount(x) -> float:
    try:
        return float(str(x).replace(",", ""))
    except (TypeError, ValueError):
        return np.nan


def fetch_multi(corp_list: list[str], year: int, reprt: str) -> list[dict]:
    params = {"crtfc_key": _key(), "corp_code": ",".join(corp_list), "bsns_year": str(year), "reprt_code": reprt}
    for i in range(config.REQUEST_RETRIES):
        try:
            r = requests.get(f"{API}/fnlttMultiAcnt.json", params=params, timeout=60)
            j = r.json()
            if j.get("status") == "000":
                return j.get("list", [])
            if j.get("status") == "013":          # 조회 데이터 없음
                return []
            if j.get("status") == "020":          # 요청 제한 초과
                raise RuntimeError("DART 일일 요청 한도 초과 — 내일 이어서 실행하세요")
            log.warning("DART %s %s: %s", year, reprt, j.get("message"))
            return []
        except RuntimeError:
            raise
        except Exception as e:
            time.sleep(2 * (i + 1))
            err = e
    raise RuntimeError(err)


def collect(codes: list[str], years=range(2014, 2027)):
    """주요 계정 수집 → data/dart/fin_raw.parquet (재실행 시 받은 (연도,보고서)는 건너뜀)."""
    cc = corp_codes()
    cc = cc[cc.code.isin(codes)]
    raw_path = DART_DIR / "fin_raw.parquet"
    done = set()
    frames = []
    if raw_path.exists():
        old = pd.read_parquet(raw_path)
        frames.append(old)
        done = set(zip(old.year, old.reprt))
    batches = [cc.corp_code.tolist()[i:i + 100] for i in range(0, len(cc), 100)]
    for y in years:
        for rc in REPORTS:
            if (y, rc) in done:
                continue
            rows = []
            for b in batches:
                for it in fetch_multi(b, y, rc):
                    nm = _norm(it.get("account_nm"))
                    if nm not in ACCOUNTS:
                        continue
                    rows.append({"corp_code": it["corp_code"], "year": y, "reprt": rc, "fs_div": it.get("fs_div"),
                                 "acc": ACCOUNTS[nm],
                                 "amt": _amount(it.get("thstrm_amount")),
                                 "amt_cum": _amount(it.get("thstrm_add_amount"))})
                time.sleep(0.3)
            if rows:
                frames.append(pd.DataFrame(rows))
                pd.concat(frames, ignore_index=True).to_parquet(raw_path, index=False)
            log.info("DART %d %s: %d행", y, rc, len(rows))
    raw = pd.concat(frames, ignore_index=True)
    return raw.merge(cc[["corp_code", "code"]], on="corp_code", how="left")


def fundamentals_table(raw: pd.DataFrame) -> pd.DataFrame:
    """(code, avail_date)별 TTM 손익·최근 재무상태. 연결(CFS) 우선, 없으면 별도(OFS)."""
    raw = raw.copy()
    raw["pri"] = (raw.fs_div != "CFS").astype(int)
    raw = raw.sort_values("pri").drop_duplicates(["code", "year", "reprt", "acc"])
    q = {"11013": 1, "11012": 2, "11014": 3, "11011": 4}
    raw["q"] = raw.reprt.map(q)
    # 손익: 연초부터 누적 (사업보고서는 amt가 연간, 분기는 amt_cum 우선)
    raw["cum"] = np.where(raw.q == 4, raw.amt, raw.amt_cum.fillna(raw.amt))
    wide_cum = raw.pivot_table(index=["code", "year", "q"], columns="acc", values="cum", aggfunc="first")
    wide_bs = raw.pivot_table(index=["code", "year", "q"], columns="acc", values="amt", aggfunc="first")
    out = wide_bs[[c for c in ("assets", "liab", "equity") if c in wide_bs]].copy()
    for a in ("rev", "op", "ni"):
        if a not in wide_cum:
            continue
        cur = wide_cum[a]
        annual_prev = cur.xs(4, level="q").rename(lambda y: y + 1, level="year") if 4 in cur.index.get_level_values("q") else None
        prev_same = cur.rename(lambda y: y + 1, level="year")
        ttm = []
        for (code, y, qq), v in cur.items():
            if qq == 4:
                ttm.append(v)
            else:
                a_prev = annual_prev.get((code, y), np.nan) if annual_prev is not None else np.nan
                p_same = prev_same.get((code, y, qq), np.nan)
                ttm.append(v + a_prev - p_same)
        out[f"{a}_ttm"] = pd.Series(ttm, index=cur.index)
        out[f"{a}_ttm_prev"] = out[f"{a}_ttm"].rename(lambda y: y + 1, level="year").reindex(out.index)
    out = out.reset_index()
    # 공시 가능일
    m = {1: (5, 16), 2: (8, 15), 3: (11, 15), 4: (4, 1)}
    out["avail"] = [pd.Timestamp(y + (1 if qq == 4 else 0), *m[qq]) for y, qq in zip(out.year, out.q)]
    return out.sort_values(["code", "avail"])


def value_features(fund: pd.DataFrame, code: str, dates: pd.DatetimeIndex, mcap: pd.Series) -> pd.DataFrame:
    f = fund[fund.code == code].set_index("avail").sort_index()
    out = pd.DataFrame(index=dates)
    if f.empty:
        return out
    f = f[~f.index.duplicated(keep="last")].reindex(dates, method="ffill")   # 공시 가능일 이후만 사용
    mc = mcap.reindex(dates)
    eq = f.get("equity")
    with np.errstate(all="ignore"):
        out["bp"] = eq / mc                                    # 1/PBR
        out["ep"] = f.get("ni_ttm") / mc                       # 1/PER
        out["sp"] = f.get("rev_ttm") / mc                      # 1/PSR
        out["roe"] = f.get("ni_ttm") / eq
        out["op_margin"] = f.get("op_ttm") / f.get("rev_ttm")
        out["debt_ratio"] = f.get("liab") / eq
        out["rev_growth"] = f.get("rev_ttm") / f.get("rev_ttm_prev") - 1
        out["op_growth"] = (f.get("op_ttm") - f.get("op_ttm_prev")) / f.get("op_ttm_prev").abs()
        out["neg_equity"] = (eq <= 0).astype(float)
    return out.replace([np.inf, -np.inf], np.nan)


VALUE_FEATURES = ["bp", "ep", "sp", "roe", "op_margin", "debt_ratio", "rev_growth", "op_growth", "neg_equity"]
