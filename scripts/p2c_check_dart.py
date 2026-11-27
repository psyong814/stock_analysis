"""DART 재무 데이터 점검: 커버리지, TTM 계산 검증(삼성전자), 분포."""
import pandas as pd

import config
from core import dart_data

raw = pd.read_parquet(dart_data.DART_DIR / "fin_raw.parquet").merge(
    dart_data.corp_codes()[["corp_code", "code"]], on="corp_code")
print("원자료", raw.shape, "| 계정별 행수", raw.acc.value_counts().to_dict())
fund = dart_data.fundamentals_table(raw)
print("재무표", fund.shape, "| 종목수", fund.code.nunique())
ds = pd.read_parquet(config.DATASET_PATH, columns=["code"])
uni = set(ds.code.astype(str))
print(f"데이터셋 종목 중 재무 보유: {len(uni & set(fund.code))}/{len(uni)}")
s = fund[fund.code == "005930"].tail(6)
cols = ["year", "q", "avail", "rev_ttm", "op_ttm", "ni_ttm", "equity", "liab"]
print("\n삼성전자 (조원):")
t = s[cols].copy()
for c in cols[3:]:
    t[c] = (t[c] / 1e12).round(1)
print(t.to_string(index=False))
