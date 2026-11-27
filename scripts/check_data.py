"""P0 데이터 품질 점검: 결측·이상치·상폐 포함 여부·유니버스 구성."""
import numpy as np
import pandas as pd

import config
from core.data_loader import fetch_listing, load_panel

p = load_panel()
lst = fetch_listing().set_index("code")
print(f"패널 {len(p):,}행 / {p.code.nunique()}종목 / 파일 {config.PANEL_PATH.stat().st_size/1e6:.0f}MB")
print(f"메모리 {p.memory_usage(deep=True).sum()/1e6:.0f}MB")

# 1) 결측·비정상 가격
bad = p[(p.close <= 0) | p.close.isna() | (p.high < p.low)]
print("비정상 가격 행:", len(bad))

# 2) 일간 수익률 이상치 (상하한가 ±30% 초과 → 수정주가 오류 의심)
p["ret"] = p.groupby("code", observed=True)["close"].pct_change()
ext = p[p.ret.abs() > 0.35]
print(f"|일수익률|>35% 행: {len(ext)}개, 종목 {ext.code.nunique()}개 (유니버스 내 {ext.in_universe.sum()}개)")
print(ext.nlargest(5, "ret")[["date", "code", "close", "ret", "in_universe"]].to_string(index=False))

# 3) 상폐 종목 포함 여부
p["status"] = p.code.astype(str).map(lst["status"])
u = p[p.in_universe]
print("유니버스 내 상폐 종목 수:", u[u.status == "delisted"].code.nunique(),
      "/ 전체 상폐", (lst.status == "delisted").sum())

# 4) 날짜 커버리지
last = p.groupby("code", observed=True).date.max()
listed_codes = lst.index[lst.status == "listed"]
stale = last[last.index.isin(listed_codes) & (last < pd.Timestamp(p.date.max()) - pd.Timedelta(days=10))]
print("상장 종목인데 최근 10일 데이터 없음(거래정지 추정):", len(stale))

# 5) 유니버스 총 표본 (5일 간격 샘플 기준 추정)
print(f"유니버스 종목-일 {u.shape[0]:,}개 → 5일 간격 샘플 약 {u.shape[0]//5:,}개")
