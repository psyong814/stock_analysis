"""KRX Open API 수집 (데이터셋 샘플 날짜만). 중단 후 재실행하면 이어서 받는다.

  .venv\\Scripts\\python.exe -m scripts.krx_openapi_collect
  .venv\\Scripts\\python.exe -m scripts.krx_openapi_collect --limit 4    # 처음 4개 날짜만 (점검용)
"""
import argparse
import logging
import sys

import pandas as pd

import config
from core import krx_openapi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    lg = logging.getLogger("core")
    lg.setLevel(logging.INFO)
    for h in (logging.FileHandler(config.LOG_DIR / "krx_openapi.log", encoding="utf-8"), logging.StreamHandler(sys.stdout)):
        h.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        lg.addHandler(h)
    if not krx_openapi.has_key():
        sys.exit("KRX_OPENAPI_KEY 가 .env 에 없습니다")
    dates = sorted(pd.to_datetime(pd.read_parquet(config.DATASET_PATH, columns=["date"])["date"].unique()))
    if args.limit:
        dates = dates[: args.limit]
    res = krx_openapi.collect(dates)
    d = pd.read_parquet(krx_openapi.DAILY_PATH) if krx_openapi.DAILY_PATH.exists() else pd.DataFrame()
    print(f"호출 {res['calls']}회 / 대상 {res['todo']}건, 중단: {res['stopped']}")
    if len(d):
        print(f"저장: {len(d):,}행, 날짜 {d.date.nunique()}개 ({d.date.min().date()} ~ {d.date.max().date()}), "
              f"시장별 {d.market.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
