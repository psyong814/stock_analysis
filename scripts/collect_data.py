"""P0 데이터 수집 스크립트.

사용 예 (프로젝트 루트에서):
  .venv\\Scripts\\python.exe -m scripts.collect_data --limit 20      # 테스트: 20종목
  .venv\\Scripts\\python.exe -m scripts.collect_data                 # 전체 (최초 1회, 시간 소요)
  .venv\\Scripts\\python.exe -m scripts.collect_data --panel-only    # 수집 없이 패널/유니버스만 재생성

중단 후 다시 실행하면 이미 받은 종목은 증분만 받으므로 이어서 진행된다.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time

from tqdm import tqdm

import config
from core import data_loader as dl
from core import progress
from core.universe import add_universe_flags, universe_summary


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(config.LOG_DIR / "collect.log", encoding="utf-8"),
                  logging.StreamHandler(sys.stdout)],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="앞에서 N개 종목만 (테스트용)")
    ap.add_argument("--full", action="store_true", help="기존 파일 무시하고 전체 재수집")
    ap.add_argument("--refresh-listing", action="store_true", help="종목 목록 새로 받기")
    ap.add_argument("--panel-only", action="store_true", help="수집 생략, 패널만 재생성")
    args = ap.parse_args()
    setup_logging()
    log = logging.getLogger("collect")

    listing = dl.fetch_listing(force=args.refresh_listing or not dl.LISTING_PATH.exists())
    log.info("종목 목록: %d개 (상장 %d / 상폐 %d)", len(listing),
             (listing.status == "listed").sum(), (listing.status == "delisted").sum())

    if not args.panel_only:
        targets = listing if not args.limit else listing.head(args.limit)
        ok = empty = fail = 0
        t0 = time.time()
        progress.stage("시세 수집", total=len(targets))
        for i, row in enumerate(tqdm(targets.itertuples(index=False), total=len(targets), desc="prices", mininterval=5)):
            try:
                n = dl.update_prices(row.code, row.status, full=args.full)
                ok += n > 0
                empty += n == 0
            except Exception as e:
                fail += 1
                log.warning("%s %s 실패: %s", row.code, row.name, e)
            time.sleep(config.REQUEST_SLEEP)
            if i % 10 == 9 or i == len(targets) - 1:
                progress.tick(i + 1, fail)
        log.info("가격 수집 완료: 성공 %d, 데이터없음 %d, 실패 %d (%.1f분)",
                 ok, empty, fail, (time.time() - t0) / 60)
        progress.stage("지수·패널 정리")
        dl.update_index()
        log.info("지수 수집 완료")

    panel = dl.build_panel(listing)
    panel = add_universe_flags(panel)
    panel.to_parquet(config.PANEL_PATH, index=False)
    log.info("패널: %d행, %d종목, 기간 %s ~ %s", len(panel), panel["code"].nunique(),
             panel["date"].min().date(), panel["date"].max().date())
    log.info("유니버스 연도별 일평균 종목 수:\n%s", universe_summary(panel).to_string())


if __name__ == "__main__":
    main()
