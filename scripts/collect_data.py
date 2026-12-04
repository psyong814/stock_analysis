"""P0 데이터 수집 스크립트.

사용 예 (프로젝트 루트에서):
  .venv\\Scripts\\python.exe -m scripts.collect_data --limit 20      # 테스트: 20종목
  .venv\\Scripts\\python.exe -m scripts.collect_data                 # 전체 (최초 1회, 시간 소요)
  .venv\\Scripts\\python.exe -m scripts.collect_data --panel-only    # 수집 없이 패널/유니버스만 재생성

중단 후 다시 실행하면 이미 받은 종목은 증분만 받으므로 이어서 진행된다.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time

import pandas as pd
from tqdm import tqdm

import config
from core import data_loader as dl
from core import progress
from core.universe import add_universe_flags, universe_summary


CONSEC_FAIL = 5          # 연속 실패가 이만큼이면 인터넷 끊김으로 보고 연결 대기
NET_WAIT_MIN = 10        # 연결 대기 최대 시간(분). 넘으면 남은 종목은 건너뛰고 다음 단계로
SUMMARY_PATH = config.DATA_DIR / "update_summary.json"


def wait_for_network(log, done: int, total: int, fail: int) -> bool:
    """시세 서버에 다시 접속될 때까지 15초 간격으로 확인. 복구되면 True, NET_WAIT_MIN 분 넘으면 False."""
    if dl.network_ok():
        return True
    log.warning("시세 서버 접속 불가 → 인터넷 연결 대기 (최대 %d분)", NET_WAIT_MIN)
    t0 = time.time()
    progress.stage("인터넷 연결 대기", step=1, note=f"{done}/{total}종목에서 멈춤 · 실패 {fail}")
    while time.time() - t0 < NET_WAIT_MIN * 60:
        time.sleep(15)
        if dl.network_ok():
            log.info("인터넷 연결 복구 (%.0f초 대기)", time.time() - t0)
            progress.stage("시세 수집", total=total, step=1)
            progress.tick(done, fail)
            return True
    progress.stage("시세 수집", total=total, step=1)
    progress.tick(done, fail)
    return False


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

    summary = {"started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    if not args.panel_only:
        targets = listing if not args.limit else listing.head(args.limit)
        ok = empty = 0
        failed, gave_up = [], False
        t0 = time.time()
        consec = 0
        progress.stage("시세 수집", total=len(targets))
        for i, row in enumerate(tqdm(targets.itertuples(index=False), total=len(targets), desc="prices", mininterval=5)):
            if gave_up:                                        # 인터넷이 오래 끊김 → 나머지는 다음 갱신 때
                failed.append(row)
                continue
            try:
                n = dl.update_prices(row.code, row.status, full=args.full)
                ok += n > 0
                empty += n == 0
                consec = 0
            except Exception as e:
                failed.append(row)
                consec += 1
                log.warning("%s %s 실패: %s", row.code, row.name, str(e)[:160])
                if consec >= CONSEC_FAIL and not wait_for_network(log, i, len(targets), len(failed)):
                    gave_up = True
                    log.warning("인터넷 연결이 %d분 넘게 복구되지 않아 남은 종목은 이번 갱신에서 건너뜁니다.", NET_WAIT_MIN)
                if consec >= CONSEC_FAIL:
                    consec = 0
            time.sleep(config.REQUEST_SLEEP)
            if i % 10 == 9 or i == len(targets) - 1:
                progress.tick(i + 1, len(failed))
        # 실패 종목은 끝에서 한 번 더 (일시적 접속 오류 대부분 회복)
        retry = [r for r in failed if r.status == "listed"]
        failed = [r for r in failed if r.status != "listed"]
        if retry and dl.network_ok():
            progress.stage("실패 종목 재시도", total=len(retry), step=1)
            for j, row in enumerate(retry):
                try:
                    n = dl.update_prices(row.code, row.status, full=args.full)
                    ok += n > 0
                    empty += n == 0
                except Exception as e:
                    failed.append(row)
                    log.warning("%s %s 재시도 실패: %s", row.code, row.name, str(e)[:160])
                time.sleep(config.REQUEST_SLEEP)
                progress.tick(j + 1, len(failed))
        else:
            failed += retry
        log.info("가격 수집 완료: 성공 %d, 데이터없음 %d, 실패 %d (%.1f분)",
                 ok, empty, len(failed), (time.time() - t0) / 60)
        summary.update(ok=ok, empty=empty, failed=[{"code": r.code, "name": r.name} for r in failed],
                       gave_up=gave_up, minutes=round((time.time() - t0) / 60, 1))
        progress.stage("지수·패널 정리")
        dl.update_index()
        log.info("지수 수집 완료")

    panel = dl.build_panel(listing)
    panel = add_universe_flags(panel)
    panel.to_parquet(config.PANEL_PATH, index=False)
    log.info("패널: %d행, %d종목, 기간 %s ~ %s", len(panel), panel["code"].nunique(),
             panel["date"].min().date(), panel["date"].max().date())
    log.info("유니버스 연도별 일평균 종목 수:\n%s", universe_summary(panel).to_string())
    # 갱신 요약 (앱 사이드바 표시): 최신 거래일, 그 날짜 시세가 없는 상장 종목 수, 지수 최신일
    last = panel["date"].max()
    lastd = panel.groupby("code", observed=True)["date"].max()
    listed = set(listing.loc[listing.status == "listed", "code"])
    stale = [c for c, d in lastd.items() if c in listed and d < last]
    try:
        ix = pd.read_parquet(config.INDEX_PATH)
        idx_last = str(ix.loc[ix["index"] == "KOSPI", "date"].max().date())
    except Exception:  # noqa: BLE001
        idx_last = None
    summary.update(last_date=str(last.date()), n_stale=len(stale), index_last=idx_last,
                   finished=time.strftime("%Y-%m-%dT%H:%M:%S"))
    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
