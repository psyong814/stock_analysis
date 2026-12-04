"""월간 재학습: 새 데이터로 패턴(10개 그룹)·등급 모델·유사 사례집을 다시 만든다.

  .venv\\Scripts\\python.exe -m scripts.monthly_retrain                 # 전체 (시세 수집 포함, 약 1~1.5시간)
  .venv\\Scripts\\python.exe -m scripts.monthly_retrain --skip-collect  # 오늘 시세를 이미 받았으면
  .venv\\Scripts\\python.exe -m scripts.monthly_retrain --rollback      # 직전 백업으로 되돌리기

순서
  0. 백업   models/production.joblib, data/live/*  →  backups/<시각>/  (최근 3개 유지)
  1. 시세   scripts.collect_data (증분) + KOSPI 장기 시세
  2. 데이터 scripts.p1_build_dataset → data/dataset.parquet, shapes.npy  (특성·라벨, 20일 결과가 확정된 구간까지)
  3. 청산   scripts.p2_build_exits   → data/exits.parquet
  4. 학습   scripts.train_production  (그룹 번호는 이전 모델과 겹침이 최대가 되도록 정렬)
  5. 운영   scripts.build_live        (오늘 등급·그룹 자산·유사 사례집)
단계가 하나라도 실패하면 그 자리에서 멈추고 백업으로 자동 복구한다 (앱은 이전 모델로 계속 동작).

참고
  - KRX 사이트는 호출하지 않는다 (운영 경로는 FDR 시세만 사용).
  - 유사 사례 확률 보정표(reports/p2f_analog.parquet)는 그대로 쓴다. 다시 검증하려면 scripts.p2f_analog (약 17분) 후 이 스크립트 재실행.
  - 앱 서버는 켜 둔 채로 실행해도 된다: 파일이 바뀌면 다음 요청 때 자동으로 다시 읽는다.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from datetime import datetime

import joblib

import config
from core import analog, live
from core.recommend import MODEL_PATH

BACKUP_DIR = config.ROOT / "backups"
KEEP = 3
FILES = [MODEL_PATH, live.CS_PATH, live.ASSETS_PATH, live.FUND_PATH, analog.ANALOG_PATH]


def log(msg: str):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def backup() -> "Path":
    d = BACKUP_DIR / datetime.now().strftime("%Y%m%d_%H%M%S")
    d.mkdir(parents=True)
    for f in FILES:
        if f.exists():
            shutil.copy2(f, d / f.name)
    olds = sorted(p for p in BACKUP_DIR.iterdir() if p.is_dir())
    for p in olds[:-KEEP]:
        shutil.rmtree(p)
    return d


def restore(d) -> None:
    for f in FILES:
        src = d / f.name
        if src.exists():
            shutil.copy2(src, f)


def run(step: str, module: str, *args: str):
    log(f"▶ {step}  ({module})")
    t = time.time()
    r = subprocess.run([sys.executable, "-m", module, *args], cwd=config.ROOT)
    if r.returncode != 0:
        raise RuntimeError(f"{step} 실패 (exit {r.returncode})")
    log(f"✓ {step}  {time.time() - t:.0f}초")


def summary_before() -> dict:
    try:
        p = joblib.load(MODEL_PATH)
        return {"until": p.trained_until.date(), "names": dict(p.names)}
    except Exception:  # noqa: BLE001
        return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-collect", action="store_true", help="시세 수집 생략 (이미 오늘 받았을 때)")
    ap.add_argument("--rollback", action="store_true", help="가장 최근 백업으로 되돌리고 종료")
    a = ap.parse_args()

    if a.rollback:
        olds = sorted(p for p in BACKUP_DIR.iterdir() if p.is_dir()) if BACKUP_DIR.exists() else []
        if not olds:
            sys.exit("백업이 없습니다.")
        restore(olds[-1])
        log(f"복구 완료: {olds[-1].name}")
        return

    t0 = time.time()
    before = summary_before()
    bk = backup()
    log(f"백업: {bk}")
    try:
        if not a.skip_collect:
            run("1. 시세 수집", "scripts.collect_data")
            from core import index_timing
            index_timing.update_kospi()
        run("2. 학습 데이터 재생성", "scripts.p1_build_dataset")
        run("3. 청산 그리드 재계산", "scripts.p2_build_exits")
        run("4. 운영 모델 재학습", "scripts.train_production")
        run("5. 오늘 등급·자산·사례집", "scripts.build_live")
    except Exception as e:  # noqa: BLE001
        restore(bk)
        log(f"✗ {e} → 백업으로 복구했습니다. 앱은 이전 모델로 동작합니다.")
        sys.exit(1)

    after = summary_before()
    log(f"완료 ({(time.time() - t0) / 60:.0f}분). 학습 구간 끝: {before.get('until')} → {after.get('until')}")
    changed = {k: (before.get("names", {}).get(k), v) for k, v in after.get("names", {}).items() if before.get("names", {}).get(k) != v}
    if changed:
        log("그룹 이름 변경: " + ", ".join(f"G{k} {o}→{n}" for k, (o, n) in changed.items()))
    else:
        log("그룹 번호·이름 변경 없음")


if __name__ == "__main__":
    main()
