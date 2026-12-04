"""일일 갱신: 시세 증분 수집 → KOSPI 장기 시세 → 최신 등급·그룹 자산.

  .venv\\Scripts\\python.exe -m scripts.daily_update
(운영 모델 재학습은 월 1회 정도 scripts/train_production.py 로 별도 실행)
"""
import subprocess
import sys

import config
from core import index_timing, live, progress

if __name__ == "__main__":
    r = subprocess.run([sys.executable, "-m", "scripts.collect_data"], cwd=config.ROOT)
    if r.returncode != 0:
        sys.exit("시세 수집 실패")
    progress.stage("KOSPI 시세")
    index_timing.update_kospi()
    progress.stage("등급·그룹·사례 계산")
    cs = live.build_all()
    print(f"갱신 완료: 기준일 {cs.date.max().date()}, {len(cs)}종목")
