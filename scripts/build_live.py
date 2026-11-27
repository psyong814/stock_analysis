"""최신 거래일 등급·그룹 자산 생성 (앱이 읽는 data/live/*).

  .venv\\Scripts\\python.exe -m scripts.build_live
"""
import time
import warnings

from core import live

warnings.filterwarnings("ignore")

if __name__ == "__main__":
    t0 = time.time()
    cs = live.build_all()
    uni = cs[cs.in_universe]
    print(f"기준일 {cs.date.max().date()}: 전체 {len(cs)}종목, 유니버스 {len(uni)}종목, "
          f"등급 {uni.grade.value_counts().to_dict()} ({time.time()-t0:.0f}초)")
