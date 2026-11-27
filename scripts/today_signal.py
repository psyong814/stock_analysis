"""오늘의 KOSPI 추세 타이밍 신호 (장 마감 후 실행 → 다음 거래일 행동).

  .venv\\Scripts\\python.exe -m scripts.today_signal            # 1배 모드(기본)
  .venv\\Scripts\\python.exe -m scripts.today_signal --lev 2    # 2배 모드 참고
  .venv\\Scripts\\python.exe -m scripts.today_signal --no-update  # 저장된 시세로만

※ 과거 데이터 기반 규칙의 출력이며 투자 자문이 아닙니다. 최종 판단과 책임은 사용자에게 있습니다.
"""
import argparse

import config
from core import index_timing as it


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lev", type=int, default=1, choices=[1, 2])
    ap.add_argument("--capital", type=float, default=10_000_000)
    ap.add_argument("--no-update", action="store_true")
    a = ap.parse_args()
    c = it.load_kospi() if a.no_update else it.update_kospi()
    s = it.current_signal(c, a.lev)
    asset = "KOSPI200 추종 ETF(1배)" if a.lev == 1 else "KOSPI200 레버리지 ETF(2배)"
    print(f"기준일 {s['date']}  KOSPI {s['close']:,.0f}")
    print(f"적용 규칙({s['date'].year}년, 작년까지 데이터로 선택): {s['rule']}  (샤프 {s['rule_sharpe']:.2f}, 차순위 {s['runner_up']})")
    if "ma" in s:
        print(f"  이동평균 {s['ma']:,.0f} → 매수 전환선 {s['buy_above']:,.0f} / 매도 전환선 {s['sell_below']:,.0f}")
        print(f"  전환까지 지수 {s['distance_to_switch']:+.1%} 필요")
    print(f"현재 상태: {s['state']}" + ("  ← 오늘 전환 신호!" if s["changed_today"] else ""))
    if s["state"].startswith("ON"):
        print(f"다음 거래일 행동: {asset} 보유 유지/매수 — {a.capital:,.0f}원 중 100%")
    else:
        print(f"다음 거래일 행동: {asset} 미보유(현금·MMF/CMA) 유지 — 전환선 회복 시 매수")
    print("최근 전환:", s["last_switches"])
    print("※ 과거 데이터 기반 규칙의 출력이며 투자 자문이 아닙니다.")


if __name__ == "__main__":
    main()
