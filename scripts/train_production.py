"""운영 모델 학습 + 최신 샘플일 기준 등급 점검.

  .venv\\Scripts\\python.exe -m scripts.train_production
"""
import warnings

import pandas as pd

import config
from core.data_loader import fetch_listing
from core.recommend import Production, explain, grade_cross_section, train
from scripts.p2_walkforward import load

warnings.filterwarnings("ignore")


def main():
    ds = load()
    try:
        prev = Production.load()                      # 그룹 번호를 이전 모델에 맞추기 위함
    except Exception:  # noqa: BLE001
        prev = None
    prod = train(ds, prev)
    prod.save()
    print(f"운영 모델 저장 (학습 ~{prod.trained_until.date()}), 회피군 {sorted(prod.avoid)}, 기대값+ 군집 {sorted(prod.good)}")
    if prev is not None:
        print("그룹 번호 정렬 (이전 모델과 겹침):", {f"G{k}": f"{v:.0%}" for k, v in sorted(prod.prev_overlap.items())})
        for c in sorted(prod.names):
            if prev.names.get(c) != prod.names[c]:
                print(f"  G{c} 이름 변경: {prev.names.get(c)} → {prod.names[c]}")
    print(prod.cluster_stats.assign(name=pd.Series(prod.names)).round(4).to_string())

    full = pd.read_parquet(config.DATASET_PATH)
    last = full.date.max()
    cs = full[full.date == last].reset_index(drop=True)
    g = grade_cross_section(prod, cs)
    print(f"\n최신 샘플일 {last.date()} 유니버스 {len(g)}종목 → 등급 분포 {g.grade.value_counts().to_dict()}")
    names = fetch_listing().set_index("code")["name"]
    for code in ("005930", "000660", "035720"):
        r = g[g.code.astype(str) == code]
        if r.empty:
            continue
        e = explain(r.iloc[0], prod)
        print(f"\n[{names.get(code, code)}] {e['action']}  | 그룹: {e['group']} (확신도 {e['match_confidence']:.0%}), 모델 순위 {e['model_rank']:.0%}")
        print("  근거:", e["reasons"])
    top = g[g.grade == "매수"].sort_values("rank_", ascending=False).head(5)
    print("\n매수 등급 상위 5:", [(names.get(str(c), c), round(r, 2)) for c, r in zip(top.code, top.rank_)])


if __name__ == "__main__":
    main()
