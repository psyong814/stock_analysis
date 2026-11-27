"""P2 예비 탐색: (1) 규칙 기반 조건, (2) LightGBM 순위 모델 상위 분위의 OOS 기대값.

검증 구간은 평가에만 사용. 결과는 '엣지가 존재할 가능성'을 보는 1차 탐색이며 최종 결론 아님.
"""
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

import config
from core.clustering import PatternModel
from core.features import FEATURES
from core.stats import COST, bootstrap_ci
from scripts.p1_cluster import load_split

warnings.filterwarnings("ignore")
train, test = load_split()
m = PatternModel.load(config.MODEL_DIR / "pattern_kmeans_k10_train.joblib")
train["cluster"] = m.km_.labels_
test["cluster"] = m.predict(test)


def ev(df, label=""):
    x = (df["tb_ret"] - COST).to_numpy()
    r10 = (df["ret10"] - COST).to_numpy()
    if len(x) < 50:
        return f"{label:<44} n={len(x):>6}  (표본 부족)"
    lo, hi = bootstrap_ci(x, n_boot=300)
    return (f"{label:<44} n={len(x):>6}  TB기대값 {x.mean():+.2%} [{lo:+.2%},{hi:+.2%}]  "
            f"목표도달 {(df.tb_outcome == 1).mean():.1%}  10일보유 {r10.mean():+.2%}")


print("=== (1) 규칙 기반 (학습 → 검증) ===")
rules = {
    "기준선(전체)": lambda d: d.index == d.index,
    "장기상승 + RSI(2)<10 (Connors)": lambda d: (d.ma_dist_200 > 0) & (d.ma200_slope > 0) & (d.rsi2 < 10),
    "장기상승 + 20일선 눌림(-5~0%) + 거래량 감소": lambda d: (d.ma_dist_200 > 0.05) & d.ma_dist_20.between(-0.05, 0) & (d.vol_ratio_5_60 < 0.8),
    "52주 고점 -5% 이내 + 상대강도 상위": lambda d: (d.dd_250 > -0.05) & (d.rs_120 > 0.2),
    "단기 과매도(5일 -10% 이하)": lambda d: d.r5 < -0.105,
    "단기 급등(5일 +15% 이상)": lambda d: d.r5 > 0.14,
    "저변동 + 볼린저 스퀴즈": lambda d: (d.bb_width < d.bb_width.quantile(0.1)),
}
for name, f in rules.items():
    print(ev(train[f(train)], "학습 | " + name))
    print(ev(test[f(test)], "검증 | " + name))

print("\n=== (2) LightGBM (특성 + 군집 + 레짐 → TB 수익률 회귀), 검증 구간 날짜별 상위 분위 ===")
X_cols = FEATURES + ["cluster", "idx_r20", "idx_r60", "idx_ma200_dist"]
mdl = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=500,
                        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5, verbose=-1, random_state=0)
y = (train["tb_ret"] - COST).clip(-0.3, 0.3)
mdl.fit(train[X_cols], y, categorical_feature=["cluster"])
test["score"] = mdl.predict(test[X_cols])
# 날짜별 순위(횡단면) → 분위
test["q"] = test.groupby("date")["score"].rank(pct=True)
for lo, hi, lab in [(0, .1, "하위 10%"), (.45, .55, "중간"), (.9, 1.01, "상위 10%"), (.95, 1.01, "상위 5%"), (.98, 1.01, "상위 2%")]:
    print(ev(test[(test.q > lo) & (test.q <= hi)], f"검증 | 점수 {lab}"))
top = test[test.q > 0.95]
print(ev(top[top.regime == 1], "검증 | 상위 5% & 상승장"))
print(ev(top[top.regime == 0], "검증 | 상위 5% & 하락장"))
yr = top.groupby(top.date.dt.year).apply(lambda d: (d.tb_ret - COST).mean())
print("검증 상위 5% 연도별 TB기대값:", {k: f"{v:+.2%}" for k, v in yr.items()})
imp = pd.Series(mdl.feature_importances_, index=X_cols).sort_values(ascending=False).head(10)
print("중요 특성 Top10:", list(imp.index))
