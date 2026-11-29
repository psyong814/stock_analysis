"""종목 추천/경고 엔진 (research.md §7-J, P2-e 검증 결과 기반).

등급 규칙 (P2-e walk-forward 2019~2026에서 검증된 그대로):
  - 회피: 학습 구간 '유니버스 대비 초과수익' 하위 3개 군집에 매칭, 또는 LightGBM 순위 하위 20%
  - 매수: 회피가 아니고, 매칭 군집의 학습 구간 20일 비용후 기대값 > 0, 그리고 LightGBM 순위 상위 30%
  - 중립: 나머지
표시 정책:
  - 회피 → 강한 경고 (검증: 20일 평균 −1.4%, 상승확률 37%, 8년 중 0년 평균 상회)
  - 매수 → 매수 추천 + 권장 보유 20거래일 + 목표/손절 참고치 (검증: 20일 평균 +1.8%, 8/8년 평균 상회)
  - 중립 → 관망 (보유 중이면 유지, 신규 진입은 매수 등급 대기)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

import config
from core.clustering import PatternModel, name_clusters
from core.features import FEATURES

MODEL_PATH = config.MODEL_DIR / "production.joblib"
H20 = "x_T20_s0_t0"

# P2-e 검증 구간(2019~2026) 등급별 통계 — 화면 근거로 표시 (reports/p2e_stock_timing.md)
VALIDATED = {
    "회피": {"ret20": -0.014, "med20": -0.049, "p_up20": 0.374, "years": "0/8", "mae": -0.089, "mfe": 0.085},
    "중립": {"ret20": -0.001, "med20": -0.017, "p_up20": 0.434, "years": "7/8", "mae": -0.052, "mfe": 0.053},
    "매수": {"ret20": 0.018, "med20": -0.001, "p_up20": 0.497, "years": "8/8", "mae": -0.062, "mfe": 0.078},
}
HOLD_DAYS = 20


@dataclass
class Production:
    km: PatternModel
    lgbm: lgb.LGBMRegressor
    names: dict
    avoid: set
    good: set
    cluster_stats: pd.DataFrame
    trained_until: pd.Timestamp
    feats: list = field(default_factory=lambda: FEATURES + ["cluster"])

    def save(self):
        joblib.dump(self, MODEL_PATH)

    @staticmethod
    def load() -> "Production":
        return joblib.load(MODEL_PATH)


def align_clusters(km: PatternModel, prev: PatternModel, X: pd.DataFrame) -> dict:
    """재학습 후 그룹 번호를 이전 모델과 최대한 같게 맞춘다 (KMeans 번호는 학습마다 임의로 붙음).

    같은 학습 데이터를 이전 모델로도 배정 → (새 군집 × 이전 군집) 겹침 표 → 헝가리안 매칭으로 겹침 최대화.
    새 군집 i 를 이전 번호 perm[i] 로 바꾼다. 반환: 매칭별 겹침 비율(새 군집 기준).
    """
    from scipy.optimize import linear_sum_assignment
    new = km.km_.labels_
    old = prev.predict(X)
    k = km.k
    M = np.zeros((k, k))
    np.add.at(M, (new, old), 1)
    r, c = linear_sum_assignment(-M)
    perm = np.empty(k, dtype=int)
    perm[r] = c
    km.km_.cluster_centers_ = km.km_.cluster_centers_[np.argsort(perm)]
    km.km_.labels_ = perm[new]
    return {int(perm[i]): float(M[i, perm[i]] / max(M[i].sum(), 1)) for i in range(k)}


def train(ds: pd.DataFrame, prev: "Production | None" = None) -> Production:
    """전체 데이터(라벨 확정 구간)로 운영 모델 학습. ds: scripts.p2_walkforward.load() 결과.
    prev 를 주면 그룹 번호를 이전 모델에 맞춰 정렬(prev_overlap 에 매칭 겹침 비율 기록)."""
    tr = ds[ds[H20].notna()].copy()
    km = PatternModel(k=10).fit(tr)
    overlap = align_clusters(km, prev.km, tr) if prev is not None else None
    tr["cluster"] = km.km_.labels_
    st = tr.groupby("cluster").agg(n=("ex10", "size"), ex10=("ex10", "mean"), h20=(H20, "mean"),
                                   p_up20=(H20, lambda s: (s > 0).mean()), h10=("x_T10_s0_t0", "mean"),
                                   mae=("mae10", "median"), mfe=("mfe10", "median"))
    avoid = set(st.ex10.nsmallest(3).index)
    good = set(st.index[st.h20 > 0]) - avoid
    prof = pd.DataFrame(km.zscores(tr), columns=FEATURES).groupby(tr["cluster"].to_numpy()).mean()   # 위치 기준 정렬 (인덱스 불일치 방지)
    names = name_clusters(prof)
    X = FEATURES + ["cluster"]
    sub = tr.sample(min(len(tr), 300_000), random_state=0)
    m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=31, min_child_samples=500,
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5, verbose=-1, random_state=0)
    m.fit(sub[X], sub["ex10"].clip(-0.3, 0.3), categorical_feature=["cluster"])
    prod = Production(km, m, names, avoid, good, st, tr.date.max())
    prod.prev_overlap = overlap
    return prod


def grade_cross_section(prod: Production, cs: pd.DataFrame, ref: np.ndarray | None = None) -> pd.DataFrame:
    """같은 날짜의 종목 특성(cs) → 종목별 등급.
    LGB 순위는 그날 '기준 집합'(ref=True, 기본: 전체) 안의 상대 순위. 기준 밖 종목(유동성 부족 등)은
    기준 집합 점수 분포에서의 위치로 순위를 매긴다."""
    cs = cs.copy()
    conf = prod.km.predict_with_confidence(cs)
    cs["cluster"], cs["cluster2"], cs["match_conf"] = conf["cluster"].to_numpy(), conf["cluster2"].to_numpy(), conf["confidence"].to_numpy()
    cs["score"] = prod.lgbm.predict(cs[prod.feats])
    ref = np.ones(len(cs), bool) if ref is None else np.asarray(ref, bool)
    ref_sorted = np.sort(cs.loc[ref, "score"].to_numpy())
    cs["rank_"] = np.searchsorted(ref_sorted, cs["score"].to_numpy(), side="right") / max(len(ref_sorted), 1)
    cs["avoid"] = cs.cluster.isin(prod.avoid) | (cs.rank_ < 0.2)
    cs["buy"] = ~cs.avoid & cs.cluster.isin(prod.good) & (cs.rank_ >= 0.7)
    cs["grade"] = np.where(cs.avoid, "회피", np.where(cs.buy, "매수", "중립"))
    cs["group_name"] = cs.cluster.map(prod.names)
    return cs


def explain(row: pd.Series, prod: Production, capital: float = 10_000_000) -> dict:
    """한 종목의 화면 표시용 추천 내용."""
    st = prod.cluster_stats.loc[row.cluster]
    v = VALIDATED[row.grade]
    reasons = []
    if row.cluster in prod.avoid:
        reasons.append(f"매칭 그룹 '{prod.names[row.cluster]}'은 과거 시장 대비 성과 하위 그룹")
    if row.rank_ < 0.2:
        reasons.append(f"모델 점수가 오늘 유니버스 하위 {max(0.01, row.rank_):.0%}")
    if row.grade == "매수":
        reasons.append(f"그룹 '{prod.names[row.cluster]}'의 과거 20일 기대값 {st.h20:+.1%} (비용 후)")
        reasons.append(f"모델 점수 상위 {max(0.01, 1 - row.rank_):.0%}")
    out = {
        "grade": row.grade, "group": prod.names[row.cluster], "group_id": int(row.cluster),
        "match_confidence": float(row.match_conf), "second_group": prod.names[row.cluster2],
        "model_rank": float(row.rank_), "reasons": reasons,
        "group_hist": {"n": int(st.n), "ret20": float(st.h20), "p_up20": float(st.p_up20), "ret10": float(st.h10),
                       "mae": float(st.mae), "mfe": float(st.mfe)},
        "validated": v,
    }
    if row.grade == "회피":
        out["action"] = "⚠️ 회피 경고: 신규 매수 자제, 보유 중이면 비중 축소·매도 검토"
    elif row.grade == "매수":
        per = capital / config.MAX_POSITIONS
        out["action"] = f"✅ 매수 추천: 다음 거래일 진입, 권장 보유 {HOLD_DAYS}거래일"
        out["plan"] = {"amount": per, "split": [0.4 * per, 0.3 * per, 0.3 * per], "hold_days": HOLD_DAYS,
                       "target_ref": float(row.close * (1 + v["mfe"])), "stop_ref": float(row.close * (1 + v["mae"] * 1.5)),
                       "note": "목표·손절은 과거 그룹의 20일 최대 상승/하락 중앙값 기반 참고치(손절은 1.5배 여유)"}
    else:
        out["action"] = "⏸ 중립(관망): 보유 중이면 유지, 신규 진입은 매수 등급이 될 때까지 대기"
    return out
