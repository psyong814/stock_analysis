"""패턴 클러스터링 모델 (P1): 이상치 클리핑 → 표준화 → PCA → KMeans.

학습 구간 데이터로만 fit 하고, 이후 구간·신규 종목은 predict 로 배정한다.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from core.features import FEATURES


class PatternModel:
    def __init__(self, k: int = 10, features: list[str] | None = None,
                 pca_var: float = 0.90, seed: int = 42):
        self.k = k
        self.features = list(features or FEATURES)
        self.pca_var = pca_var
        self.seed = seed

    # ------------------------------------------------------------ 전처리
    def _prep(self, X: pd.DataFrame) -> np.ndarray:
        A = X[self.features].to_numpy("float64")
        A = np.clip(A, self.lo_, self.hi_)
        A = np.where(np.isnan(A), self.med_, A)
        return self.scaler_.transform(A)

    def fit(self, X: pd.DataFrame) -> "PatternModel":
        A = X[self.features].to_numpy("float64")
        self.lo_ = np.nanpercentile(A, 1, axis=0)
        self.hi_ = np.nanpercentile(A, 99, axis=0)
        A = np.clip(A, self.lo_, self.hi_)
        self.med_ = np.nanmedian(A, axis=0)
        A = np.where(np.isnan(A), self.med_, A)
        self.scaler_ = StandardScaler().fit(A)
        Z = self.scaler_.transform(A)
        self.pca_ = PCA(n_components=self.pca_var, random_state=self.seed).fit(Z)
        P = self.pca_.transform(Z)
        self.km_ = KMeans(n_clusters=self.k, n_init=5, random_state=self.seed).fit(P)
        return self

    def embed(self, X: pd.DataFrame) -> np.ndarray:
        return self.pca_.transform(self._prep(X))

    def zscores(self, X: pd.DataFrame) -> np.ndarray:
        return self._prep(X)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.km_.predict(self.embed(X))

    def predict_with_confidence(self, X: pd.DataFrame) -> pd.DataFrame:
        """1위 군집, 2위 군집, 확신도(1 − d1/d2: 0=경계, 1=중심)."""
        D = self.km_.transform(self.embed(X))
        order = np.argsort(D, axis=1)
        d1 = D[np.arange(len(D)), order[:, 0]]
        d2 = D[np.arange(len(D)), order[:, 1]]
        return pd.DataFrame({"cluster": order[:, 0], "cluster2": order[:, 1],
                             "confidence": 1 - d1 / np.maximum(d2, 1e-12)}, index=X.index)

    # ------------------------------------------------------------ 저장
    def save(self, path: Path):
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> "PatternModel":
        return joblib.load(path)


# ---------------------------------------------------------------- 군집 이름
def name_clusters(profile: pd.DataFrame) -> dict[int, str]:
    """군집별 특성 z-평균(profile: index=cluster, columns=FEATURES)으로 사람이 읽을 이름 생성 (휴리스틱)."""
    names = {}
    for c, z in profile.iterrows():
        trend = (z["ma_dist_200"] + z["r120"] + z["ma200_slope"]) / 3
        short = (z["r20"] + z["ma_dist_20"]) / 2
        vol = (z["vol20"] + z["atr_pct"]) / 2
        if z["r5"] > 1.0 and z["vol_ratio_5_60"] > 1.0:
            n = "단기 급등·거래량 폭증"
        elif trend > 0.7 and z["dd_250"] > 0.5 and short > 0.3:
            n = "신고가 근접 강세"
        elif trend > 0.5 and short < -0.3:
            n = "상승추세 눌림목"
        elif trend > 0.5:
            n = "상승추세 진행"
        elif trend < -0.7 and short > 0.3:
            n = "하락 후 반등 시도"
        elif trend < -0.7 and short < -0.5:
            n = "하락 추세 가속"
        elif trend < -0.5:
            n = "하락 추세"
        elif vol < -0.6:
            n = "저변동 횡보"
        elif short > 0.5:
            n = "횡보 중 단기 상승"
        elif short < -0.5:
            n = "횡보 중 단기 하락"
        else:
            n = "중립 혼합"
        if vol > 1.0:
            n += " (고변동)"
        names[int(c)] = n
    # 중복 이름 구분
    seen: dict[str, int] = {}
    for c in sorted(names):
        base = names[c]
        seen[base] = seen.get(base, 0) + 1
        if list(names.values()).count(base) > 1:
            names[c] = f"{base} {chr(64 + seen[base])}"
    return names
