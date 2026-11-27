"""군집별 사후 수익 통계 (research.md §6-1). 모든 수익률은 비용 차감(net) 기준으로 보고한다."""
from __future__ import annotations

import numpy as np
import pandas as pd

import config

COST = config.ROUND_TRIP_COST
# 5일 간격 샘플 + 10일 보유 → 인접 샘플 라벨이 겹침. 표준오차 계산 시 유효 표본 = n / 2 로 보수적 보정.
OVERLAP = config.LABEL["tb_horizon"] / config.SAMPLE_STEP


def summarize(df: pd.DataFrame) -> pd.Series:
    tb = df["tb_ret"] - COST
    r10 = df["ret10"] - COST
    n = len(df)
    n_eff = max(n / OVERLAP, 1)
    return pd.Series({
        "n": n,
        "p_up10": (r10 > 0).mean(),             # 10일 보유 후 비용 차감 수익 > 0
        "mean10": r10.mean(),
        "med10": r10.median(),
        "q10_10": r10.quantile(0.10),
        "q90_10": r10.quantile(0.90),
        "p_tb_win": (df["tb_outcome"] == 1).mean(),
        "p_tb_loss": (df["tb_outcome"] == -1).mean(),
        "tb_mean": tb.mean(),                    # 트리플 배리어 규칙 기대값(비용 후)
        "tb_t": tb.mean() / (tb.std(ddof=1) / np.sqrt(n_eff)) if n > 2 else np.nan,
        "mfe_med": df["mfe10"].median(),
        "mae_med": df["mae10"].median(),
        "mae_q25": df["mae10"].quantile(0.25),   # 손절폭 후보 (75%가 이보다 덜 빠짐)
        "mfe_q75": df["mfe10"].quantile(0.75),   # 목표가 후보
    })


def cluster_stats(df: pd.DataFrame, col: str = "cluster") -> pd.DataFrame:
    base = summarize(df)
    out = df.groupby(col).apply(summarize, include_groups=False)
    out["ex_tb"] = out["tb_mean"] - base["tb_mean"]          # 전체 평균 대비 초과
    out["ex_p_up10"] = out["p_up10"] - base["p_up10"]
    out.loc["ALL"] = base
    return out


def bootstrap_ci(x: np.ndarray, n_boot: int = 500, block: int = 2, seed: int = 0) -> tuple[float, float]:
    """단순 블록 부트스트랩 95% CI (겹침 보정 대략치)."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    nb = max(len(x) // block, 1)
    means = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, nb, nb)[:, None] * block + np.arange(block)
        means[i] = x[np.minimum(idx.ravel(), len(x) - 1)].mean()
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))
