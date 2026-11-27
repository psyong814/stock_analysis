"""P2-3: 후보 중 5종목 선택 규칙 비교 (walk-forward picks 재사용).

선택 규칙: LGB 점수 높은 순 / 변동성 낮은 순 / 후보 전체 평균(무작위 선택의 기대값)
비중: 위험 기반(1% ÷ 2ATR, 상한 20%) 또는 동일비중 20%
"""
import numpy as np
import pandas as pd

import config

H = "x_T10_s0_t0"
pk = pd.read_parquet(config.REPORT_DIR / "p2_picks.parquet")
dates = np.sort(pk.date.unique())
coh = dates[::2]
per_year = len(coh) / ((coh[-1] - coh[0]) / np.timedelta64(365, "D"))
STR = ["과매도 -10~-25% + 저변동 + 회피", "과매도 -10~-25% + 저변동 + LGB≥50%",
       "과매도≤-10% + LGB 상위50%", "LGB 상위 10% + 저변동 + 회피", "과매도 5일≤-10%"]


def perf(r):
    eq = (1 + r).cumprod()
    return {"CAGR": eq.iloc[-1] ** (per_year / len(r)) - 1, "MDD": (eq / eq.cummax() - 1).min(),
            "누적": eq.iloc[-1] - 1}


rows = []
for s in STR:
    p = pk[(pk.strategy == s) & pk.date.isin(coh)].copy()
    p["w_risk"] = (0.01 / (2 * p.atr_pct)).clip(upper=0.2)
    for sel_name, key, asc in [("LGB 높은순", "rank_", False), ("변동성 낮은순", "atr_pct", True)]:
        top = p.sort_values(["date", key], ascending=[True, asc]).groupby("date").head(5)
        for wname in ("w_risk", "eq"):
            w = top["w_risk"] if wname == "w_risk" else 0.2
            r = (w * top[H]).groupby(top.date).sum().reindex(coh, fill_value=0)
            inv = (top["w_risk"] if wname == "w_risk" else pd.Series(0.2, index=top.index)).groupby(top.date).sum().reindex(coh, fill_value=0).mean()
            rows.append({"전략": s, "선택": sel_name, "비중": "위험기반" if wname == "w_risk" else "동일20%",
                         **perf(r), "평균투자비중": inv})
    # 후보 전체 평균 = 무작위로 5개 고르는 것의 기대값 (후보 n<5면 그만큼만 투자)
    g = p.groupby("date")
    r = (g[H].mean() * g.size().clip(upper=5) * 0.2).reindex(coh, fill_value=0)
    rows.append({"전략": s, "선택": "후보 평균(무작위)", "비중": "동일20%", **perf(r),
                 "평균투자비중": (g.size().clip(upper=5) * 0.2).reindex(coh, fill_value=0).mean()})

out = pd.DataFrame(rows)
fmt = out.copy()
for c in ["CAGR", "MDD", "누적", "평균투자비중"]:
    fmt[c] = fmt[c].map(lambda x: f"{x:+.1%}")
print(fmt.to_string(index=False))
(config.REPORT_DIR / "p2_selection.md").write_text("# P2 선택 규칙 비교\n\n" + fmt.to_markdown(index=False), encoding="utf-8")
