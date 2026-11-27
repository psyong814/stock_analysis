"""P2-b: 보유 종목 수(N)가 성과 안정성에 미치는 영향 (전체 유니버스, LGB 상위 10% 후보, 동일비중)."""
import numpy as np
import pandas as pd

import config
from scripts.p2b_universe_exposure import kospi_info, perf

H = "x_T10_s0_t0"
pk = pd.read_parquet(config.REPORT_DIR / "p2_picks.parquet")
pk = pk[pk.strategy == "LGB 상위 10%"]
k10, _ = kospi_info()
dates = np.sort(pk.date.unique())
rows = []
for N in (5, 10, 20, 40):
    for off in (0, 1):
        coh = dates[off::2]
        py = len(coh) / ((coh[-1] - coh[0]) / np.timedelta64(365, "D"))
        top = pk[pk.date.isin(coh)].sort_values(["date", "rank_"], ascending=[True, False]).groupby("date").head(N)
        r = top.groupby("date")[H].mean().reindex(coh, fill_value=0)
        k = pd.Series(k10.reindex(pd.DatetimeIndex(coh)).to_numpy(), index=coh).fillna(0)
        p, c = perf(r, py), perf(0.5 * k + 0.5 * r, py)
        rows.append({"보유 N": N, "시작": "짝" if off == 0 else "홀", "CAGR": p["CAGR"], "MDD": p["MDD"],
                     "변동성(연)": p["변동성(연)"], "코어위성50 CAGR": c["CAGR"]})
out = pd.DataFrame(rows)
fmt = out.copy()
for col in ["CAGR", "MDD", "변동성(연)", "코어위성50 CAGR"]:
    fmt[col] = fmt[col].map(lambda x: f"{x:+.1%}")
print(fmt.to_string(index=False))
(config.REPORT_DIR / "p2b_positions.md").write_text("# 보유 종목 수 영향\n\n" + fmt.to_markdown(index=False), encoding="utf-8")
