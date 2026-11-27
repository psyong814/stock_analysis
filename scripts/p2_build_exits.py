"""P2-1: 데이터셋 샘플별 청산 규칙 그리드 수익률 → data/exits.parquet (date, code 키)."""
import time

import numpy as np
import pandas as pd
from tqdm import tqdm

import config
from core.data_loader import fetch_listing, load_panel
from core.features import atr
from core.labels import exit_grid

EXITS_PATH = config.DATA_DIR / "exits.parquet"


def main():
    t0 = time.time()
    panel = load_panel(["date", "code", "open", "high", "low", "close", "in_universe"])
    status = fetch_listing().set_index("code")["status"]
    cal = pd.Index(sorted(panel["date"].unique()))
    day_no = pd.Series(np.arange(len(cal)), index=cal)
    frames = []
    for code, d in tqdm(panel.groupby("code", observed=True, sort=False), desc="exits", mininterval=10):
        d = d.reset_index(drop=True)
        sample = d["in_universe"].to_numpy() & (day_no.reindex(d["date"]).to_numpy() % config.SAMPLE_STEP == 0)
        if not sample.any():
            continue
        a = atr(d["high"].astype("float64"), d["low"].astype("float64"), d["close"].astype("float64"))
        g = exit_grid(d, a, delisted=(status.get(str(code)) == "delisted"))
        rows = np.flatnonzero(sample)
        out = g.iloc[rows].copy()
        out.insert(0, "code", str(code))
        out.insert(0, "date", d["date"].to_numpy()[rows])
        frames.append(out)
    ex = pd.concat(frames, ignore_index=True)
    ex.to_parquet(EXITS_PATH, index=False)
    print(f"exits {ex.shape}, {time.time()-t0:.0f}초")


if __name__ == "__main__":
    main()
