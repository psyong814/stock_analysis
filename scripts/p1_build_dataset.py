"""P1-1: 패널 → 학습 데이터셋(특성 + 라벨) + 형태 벡터.

  .venv\\Scripts\\python.exe -m scripts.p1_build_dataset
출력: data/dataset.parquet, data/shapes.npy (행 순서 동일)
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from tqdm import tqdm

import config
from core.data_loader import fetch_listing, load_panel
from core.features import FEATURES, INDEX_COLS, index_features, shape_vectors, stock_features
from core.labels import stock_labels


def main():
    t0 = time.time()
    cols = ["date", "code", "open", "high", "low", "close", "volume", "value", "mcap", "market", "in_universe"]
    panel = load_panel(cols)
    status = fetch_listing().set_index("code")["status"]
    idxf = index_features(pd.read_parquet(config.INDEX_PATH))

    # 전 종목 공통 거래일 번호 → 5일 간격 샘플 위치를 종목 간에 맞춤
    cal = pd.Index(sorted(panel["date"].unique()))
    day_no = pd.Series(np.arange(len(cal)), index=cal)

    frames, shapes = [], []
    for code, d in tqdm(panel.groupby("code", observed=True, sort=False), desc="stocks", mininterval=5):
        d = d.reset_index(drop=True)
        dn = day_no.reindex(d["date"]).to_numpy()
        sample = d["in_universe"].to_numpy() & (dn % config.SAMPLE_STEP == 0)
        if not sample.any():
            continue
        market = str(d["market"].iloc[0])
        idx = idxf.loc[market].reindex(d["date"]) if market in idxf.index.get_level_values(0) else None

        feats, atr_s = stock_features(d, idx)
        labs = stock_labels(d, atr_s, delisted=(status.get(str(code)) == "delisted"))
        rows = np.flatnonzero(sample)

        out = pd.concat([d.loc[rows, ["date", "code", "market", "close", "mcap"]],
                         feats.iloc[rows], labs.iloc[rows]], axis=1)
        if idx is not None:
            for c_ in INDEX_COLS:
                out[c_] = idx[c_].to_numpy()[rows]
        frames.append(out)
        shapes.append(shape_vectors(d["close"].to_numpy(), rows))

    ds = pd.concat(frames, ignore_index=True)
    shp = np.vstack(shapes)
    for c_ in FEATURES + ["mcap"]:
        ds[c_] = ds[c_].astype("float32")
    ds["code"] = ds["code"].astype(str)
    ds["market"] = ds["market"].astype(str)
    ds.to_parquet(config.DATASET_PATH, index=False)
    np.save(config.SHAPES_PATH, shp)

    lab_ok = ds["tb_ret"].notna()
    print(f"데이터셋 {len(ds):,}행 × {ds.shape[1]}열, 형태 {shp.shape}, {time.time()-t0:.0f}초")
    print(f"라벨 유효 {lab_ok.mean():.1%}, 상폐로 잘린 라벨 {ds['truncated'].fillna(False).astype(bool).sum():,}개")
    print("특성 결측률 상위:\n", ds[FEATURES].isna().mean().sort_values(ascending=False).head(5).round(4).to_string())
    print("\n라벨 요약 (유효 행):")
    v = ds[lab_ok]
    print(f"  ret10 평균 {v.ret10.mean():+.2%}, 상승비율 {(v.ret10 > 0).mean():.1%}")
    print(f"  TB 목표 {(v.tb_outcome == 1).mean():.1%} / 손절 {(v.tb_outcome == -1).mean():.1%} / 만료 {(v.tb_outcome == 0).mean():.1%}, "
          f"TB 평균 {v.tb_ret.mean():+.2%} (비용 후 {v.tb_ret.mean() - config.ROUND_TRIP_COST:+.2%})")


if __name__ == "__main__":
    main()
