"""P2-c: KRX(실제 시총·수급) / DART(재무) 수집 → 샘플별 추가 특성 data/extra_features.parquet.

  .venv\\Scripts\\python.exe -m scripts.p2c_collect_extra --krx --dart     # 수집 + 특성 생성
  .venv\\Scripts\\python.exe -m scripts.p2c_collect_extra --features-only  # 특성만 재생성

자격증명은 .env (KRX_ID, KRX_PW, DART_API_KEY). 없는 쪽은 건너뛴다. 중단 후 재실행하면 이어서 받는다.
"""
from __future__ import annotations

import argparse
import logging
import sys

import numpy as np
import pandas as pd
from tqdm import tqdm

import config
from core import dart_data, krx_data
from core.data_loader import fetch_listing, load_panel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--krx", action="store_true")
    ap.add_argument("--dart", action="store_true")
    ap.add_argument("--features-only", action="store_true")
    args = ap.parse_args()
    # 루트 로거는 건드리지 않음 (pykrx 내부 logging.info 호출이 루트 INFO에서 포맷 오류를 냄)
    fmt = logging.Formatter("%(asctime)s %(message)s")
    hs = [logging.FileHandler(config.LOG_DIR / "collect_extra.log", encoding="utf-8"), logging.StreamHandler(sys.stdout)]
    for h in hs:
        h.setFormatter(fmt)
    for name in ("extra", "core"):
        lg = logging.getLogger(name)
        lg.setLevel(logging.INFO)
        for h in hs:
            lg.addHandler(h)
    log = logging.getLogger("extra")

    ds = pd.read_parquet(config.DATASET_PATH, columns=["date", "code"])
    ds["code"] = ds.code.astype(str)
    sample_dates = sorted(pd.to_datetime(ds.date.unique()))
    panel = load_panel(["date", "code", "value", "mcap"])
    panel["code"] = panel.code.astype(str)
    calendar = pd.DatetimeIndex(sorted(panel.date.unique()))

    if args.krx and not args.features_only:
        if not krx_data.has_login():
            log.error("KRX_ID/KRX_PW 가 .env 에 없습니다 — KRX 수집 건너뜀")
        else:
            krx_data.collect_by_dates(sample_dates, calendar)
            log.info("KRX 수집 완료")

    if args.dart and not args.features_only:
        if not dart_data.has_key():
            log.error("DART_API_KEY 가 .env 에 없습니다 — DART 수집 건너뜀")
        else:
            dart_data.collect(fetch_listing().code.tolist())
            log.info("DART 수집 완료")

    # ---------------- 특성 생성 (데이터셋 샘플 행 기준)
    keys = pd.MultiIndex.from_frame(ds[["date", "code"]])
    panel["value_20d"] = panel.groupby("code")["value"].transform(lambda s: s.rolling(20, min_periods=20).mean())
    p = panel.set_index(["date", "code"])
    out = pd.DataFrame(index=keys)
    out["mcap_approx"] = p["mcap"].reindex(keys).to_numpy()

    from core import krx_openapi                      # 공식 KRX Open API 수집분 (scripts/krx_openapi_collect.py)
    if krx_openapi.DAILY_PATH.exists():
        cap = pd.read_parquet(krx_openapi.DAILY_PATH).drop_duplicates(["date", "code"]).set_index(["date", "code"])
        out["mcap_true"] = cap["mcap"].reindex(keys).to_numpy()
    else:
        out["mcap_true"] = np.nan
    mcap_use = out["mcap_true"].fillna(out["mcap_approx"])

    if krx_data.FLOW_PATH.exists():
        flows = pd.read_parquet(krx_data.FLOW_PATH).drop_duplicates(["date", "code"])
        allkeys = pd.MultiIndex.from_frame(flows[["date", "code"]])
        mc_all = pd.Series(mcap_use.to_numpy(), index=keys).reindex(allkeys)
        ff = krx_data.flow_features_all(flows, p["value_20d"], mc_all)
        out = out.join(ff, how="left")

    raw_path = dart_data.DART_DIR / "fin_raw.parquet"
    if raw_path.exists():
        raw = pd.read_parquet(raw_path).merge(dart_data.corp_codes()[["corp_code", "code"]], on="corp_code")
        fund = dart_data.fundamentals_table(raw)
        mser = pd.Series(mcap_use.to_numpy(), index=keys)
        vf = []
        for code, g in tqdm(ds.groupby("code", sort=False), desc="value", mininterval=10):
            sd = pd.DatetimeIndex(sorted(g.date))
            mc = mser.xs(code, level="code").reindex(sd)
            v = dart_data.value_features(fund, code, sd, mc)
            v["code"] = code
            vf.append(v.reset_index(names="date"))
        vf = pd.concat(vf, ignore_index=True).set_index(["date", "code"])
        out = out.join(vf, how="left")

    out = out.reset_index()
    num = out.columns.difference(["date", "code"])
    out[num] = out[num].astype("float32")
    out.to_parquet(config.DATA_DIR / "extra_features.parquet", index=False)
    cov = out[num].notna().mean().sort_values()
    log.info("추가 특성 %s, 결측 아닌 비율:\n%s", out.shape, cov.round(3).to_string())
    both = out.dropna(subset=["mcap_true", "mcap_approx"])
    if len(both):
        ratio = (both.mcap_approx / both.mcap_true)
        log.info("근사 시총 / 실제 시총 비율: 중앙 %.3f, 10%% %.3f, 90%% %.3f, |오차|>30%% 비중 %.1f%%",
                 ratio.median(), ratio.quantile(.1), ratio.quantile(.9), (abs(ratio - 1) > .3).mean() * 100)


if __name__ == "__main__":
    main()
