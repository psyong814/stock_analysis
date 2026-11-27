"""운영(앱) 데이터: 최신일 전 종목 특성·등급, 그룹별 화면 자산(대표 패턴·수익 분포·유사 사례).

  build_all() 이 만드는 파일 (data/live/):
    cross_section.parquet : 최신 거래일 전 종목 특성 + 등급
    cluster_assets.joblib : 그룹 대표 패턴, 20일 수익 히스토그램, 유사 사례 검색용 임베딩
"""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

import config
from core.data_loader import fetch_listing, load_panel
from core.features import FEATURES, index_features, shape_vectors, stock_features
from core.recommend import H20, Production, grade_cross_section

LIVE_DIR = config.DATA_DIR / "live"
LIVE_DIR.mkdir(exist_ok=True)
CS_PATH = LIVE_DIR / "cross_section.parquet"
ASSETS_PATH = LIVE_DIR / "cluster_assets.joblib"
HIST_BINS = np.arange(-0.30, 0.3001, 0.02)


def build_cross_section(prod: Production) -> pd.DataFrame:
    cols = ["date", "code", "open", "high", "low", "close", "volume", "value", "mcap", "market", "in_universe"]
    panel = load_panel(cols)
    asof = panel["date"].max()
    idxf = index_features(pd.read_parquet(config.INDEX_PATH))
    markets = set(idxf.index.get_level_values(0))
    rows = []
    for code, d in panel.groupby("code", observed=True, sort=False):
        if d["date"].iloc[-1] != asof or len(d) < 260:
            continue                                            # 거래정지·상폐·신규상장(데이터 부족) 제외
        d = d.tail(320).reset_index(drop=True)
        mk = str(d["market"].iloc[0])
        ix = idxf.loc[mk].reindex(d["date"]) if mk in markets else None
        f, _ = stock_features(d, ix)
        r = f.iloc[-1].to_dict()
        r.update({"code": str(code), "date": asof, "close": float(d["close"].iloc[-1]), "mcap": float(d["mcap"].iloc[-1]),
                  "market": mk, "in_universe": bool(d["in_universe"].iloc[-1]),
                  "value_20d": float(d["value"].tail(20).mean()),
                  "change": float(d["close"].iloc[-1] / d["close"].iloc[-2] - 1),
                  "shape": shape_vectors(d["close"].to_numpy(), np.array([len(d) - 1]))[0].tolist()})
        rows.append(r)
    cs = pd.DataFrame(rows)
    cs = cs[cs[FEATURES].notna().sum(axis=1) >= len(FEATURES) - 2].reset_index(drop=True)
    g = grade_cross_section(prod, cs, ref=cs["in_universe"].to_numpy())
    names = fetch_listing().set_index("code")["name"]
    g["name"] = g["code"].map(names)
    g.to_parquet(CS_PATH, index=False)
    return g


def build_assets(prod: Production) -> dict:
    ds = pd.read_parquet(config.DATASET_PATH)
    shapes = np.load(config.SHAPES_PATH)
    emb64 = prod.km.embed(ds)
    cl = prod.km.km_.predict(emb64)               # KMeans는 학습 때와 같은 float64 입력 필요
    emb = emb64.astype("float32")                 # 유사 사례 검색용 저장은 float32
    del emb64
    assets = {"mean_shape": {}, "hist": {}, "cases": {}, "bins": HIST_BINS, "hstats": {}}
    h20 = (ds[H20] if H20 in ds else ds["ret20"] - config.ROUND_TRIP_COST).to_numpy()
    net = {h: (ds[f"ret{h}"] - config.ROUND_TRIP_COST).to_numpy() for h in (5, 10, 20)}
    for c in range(prod.km.k):
        m = cl == c
        sh = shapes[m]
        assets["mean_shape"][c] = np.nanmean(sh, axis=0).tolist()
        assets["hist"][c] = {}
        assets["hstats"][c] = {}
        for h, arr in net.items():
            v = arr[m]
            v = v[~np.isnan(v)]
            cnt, _ = np.histogram(np.clip(v, HIST_BINS[0], HIST_BINS[-1] - 1e-9), bins=HIST_BINS)
            assets["hist"][c][h] = cnt.tolist()
            assets["hstats"][c][h] = {"n": int(len(v)), "mean": float(v.mean()), "median": float(np.median(v)),
                                      "p_up": float((v > 0).mean()), "q10": float(np.quantile(v, .1)), "q90": float(np.quantile(v, .9))}
        mm = ds.loc[m, ["mae10", "mfe10"]]
        assets["hstats"][c]["mae"] = float(mm.mae10.median())
        assets["hstats"][c]["mfe"] = float(mm.mfe10.median())
        assets["hstats"][c]["years"] = {int(y): float(v) for y, v in
                                        pd.Series(net[20][m], index=ds.loc[m, "date"].dt.year).groupby(level=0).mean().items()}
        lab = m & ~np.isnan(h20)
        assets["cases"][c] = {
            "emb": emb[lab], "date": ds.loc[lab, "date"].to_numpy(), "code": ds.loc[lab, "code"].astype(str).to_numpy(),
            "h20": h20[lab].astype("float32"), "shape_idx": np.flatnonzero(lab)}
    assets["shapes"] = shapes.astype("float32")
    assets["fpath"] = forward_paths(ds, cl)
    assets["backtest"] = build_backtest()
    joblib.dump(assets, ASSETS_PATH)
    return assets


FWD_DAYS = 21
PATH_Q = (0.10, 0.25, 0.50, 0.75, 0.90)


def forward_paths(ds: pd.DataFrame, cl: np.ndarray, H: int = FWD_DAYS) -> dict:
    """그룹별 '오늘 이후 H일' 과거 가격 경로 분포 (패턴 그래프 뒤에 이어 그리는 용도).

    z  : log(종가[t+k]/종가[t]) / (최근 120일 로그종가 표준편차) — 패턴 그래프(z-정규화)와 같은 단위.
         그래프에서는 '오늘' 점에 이 값을 더해 이어 그린다.
    ret: 종가[t+k]/종가[t]-1 (비용 전, 종가 기준)
    각 k=1..H 에 대해 분위수(10/25/50/75/90%)와 평균.
    """
    L = config.SHAPE_LEN
    panel = load_panel(["date", "code", "close"])
    z = np.full((len(ds), H), np.nan, dtype="float32")
    r = np.full((len(ds), H), np.nan, dtype="float32")
    idx_by_code = ds.groupby(ds["code"].astype(str), sort=False).indices
    ds_dates = ds["date"].to_numpy()
    ks = np.arange(1, H + 1)
    for code, d in panel.groupby("code", observed=True, sort=False):
        rows = idx_by_code.get(str(code))
        if rows is None or len(d) < L:
            continue
        dates = d["date"].to_numpy()
        lc = np.log(d["close"].to_numpy("float64"))
        pos = np.searchsorted(dates, ds_dates[rows])
        ok = (pos < len(dates)) & (pos >= L - 1)
        ok[ok] &= dates[pos[ok]] == ds_dates[rows[ok]]
        rows, pos = rows[ok], pos[ok]
        c1 = np.concatenate([[0.0], np.cumsum(lc)])
        c2 = np.concatenate([[0.0], np.cumsum(lc * lc)])
        mean = (c1[pos + 1] - c1[pos + 1 - L]) / L
        sd = np.sqrt(np.maximum((c2[pos + 1] - c2[pos + 1 - L]) / L - mean * mean, 0))
        fut = pos[:, None] + ks[None, :]
        valid = fut < len(lc)
        dl = np.where(valid, lc[np.minimum(fut, len(lc) - 1)] - lc[pos][:, None], np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            z[rows] = np.where(sd[:, None] > 0, dl / sd[:, None], np.nan)
        r[rows] = np.expm1(dl)
    out = {}
    for c in np.unique(cl):
        m = cl == c
        zc, rc = z[m], r[m]
        keep = ~np.isnan(zc[:, -1])
        zc, rc = zc[keep], rc[keep]
        zq = np.nanquantile(zc, PATH_Q, axis=0)
        rq = np.nanquantile(rc, PATH_Q, axis=0)
        out[int(c)] = {"n": int(keep.sum()),
                       "z": {f"q{int(q * 100)}": zq[i].tolist() for i, q in enumerate(PATH_Q)},
                       "ret": {**{f"q{int(q * 100)}": rq[i].tolist() for i, q in enumerate(PATH_Q)},
                               "mean": np.nanmean(rc, axis=0).tolist(), "p_up": (rc > 0).mean(axis=0).tolist()}}
    return out


def build_backtest() -> dict:
    """P2-e walk-forward(2019~) 등급별 검증 결과 요약 — '백테스트' 화면용."""
    p = config.REPORT_DIR / "p2e_signals.parquet"
    if not p.exists():
        return {}
    s = pd.read_parquet(p)
    cost = config.ROUND_TRIP_COST
    s["r5n"] = s["ret5"] - cost
    out = {"by_grade": {}, "by_year": {}}
    for g, x in s.groupby("grade"):
        out["by_grade"][g] = {"n": int(len(x)), "share": float(len(x) / len(s)),
                              **{f"mean{h}": float(x[c].mean()) for h, c in ((5, "r5n"), (10, "x_T10_s0_t0"), (20, "x_T20_s0_t0"))},
                              **{f"pup{h}": float((x[c] > 0).mean()) for h, c in ((5, "r5n"), (10, "x_T10_s0_t0"), (20, "x_T20_s0_t0"))}}
    yt = s.groupby([s.date.dt.year, "grade"])["x_T20_s0_t0"].mean().unstack()
    yt["전체"] = s.groupby(s.date.dt.year)["x_T20_s0_t0"].mean()
    out["by_year"] = {int(y): {k: (None if pd.isna(v) else float(v)) for k, v in row.items()} for y, row in yt.iterrows()}
    out["period"] = f"{s.date.min().date()} ~ {s.date.max().date()}"
    return out


FUND_PATH = LIVE_DIR / "fundamentals.parquet"


def build_fundamentals(cs: pd.DataFrame):
    """DART 최근 공시 기준 재무·가치지표 (오늘 시점에 공개된 것만)."""
    from core import dart_data
    raw_path = dart_data.DART_DIR / "fin_raw.parquet"
    if not raw_path.exists():
        return
    raw = pd.read_parquet(raw_path).merge(dart_data.corp_codes()[["corp_code", "code"]], on="corp_code")
    f = dart_data.fundamentals_table(raw)
    asof = cs["date"].max()
    f = f[f.avail <= asof].sort_values(["code", "avail"]).groupby("code").tail(1)
    f = f.merge(cs[["code", "close", "mcap"]], on="code", how="inner")
    with np.errstate(all="ignore"):
        f["per"] = f.mcap / f.ni_ttm
        f["pbr"] = f.mcap / f.equity
        f["psr"] = f.mcap / f.rev_ttm
        f["roe"] = f.ni_ttm / f.equity
        f["op_margin"] = f.op_ttm / f.rev_ttm
        f["debt_ratio"] = f.liab / f.equity
        f["rev_growth"] = f.rev_ttm / f.rev_ttm_prev - 1
        f["op_growth"] = (f.op_ttm - f.op_ttm_prev) / f.op_ttm_prev.abs()
    f = f.replace([np.inf, -np.inf], np.nan)
    f.to_parquet(FUND_PATH, index=False)


def build_all():
    prod = Production.load()
    cs = build_cross_section(prod)
    build_assets(prod)
    build_fundamentals(cs)
    return cs
