"""유사 사례(아날로그) 예측: 오늘까지의 모양·상황이 가장 비슷했던 과거 사례 K개가 이후 실제로 어떻게 움직였나.

검증: scripts/p2f_analog.py (walk-forward, 매년 그 이전 사례만 사용).
사례집(data/live/analog.joblib):
  emb   : 모양(120일 z-정규화 40점 → PCA 16) + 맥락 특성 18개(분위 클립·표준화), 블록 균형
  fz/fr : 각 사례의 이후 1~21일 경로 (z 단위 / 종가 수익률)
  h20/ex20 : 20일 보유(다음날 시가 진입, 비용 후) 수익 / 같은 날 유니버스 대비 초과
"""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

import config

ANALOG_PATH = config.DATA_DIR / "live" / "analog.joblib"
CTX = ["r5", "r20", "r60", "r250", "vol20", "atr_pct", "ma_dist_20", "ma_dist_60", "ma_dist_200", "ma200_slope",
       "pos_250", "dd_250", "rsi14", "bb_pctb", "vol_ratio_5_60", "value_ratio_20_120", "rs_60", "rs_120"]
N_PC = 16
K = 200
H20 = "x_T20_s0_t0"


class Embedder:
    def fit(self, shapes: np.ndarray, ctx: np.ndarray) -> "Embedder":
        self.pca = PCA(n_components=N_PC, random_state=0).fit(shapes[::3])
        a = self.pca.transform(shapes)
        self.s = float(np.sqrt((a ** 2).sum(axis=1).mean()))
        self.lo, self.hi = np.nanquantile(ctx, 0.01, axis=0), np.nanquantile(ctx, 0.99, axis=0)
        c = np.clip(ctx, self.lo, self.hi)
        self.mu, self.sd = np.nanmean(c, axis=0), np.nanstd(c, axis=0) + 1e-9
        return self

    def transform(self, shapes: np.ndarray, ctx: np.ndarray) -> np.ndarray:
        a = self.pca.transform(np.asarray(shapes, "float64")) / self.s
        c = np.nan_to_num((np.clip(np.asarray(ctx, "float64"), self.lo, self.hi) - self.mu) / self.sd)
        return np.hstack([a, c / np.sqrt(c.shape[1])]).astype("float32")


def build(fz: np.ndarray, fr: np.ndarray) -> dict:
    """fz/fr: live.forward_paths 와 같은 행 순서(dataset.parquet)의 이후 경로 배열."""
    from scripts.p2_walkforward import EXITS_PATH
    ds = pd.read_parquet(config.DATASET_PATH, columns=["date", "code"] + CTX)
    ds["code"] = ds["code"].astype(str)
    ex = pd.read_parquet(EXITS_PATH, columns=["date", "code", H20])
    ex["code"] = ex["code"].astype(str)
    ds = ds.merge(ex, on=["date", "code"], how="left")         # left merge → 행 순서 유지
    shapes = np.load(config.SHAPES_PATH)
    ok = ~np.isnan(shapes).any(axis=1) & ds[H20].notna().to_numpy() & ~np.isnan(fz[:, -1])
    ds, shapes, fz, fr = ds[ok].reset_index(drop=True), shapes[ok], fz[ok], fr[ok]
    ex20 = ds[H20] - ds.groupby("date")[H20].transform("mean")
    ctx = ds[CTX].to_numpy("float64")
    emb = Embedder().fit(shapes, ctx)
    lib = {"embedder": emb, "emb": emb.transform(shapes, ctx), "fz": fz.astype("float16"), "fr": fr.astype("float16"),
           "shape": shapes.astype("float16"), "h20": ds[H20].to_numpy("float32"), "ex20": ex20.to_numpy("float32"),
           "date": ds["date"].to_numpy(), "code": ds["code"].to_numpy(), "until": str(ds["date"].max().date()),
           "cal": fit_calibration()}
    joblib.dump(lib, ANALOG_PATH)
    return lib


def fit_calibration() -> dict | None:
    """walk-forward 검증 결과(reports/p2f_analog.parquet)로 '사례 기반 원값 → 실제' 보정표(등조 회귀).
    사례 200개 중 상승 비율·평균 초과수익은 극단에서 과신(예: 66% → 실제 56%)하므로 보정 후 표시."""
    from sklearn.isotonic import IsotonicRegression
    p = config.REPORT_DIR / "p2f_analog.parquet"
    if not p.exists():
        return None
    R = pd.read_parquet(p, columns=["date", "SC_pup", "SC200", H20, "ex20"]).dropna()
    out = {}
    for key, x, y in (("pup", R.SC_pup, (R[H20] > 0).astype(float)), ("ex", R.SC200, R.ex20)):
        iso = IsotonicRegression(out_of_bounds="clip").fit(x, y)
        out[key] = {"x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist()}
    return out


def calibrate(c: dict, v: float) -> float:
    return float(np.interp(v, c["x"], c["y"]))


def score_many(lib: dict, shapes: np.ndarray, ctx: np.ndarray, k: int = K, chunk: int = 16) -> pd.DataFrame:
    """여러 종목 동시 점수 (원값 + 보정값). 오늘 유니버스 순위 계산용."""
    Q = lib["embedder"].transform(shapes, ctx)
    E = lib["emb"]
    e2 = (E ** 2).sum(axis=1)
    pu, ex = np.empty(len(Q)), np.empty(len(Q))
    for s in range(0, len(Q), chunk):
        d = e2[None, :] - 2 * (Q[s:s + chunk] @ E.T)          # |q|² 는 순위에 무관해 생략
        idx = np.argpartition(d, k, axis=1)[:, :k]
        pu[s:s + chunk] = (lib["h20"][idx] > 0).mean(axis=1)
        ex[s:s + chunk] = lib["ex20"][idx].mean(axis=1)
    out = pd.DataFrame({"an_pup_raw": pu, "an_ex_raw": ex})
    cal = lib.get("cal")
    if cal:
        out["an_pup"] = np.interp(pu, cal["pup"]["x"], cal["pup"]["y"])
        out["an_ex"] = np.interp(ex, cal["ex"]["x"], cal["ex"]["y"])
    return out


def _wq(v: np.ndarray, w: np.ndarray, qs) -> np.ndarray:
    """가중 분위수 (열 단위). v: (n, m)"""
    o = np.argsort(v, axis=0)
    vs = np.take_along_axis(v, o, axis=0)
    cw = np.cumsum(w[o], axis=0)
    cw /= cw[-1]
    return np.array([[vs[np.searchsorted(cw[:, j], q), j] for j in range(v.shape[1])] for q in qs])


def query(lib: dict, shape: np.ndarray, ctx: np.ndarray, k: int = K, code: str | None = None, n_cases: int = 8) -> dict:
    q = lib["embedder"].transform(np.asarray(shape)[None, :], np.asarray(ctx)[None, :])[0]
    d = np.sqrt(((lib["emb"] - q) ** 2).sum(axis=1))
    idx = np.argpartition(d, k)[:k]
    idx = idx[np.argsort(d[idx])]
    dd = d[idx]
    w = np.full(len(idx), 1 / len(idx))                          # 균등 가중 = 검증(p2f)과 동일
    fz, fr = lib["fz"][idx].astype("float64"), lib["fr"][idx].astype("float64")
    qs = (0.10, 0.25, 0.50, 0.75, 0.90)
    zq, rq = _wq(fz, w, qs), _wq(fr, w, qs)
    h20, ex20 = lib["h20"][idx], lib["ex20"][idx]
    cases, seen = [], set()
    for j, i in enumerate(idx):
        c = lib["code"][i]
        if c in seen or c == code:
            continue
        seen.add(c)
        cases.append({"code": c, "date": lib["date"][i], "h20": float(h20[j]), "dist": float(dd[j]),
                      "shape": lib["shape"][i].astype("float32").tolist(), "fz": lib["fz"][i].astype("float32").tolist()})
        if len(cases) >= n_cases:
            break
    years = pd.Series(pd.to_datetime(lib["date"][idx]).year)
    raw_pup, raw_ex = float((h20 > 0).mean()), float(ex20.mean())
    cal = lib.get("cal")
    return {"k": k, "until": lib["until"],
            "raw": {"p_up20": raw_pup, "ex20": raw_ex},
            "cal": None if cal is None else {"p_up20": calibrate(cal["pup"], raw_pup), "ex20": calibrate(cal["ex"], raw_ex)},
            "z": {f"q{int(x * 100)}": zq[i].tolist() for i, x in enumerate(qs)},
            "ret": {**{f"q{int(x * 100)}": rq[i].tolist() for i, x in enumerate(qs)},
                    "mean": (fr * w[:, None]).sum(axis=0).tolist(), "p_up": ((fr > 0) * w[:, None]).sum(axis=0).tolist()},
            "h20_mean": float((h20 * w).sum()), "h20_median": float(np.median(h20)), "p_up20": float(((h20 > 0) * w).sum()),
            "ex20_mean": float((ex20 * w).sum()), "n_codes": int(len(set(lib["code"][idx]))),
            "year_span": [int(years.min()), int(years.max())], "dist_mean": float(dd.mean()), "cases": cases}
