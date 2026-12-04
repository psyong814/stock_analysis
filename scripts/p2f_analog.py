"""P2-f: 유사 사례(아날로그, kNN) 예측 검증 — "오늘까지 모양이 비슷했던 과거 사례들은 이후 어땠나?"

walk-forward(2019~2026): 매년 그 이전 사례만 '사례집'으로 사용 (엠바고 포함) → 그 해 각 표본마다
가장 비슷한 K개 과거 사례의 이후 20일 성과(유니버스 대비 초과, 비용 후)를 평균해 예측값으로 삼는다.

비교 변형
  S  : 모양만 (120일 z-정규화 40점)                    — "차트 모양이 비슷한 과거"
  SC : 모양 + 맥락 특성(수익률·이평 거리·변동성·거래량 등) — "모양과 상황이 비슷한 과거"
평가 (모두 날짜 가중, 비용 후 20일 x_T20)
  - IC: 날짜별 예측 vs 실제 초과수익 순위상관 평균, t값
  - 상위/하위 20% 실제 초과수익, 연도별 일관성
  - 기존 LightGBM 순위(rank_, P2-e)와의 상관, 결합 시 개선 여부, 매수 등급 내부 필터 효과
  .venv\\Scripts\\python.exe -m scripts.p2f_analog
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

import config
from scripts.p2_walkforward import EXITS_PATH

warnings.filterwarnings("ignore")
H20 = "x_T20_s0_t0"
YEARS = list(range(2019, 2027))
CTX = ["r5", "r20", "r60", "r250", "vol20", "atr_pct", "ma_dist_20", "ma_dist_60", "ma_dist_200", "ma200_slope",
       "pos_250", "dd_250", "rsi14", "bb_pctb", "vol_ratio_5_60", "value_ratio_20_120", "rs_60", "rs_120"]
SHAPE_W = 1.0          # 모양 블록 가중
CTX_W = 1.0            # 맥락 블록 가중 (블록별 차원 수로 나눠 균형)
KS = (50, 200)


def load() -> tuple[pd.DataFrame, np.ndarray]:
    ds = pd.read_parquet(config.DATASET_PATH, columns=["date", "code"] + CTX)
    ds["rid"] = np.arange(len(ds))
    ds["code"] = ds["code"].astype(str)
    ex = pd.read_parquet(EXITS_PATH, columns=["date", "code", H20])
    ex["code"] = ex["code"].astype(str)
    ds = ds.merge(ex, on=["date", "code"], how="inner")
    ds = ds[ds[H20].notna()].reset_index(drop=True)
    ds["ex20"] = ds[H20] - ds.groupby("date")[H20].transform("mean")
    shapes = np.load(config.SHAPES_PATH)[ds["rid"].to_numpy()]
    ok = ~np.isnan(shapes).any(axis=1)
    return ds[ok].reset_index(drop=True), shapes[ok].astype("float32")


def embed(tr_shape, tr_ctx, te_shape, te_ctx, use_ctx: bool, n_pc: int = 16):
    """모양 → PCA(학습 구간 적합). 맥락 → 학습 구간 분위 클립·표준화. 블록 균형 후 결합."""
    pca = PCA(n_components=n_pc, random_state=0).fit(tr_shape[:: 3])
    a, b = pca.transform(tr_shape), pca.transform(te_shape)
    s = np.sqrt((a ** 2).sum(axis=1).mean())
    a, b = a / s * SHAPE_W, b / s * SHAPE_W
    if not use_ctx:
        return a.astype("float32"), b.astype("float32")
    lo, hi = np.nanquantile(tr_ctx, 0.01, axis=0), np.nanquantile(tr_ctx, 0.99, axis=0)
    c1, c2 = np.clip(tr_ctx, lo, hi), np.clip(te_ctx, lo, hi)
    mu, sd = np.nanmean(c1, axis=0), np.nanstd(c1, axis=0) + 1e-9
    c1, c2 = np.nan_to_num((c1 - mu) / sd), np.nan_to_num((c2 - mu) / sd)
    c1, c2 = c1 / np.sqrt(c1.shape[1]) * CTX_W, c2 / np.sqrt(c2.shape[1]) * CTX_W
    return np.hstack([a, c1]).astype("float32"), np.hstack([b, c2]).astype("float32")


def predict(ds, shapes) -> pd.DataFrame:
    out = []
    ctx = ds[CTX].to_numpy("float64")
    for y in YEARS:
        t0 = time.time()
        cut = pd.Timestamp(f"{y}-01-01")
        tr = np.flatnonzero((ds.date < cut - pd.Timedelta(days=config.EMBARGO_DAYS + 20)).to_numpy())
        te = np.flatnonzero(((ds.date >= cut) & (ds.date < pd.Timestamp(f"{y + 1}-01-01"))).to_numpy())
        res = ds.loc[te, ["date", "code", H20, "ex20"]].copy()
        y_tr = ds["ex20"].to_numpy()[tr]
        r_tr = ds[H20].to_numpy()[tr]
        for name, use_ctx in (("S", False), ("SC", True)):
            A, B = embed(shapes[tr], ctx[tr], shapes[te], ctx[te], use_ctx)
            nn = NearestNeighbors(n_neighbors=max(KS), n_jobs=-1).fit(A)
            _, idx = nn.kneighbors(B)
            for k in KS:
                res[f"{name}{k}"] = y_tr[idx[:, :k]].mean(axis=1)
            res[f"{name}_pup"] = (r_tr[idx[:, :max(KS)]] > 0).mean(axis=1)
        out.append(res)
        print(f"{y}: 사례집 {len(tr):,} / 질의 {len(te):,} ({time.time() - t0:.0f}초)", flush=True)
    return pd.concat(out, ignore_index=True)


def ic(df, col, y="ex20"):
    d = df[["date", col, y]].dropna()
    s = d.groupby("date").apply(lambda g: g[col].rank().corr(g[y].rank()) if len(g) >= 30 else np.nan).dropna()
    return s.mean(), s.mean() / s.std() * np.sqrt(len(s) / 4)      # 20일 라벨이 5일 간격으로 겹침 → 유효표본 ≈ n/4


def quint(df, col, y="ex20"):
    q = df.groupby("date")[col].rank(pct=True)
    top = df[q >= 0.8].groupby("date")[y].mean()
    bot = df[q <= 0.2].groupby("date")[y].mean()
    yr_top = top.groupby(top.index.year).mean()
    yr_bot = bot.groupby(bot.index.year).mean()
    return top.mean(), bot.mean(), int((yr_top > 0).sum()), int((yr_bot < 0).sum()), len(yr_top)


def P(x):
    return f"{x:+.2%}" if isinstance(x, (float, np.floating)) and pd.notna(x) else x


def main():
    t0 = time.time()
    ds, shapes = load()
    print(f"표본 {len(ds):,}", flush=True)
    R = predict(ds, shapes)
    sig = pd.read_parquet(config.REPORT_DIR / "p2e_signals.parquet", columns=["date", "code", "rank_", "grade", "cluster"])
    sig["code"] = sig["code"].astype(str)
    R = R.merge(sig, on=["date", "code"], how="inner")
    R["lgb"] = R["rank_"]
    for c in ("S50", "S200", "SC50", "SC200"):
        R[c + "_r"] = R.groupby("date")[c].rank(pct=True)
    R["combo"] = 0.5 * R["lgb"] + 0.5 * R["SC200_r"]
    R["combo2"] = 0.7 * R["lgb"] + 0.3 * R["SC200_r"]

    md = ["# P2-f 유사 사례(kNN) 예측 검증", "",
          f"- walk-forward 2019~2026, 사례집 = 그 해 이전 사례(엠바고 {config.EMBARGO_DAYS + 20}일), 표본 {len(R):,}",
          "- 목표: 20일 보유(다음날 시가 진입, 비용 후) **유니버스 대비 초과수익**. 날짜 가중.", "",
          "## 1. 예측력 비교", "",
          "| 신호 | IC 평균 | t값 | 상위20% 초과 | 하위20% 초과 | 상위>0 연도 | 하위<0 연도 |", "|---|---|---|---|---|---|---|"]
    for c, lab in (("S50", "모양만 K=50"), ("S200", "모양만 K=200"), ("SC50", "모양+맥락 K=50"), ("SC200", "모양+맥락 K=200"),
                   ("lgb", "기존 LightGBM 순위"), ("combo", "결합 50:50 (LGB+유사사례)"), ("combo2", "결합 70:30")):
        m, t = ic(R, c)
        tp, bt, ny, nb, n = quint(R, c)
        md.append(f"| {lab} | {m:.3f} | {t:.1f} | {P(tp)} | {P(bt)} | {ny}/{n} | {nb}/{n} |")
    md += ["", f"- 유사사례(SC200) ↔ LGB 순위 상관(날짜별 평균): "
               f"{R.groupby('date').apply(lambda g: g.SC200_r.corr(g.lgb)).mean():.2f}", ""]

    # 2. 연도별 IC
    md += ["## 2. 연도별 IC", "", "| 연도 | 모양만 K=200 | 모양+맥락 K=200 | LGB | 결합 50:50 |", "|---|---|---|---|---|"]
    for y, g in R.groupby(R.date.dt.year):
        md.append(f"| {y} | " + " | ".join(f"{ic(g, c)[0]:.3f}" for c in ("S200", "SC200", "lgb", "combo")) + " |")

    # 3. 등급 내부 필터
    md += ["", "## 3. 기존 등급 안에서 유사사례 예측으로 한 번 더 거르기 (20일 비용후, 날짜 가중)", "",
           "| 등급 | 유사사례 상위 절반 | 유사사례 하위 절반 | 차이 | 상위절반 > 하위절반 연도 |", "|---|---|---|---|---|"]
    for gname in ("매수", "중립", "회피"):
        x = R[R.grade == gname]
        hi = x[x.SC200_r >= 0.5].groupby("date")[H20].mean()
        lo = x[x.SC200_r < 0.5].groupby("date")[H20].mean()
        yh, yl = hi.groupby(hi.index.year).mean(), lo.groupby(lo.index.year).mean()
        yy = (yh > yl.reindex(yh.index)).sum()
        md.append(f"| {gname} | {P(hi.mean())} | {P(lo.mean())} | {P(hi.mean() - lo.mean())} | {yy}/{len(yh)} |")

    # 4. 보정: 유사사례 예측 상승확률 vs 실제
    R["pbin"] = pd.cut(R.SC_pup, [0, .35, .4, .45, .5, .55, .6, 1])
    cal = R.groupby("pbin", observed=True).agg(n=(H20, "size"), pred=("SC_pup", "mean"), real=(H20, lambda v: (v > 0).mean()),
                                               mean=(H20, "mean"))
    md += ["", "## 4. 상승확률 보정 (유사 사례 200개 중 상승 비율 → 실제 상승 비율)", "",
           cal.map(lambda v: P(v) if isinstance(v, float) else v).to_markdown(), ""]
    path = config.REPORT_DIR / "p2f_analog.md"
    path.write_text("\n".join(md), encoding="utf-8")
    R.drop(columns=["pbin"]).to_parquet(config.REPORT_DIR / "p2f_analog.parquet", index=False)
    print("\n".join(md))
    print(f"저장: {path} ({time.time() - t0:.0f}초)")


if __name__ == "__main__":
    main()
