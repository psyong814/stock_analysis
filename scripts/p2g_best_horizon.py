"""P2-g: 종목별 '최적 보유일' 추천 검증 — 20일 고정 대신, 유사 사례가 가장 유리했던 보유일(1~21일)을 고르면 나은가?

walk-forward 2019~2026 (P2-f와 같은 사례집·임베딩: 모양+맥락, K=200).
각 표본마다 유사 사례 200개의 보유일 k별 (종가 기준, 왕복비용 차감) 성과로 k* 선택:
  kP : 이익 확률 P(순수익>0) 최대
  kM : 평균 순수익 최대
  kD : 하루당 평균 순수익(평균/k) 최대
비교:
  - 고정 5/10/20일
  - 무작위 대조: k* 분포는 그대로 두고 같은 날짜 안에서 종목끼리 섞음 → '보유일 구성' 효과를 빼고 '종목별 선택' 효과만 측정
  - 예측(사례 확률) vs 실제 → 최댓값 선택으로 인한 과대평가 정도
  .venv\\Scripts\\python.exe -m scripts.p2g_best_horizon
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

import config
from core.live import forward_arrays
from scripts.p2f_analog import CTX, YEARS, embed

warnings.filterwarnings("ignore")
COST = config.ROUND_TRIP_COST
K = 200
H = 21


def load():
    ds = pd.read_parquet(config.DATASET_PATH, columns=["date", "code"] + CTX)
    ds["code"] = ds["code"].astype(str)
    _, fr = forward_arrays(ds, H)
    shapes = np.load(config.SHAPES_PATH)
    ok = ~np.isnan(shapes).any(axis=1) & ~np.isnan(fr[:, -1])
    return ds[ok].reset_index(drop=True), shapes[ok].astype("float32"), fr[ok].astype("float32")


def main():
    t0 = time.time()
    ds, shapes, fr = load()
    net = fr - COST                                                   # 보유일 k별 순수익 (종가→종가, 왕복비용)
    mkt = pd.DataFrame(fr).groupby(ds["date"].to_numpy()).transform("mean").to_numpy()   # 같은 날 평균(시장)
    ctx = ds[CTX].to_numpy("float64")
    sig = pd.read_parquet(config.REPORT_DIR / "p2e_signals.parquet", columns=["date", "code", "grade"])
    sig["code"] = sig["code"].astype(str)
    ks = np.arange(1, H + 1)
    rows = []
    for y in YEARS:
        t1 = time.time()
        cut = pd.Timestamp(f"{y}-01-01")
        tr = np.flatnonzero((ds.date < cut - pd.Timedelta(days=config.EMBARGO_DAYS + 30)).to_numpy())
        te = np.flatnonzero(((ds.date >= cut) & (ds.date < pd.Timestamp(f"{y + 1}-01-01"))).to_numpy())
        A, B = embed(shapes[tr], ctx[tr], shapes[te], ctx[te], True)
        _, idx = NearestNeighbors(n_neighbors=K, n_jobs=-1).fit(A).kneighbors(B)
        out = {n: np.empty(len(te), dtype=int) for n in ("kP", "kM", "kD")}
        pred = {n: np.empty(len(te)) for n in ("pP", "mM", "pM", "p20", "m20", "p5", "m5")}
        net_tr = net[tr]
        for s in range(0, len(te), 4000):
            nb = net_tr[idx[s:s + 4000]]                             # (q, K, H)
            p = (nb > 0).mean(axis=1)
            m = nb.mean(axis=1)
            out["kP"][s:s + 4000] = p.argmax(axis=1) + 1
            out["kM"][s:s + 4000] = m.argmax(axis=1) + 1
            out["kD"][s:s + 4000] = (m / ks).argmax(axis=1) + 1
            sl = slice(s, s + 4000)
            pred["pP"][sl] = p.max(axis=1)
            pred["mM"][sl] = m.max(axis=1)
            pred["pM"][sl] = p[np.arange(len(p)), m.argmax(axis=1)]
            pred["p20"][sl], pred["m20"][sl] = p[:, 19], m[:, 19]
            pred["p5"][sl], pred["m5"][sl] = p[:, 4], m[:, 4]
        d = ds.loc[te, ["date", "code"]].copy()
        for n, v in {**out, **pred}.items():
            d[n] = v
        for k in range(1, H + 1):
            d[f"n{k}"] = net[te, k - 1]
            d[f"x{k}"] = fr[te, k - 1] - mkt[te, k - 1]
        rows.append(d)
        print(f"{y}: 질의 {len(te):,} ({time.time() - t1:.0f}초)", flush=True)
    R = pd.concat(rows, ignore_index=True).merge(sig, on=["date", "code"], how="left")
    N = R[[f"n{k}" for k in range(1, H + 1)]].to_numpy()
    X = R[[f"x{k}" for k in range(1, H + 1)]].to_numpy()
    rng = np.random.default_rng(0)

    def realized(kcol):
        k = kcol - 1
        i = np.arange(len(R))
        return N[i, k], X[i, k]

    def shuffled(kname):
        k = R.groupby("date")[kname].transform(lambda s: rng.permutation(s.to_numpy())).to_numpy()
        return realized(k)

    def summ(lab, n, x, k, mask=None):
        mask = np.ones(len(R), bool) if mask is None else mask
        dd = pd.DataFrame({"date": R.date, "n": n, "x": x, "k": k, "d": n / k})[mask]
        g = dd.groupby("date")
        yr = g["x"].mean().groupby(lambda t: t.year).mean()
        return {"전략": lab, "평균 보유일": dd.k.mean(), "순수익(1회)": g.n.mean().mean(), "이익 확률": g.n.apply(lambda v: (v > 0).mean()).mean(),
                "하루당 순수익": g.d.mean().mean(), "시장 대비(1회)": g.x.mean().mean(), "시장대비>0 연도": f"{(yr > 0).sum()}/{len(yr)}"}

    def table(mask, title):
        res = []
        for k in (5, 10, 20):
            n, x = realized(np.full(len(R), k))
            res.append(summ(f"고정 {k}일", n, x, np.full(len(R), k), mask))
        for kn, lab in (("kP", "사례 이익확률 최대일"), ("kM", "사례 평균수익 최대일"), ("kD", "사례 하루당 수익 최대일")):
            n, x = realized(R[kn].to_numpy())
            res.append(summ(lab, n, x, R[kn].to_numpy(), mask))
            n, x = shuffled(kn)
            res.append(summ(f"  └ 대조: 같은 보유일 분포 무작위", n, x, R[kn].to_numpy(), mask))
        df = pd.DataFrame(res)
        fmt = {c: (lambda v: f"{v:+.2%}") for c in ("순수익(1회)", "하루당 순수익", "시장 대비(1회)")}
        fmt["이익 확률"] = lambda v: f"{v:.1%}"
        fmt["평균 보유일"] = lambda v: f"{v:.1f}"
        for c, f in fmt.items():
            df[c] = df[c].map(f)
        return [f"### {title}", "", df.to_markdown(index=False), ""]

    md = ["# P2-g 종목별 최적 보유일 추천 검증", "",
          f"- walk-forward 2019~2026, 유사 사례 K={K}(모양+맥락), 종가→종가 수익에서 왕복비용 {COST:.2%} 차감, 날짜 가중. 표본 {len(R):,}",
          "- '대조'는 고른 보유일을 같은 날 다른 종목과 섞은 것: 실제 선택이 대조보다 나아야 '종목별 보유일 선택'이 의미 있음.", ""]
    md += table(None, "1. 전체")
    md += table((R.grade == "매수").to_numpy(), "2. 매수 등급만")
    md += table((R.grade == "회피").to_numpy(), "3. 회피 등급만")

    # 4. 보유일 분포, 예측 과대평가
    md += ["## 4. 선택된 보유일 분포 (전체)", "",
           pd.DataFrame({n: R[n].value_counts(normalize=True).sort_index() for n in ("kP", "kM", "kD")}).fillna(0)
           .map(lambda v: f"{v:.1%}").to_markdown(), ""]
    i = np.arange(len(R))
    rp = N[i, R.kP.to_numpy() - 1] > 0
    md += ["## 5. 최댓값 선택의 과대평가 (사례 확률 → 실제)", "",
           f"- 이익확률 최대일: 사례 예측 {R.pP.mean():.1%} → 실제 {rp.mean():.1%}",
           f"- 20일 고정: 사례 예측 {R.p20.mean():.1%} → 실제 {(N[:, 19] > 0).mean():.1%}",
           f"- 5일 고정: 사례 예측 {R.p5.mean():.1%} → 실제 {(N[:, 4] > 0).mean():.1%}",
           f"- 평균수익 최대일: 사례 예측 {R.mM.mean():+.2%} → 실제 {N[i, R.kM.to_numpy() - 1].mean():+.2%}", ""]
    # 6. 보유일 곡선: 사례 예측 5일 vs 20일 차이가 실제 차이를 맞히나
    R["pred_diff"] = R.m5 / 5 - R.m20 / 20
    R["real_diff"] = N[:, 4] / 5 - N[:, 19] / 20
    q = R.groupby("date")["pred_diff"].rank(pct=True)
    md += ["## 6. '짧게 vs 길게' 판별력 (하루당 수익: 5일 − 20일)", "",
           f"- 사례가 '짧게 유리' 상위 20%: 실제 차이 {R.loc[q >= .8, 'real_diff'].mean():+.3%}/일, 하위 20%: {R.loc[q <= .2, 'real_diff'].mean():+.3%}/일",
           f"- 순위상관(날짜별 평균): {R.groupby('date').apply(lambda g: g.pred_diff.rank().corr(g.real_diff.rank())).mean():.3f}", ""]
    path = config.REPORT_DIR / "p2g_best_horizon.md"
    path.write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print(f"저장: {path} ({time.time() - t0:.0f}초)")


if __name__ == "__main__":
    main()
