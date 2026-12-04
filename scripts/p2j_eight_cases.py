"""P2-j: '가장 비슷했던 과거 사례 8개가 모두 좋았던 추천 종목만 사면 더 안정적인가?' (사용자 질문, 2026-12-01)

앱 화면과 같은 방식(core.analog.query): 모양(120일 → PCA 16) + 맥락 18개 공간에서 가까운 순,
같은 종목은 1건만, 자기 종목 제외, 상위 8개 사례의 '이후 20일 수익(비용 후)'.
walk-forward: 매년 그 이전 사례만 사례집(엠바고 50일) — P2-f 와 동일.
평가: 매수 등급 신호를 '8개 중 플러스 개수'로 나눠 실제 20일 결과 비교 + 10칸 계좌 시뮬레이션(scripts.p2h_portfolio).

  .venv\\Scripts\\python.exe -m scripts.p2j_eight_cases
출력: reports/p2j_eight_cases.md, reports/p2j_eight.parquet
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

import config
from scripts import p2f_analog as F
from scripts import p2h_portfolio as P

warnings.filterwarnings("ignore")
OUT = config.REPORT_DIR / "p2j_eight.parquet"
N_CASES, POOL = 8, 120


def eight_cases() -> pd.DataFrame:
    if OUT.exists():
        return pd.read_parquet(OUT)
    ds, shapes = F.load()
    sig = pd.read_parquet(config.REPORT_DIR / "p2e_signals.parquet", columns=["date", "code", "grade", "rank_"])
    sig["code"] = sig.code.astype(str)
    ds = ds.merge(sig, on=["date", "code"], how="left")
    ctx = ds[F.CTX].to_numpy("float64")
    h20 = ds[F.H20].to_numpy()
    codes = ds.code.to_numpy()
    out = []
    for y in F.YEARS:
        t0 = time.time()
        cut = pd.Timestamp(f"{y}-01-01")
        tr = np.flatnonzero((ds.date < cut - pd.Timedelta(days=config.EMBARGO_DAYS + 20)).to_numpy())
        te = np.flatnonzero(((ds.date >= cut) & (ds.date < pd.Timestamp(f"{y + 1}-01-01")) & (ds.grade == "매수")).to_numpy())
        A, B = F.embed(shapes[tr], ctx[tr], shapes[te], ctx[te], use_ctx=True)
        _, idx = NearestNeighbors(n_neighbors=POOL, n_jobs=-1).fit(A).kneighbors(B)
        rows = []
        for qi, nb in zip(te, idx):
            seen, vals = {codes[qi]}, []
            for j in tr[nb]:
                if codes[j] in seen:
                    continue
                seen.add(codes[j])
                vals.append(h20[j])
                if len(vals) == N_CASES:
                    break
            v = np.array(vals)
            rows.append((qi, (v > 0).sum(), v.mean(), np.median(v), v.min(), len(v)))
        r = pd.DataFrame(rows, columns=["i", "n_pos", "mean8", "med8", "min8", "n"])
        out.append(r)
        print(f"{y}: 매수 신호 {len(te):,} ({time.time() - t0:.0f}초)", flush=True)
    r = pd.concat(out)
    res = ds.loc[r.i, ["date", "code"]].reset_index(drop=True)
    res = pd.concat([res, r.drop(columns="i").reset_index(drop=True)], axis=1)
    res.to_parquet(OUT, index=False)
    return res


def main():
    t0 = time.time()
    e = eight_cases()
    cands = P.prep().merge(e, on=["date", "code"], how="left")
    r = P.H20
    c = cands[cands[r].notna()].copy()
    c["ex"] = c[r] - c.groupby("date")[r].transform("mean")
    b = c[(c.grade == "매수") & c.n_pos.notna()].copy()
    b["grp"] = pd.cut(b.n_pos, [-1, 4, 6, 7, 8], labels=["0~4개", "5~6개", "7개", "8개 모두"])

    def stat(x):
        yrs = x.groupby(x.date.dt.year).ex.mean()
        return pd.Series({"신호 수": len(x), "비중": len(x) / len(b), "20일 평균": x[r].mean(), "20일 중앙": x[r].median(),
                          "이익 확률": (x[r] > 0).mean(), "같은 날 대비(거래)": x.ex.mean(),
                          "같은 날 대비(날짜)": x.groupby("date").ex.mean().mean(),
                          "최악 10%": x[r].quantile(0.1), "대비>0 연도": f"{int((yrs > 0).sum())}/{len(yrs)}"})
    T = b.groupby("grp").apply(stat)
    T.loc["매수 등급 전체"] = stat(b)
    print(T.to_string(), flush=True)

    sim = P.Sim(cands)
    base = sim.c.copy()
    runs = [("현행: 매수 등급 · 모델 순위순", base, P.Cfg("a")),
            ("8개 모두 플러스인 매수 종목만 · 순위순", base[base.n_pos == 8], P.Cfg("b")),
            ("8개 중 7개 이상 플러스 · 순위순", base[base.n_pos >= 7], P.Cfg("c")),
            ("8개 평균이 좋은 순", base.assign(score=base.mean8)[base.mean8.notna()], P.Cfg("d", order="score")),
            ("8개 중앙값이 좋은 순", base.assign(score=base.med8)[base.med8.notna()], P.Cfg("e", order="score")),
            ("8개 중 최악 사례가 가장 나은 순", base.assign(score=base.min8)[base.min8.notna()], P.Cfg("f", order="score")),
            ("[기준] 8개 모두 플러스인 매수 전체 동일가중", base[base.n_pos == 8], P.Cfg("g", cohort=True)),
            ("[기준] 매수 등급 전체 동일가중", base, P.Cfg("h", cohort=True))]
    rows = []
    for name, cc, cfg in runs:
        sim.c = cc
        eq, ex, tr = sim.run(cfg)
        m, h, y = P.metrics(eq, ex, tr if not cfg.cohort else None), P.half_metrics(eq), P.yearly(eq)
        rows.append({"방법": name, "연수익": m["연수익(CAGR)"], "최대낙폭": m["최대낙폭"], "샤프": m["샤프"],
                     "투자비중": m.get("평균 투자비중"), "거래수": m.get("거래수"), "거래당": m.get("거래당 평균"),
                     "19~22": h["2019~2022"][0], "23~26": h["2023~2026"][0], "플러스 연도": f"{int((y > 0).sum())}/{len(y)}"})
        print(f"{name:<30} 연 {m['연수익(CAGR)']:+.1%}  MDD {m['최대낙폭']:+.1%}  19~22 {h['2019~2022'][0]:+.1%}  23~26 {h['2023~2026'][0]:+.1%}", flush=True)
    S = pd.DataFrame(rows)
    write(T, S, time.time() - t0)


def write(T, S, secs):
    f = P.fmt
    L = ["# P2-j 리포트: '비슷한 과거 사례 8개가 모두 좋았던 추천 종목'만 사면?", "",
         "- 앱 화면과 같은 8개 사례(모양+맥락 최근접, 종목당 1건, 자기 종목 제외), 매년 그 이전 사례만 사용(walk-forward 2019~2026)",
         "- 대상: P2-e 매수 등급 신호. 결과 = 다음날 시가 진입 → 20거래일 종가, 비용 후", "",
         "## 1. 8개 사례 중 플러스 개수별 실제 20일 결과", "",
         "| 8개 중 플러스 | 신호 수 | 비중 | 20일 평균 | 중앙 | 이익 확률 | 같은 날 대비(거래) | 같은 날 대비(날짜) | 최악 10% | 대비>0 연도 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for n, x in T.iterrows():
        L.append(f"| {n} | {int(x['신호 수']):,} | {f(x['비중'], d=0)} | {f(x['20일 평균'])} | {f(x['20일 중앙'])} | {f(x['이익 확률'], d=0)} | "
                 f"{f(x['같은 날 대비(거래)'])} | {f(x['같은 날 대비(날짜)'])} | {f(x['최악 10%'])} | {x['대비>0 연도']} |")
    L += ["", "## 2. 10칸 계좌 시뮬레이션 (1,000만 원, 주 1회, 20일 보유, 비용 반영)", "",
          "| 방법 | 연수익 | 최대낙폭 | 샤프 | 투자비중 | 거래수 | 거래당 | 19~22 | 23~26 | 플러스 연도 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for _, x in S.iterrows():
        L.append(f"| {x['방법']} | {f(x['연수익'])} | {f(x['최대낙폭'])} | {f(x['샤프'], False)} | {f(x['투자비중'], d=0)} | "
                 f"{'' if pd.isna(x['거래수']) else int(x['거래수'])} | {f(x['거래당'])} | {f(x['19~22'])} | {f(x['23~26'])} | {x['플러스 연도']} |")
    L += ["", f"_실행 {secs:.0f}초. 재현: `.venv\\Scripts\\python.exe -m scripts.p2j_eight_cases`_"]
    (config.REPORT_DIR / "p2j_eight_cases.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
