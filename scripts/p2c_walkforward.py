"""P2-c: 10종목 포트폴리오 × 라벨(유니버스 대비 / KOSPI 대비 10·20일) × 보유기간(10·20일) walk-forward.

포트폴리오 규칙 (사용자 결정: 최대 10종목, 종목당 10%):
- 보유 10일: 10거래일마다 LGB 상위 10종목 매수(각 10%), 10일 후 전량 교체
- 보유 20일: 자금을 2개 슬리브(각 50%)로 나눠 10거래일 간격으로 엇갈려 운용,
            각 슬리브는 20거래일마다 5종목(전체 기준 각 10%) 교체 → 항상 10종목 보유
- 리밸런싱 시작일(위상)을 모두 돌려 운(luck) 영향 측정: 평균·최저 보고

  .venv\\Scripts\\python.exe -m scripts.p2c_walkforward [--extra-features]
"""
from __future__ import annotations

import argparse
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

import config
from core.clustering import PatternModel
from core.features import FEATURES
from scripts.p2_walkforward import HOLD, YEARS, load

warnings.filterwarnings("ignore")
H20 = "x_T20_s0_t0"
N_POS = config.MAX_POSITIONS
LABELS = {"유니버스대비10": "ex10", "KOSPI대비10": "exK10", "KOSPI대비20": "exK20"}
UNIVERSES = {
    "전체(500억+)": lambda d: np.ones(len(d), bool),
    "시총 1천억+": lambda d: d.mcap >= 1e11,
    "시총 2천억+": lambda d: d.mcap >= 2e11,          # --true-mcap 이면 KRX Open API 실제 시총, 아니면 근사치
    "시총 5천억+": lambda d: d.mcap >= 5e11,
    "거래대금 상위500": lambda d: d.groupby("date")["value_20d"].rank(ascending=False) <= 500,   # 시점 정확
    "거래대금 50억+": lambda d: d.value_20d >= 50e8,
}


def add_kospi_labels(ds: pd.DataFrame) -> pd.DataFrame:
    idx = pd.read_parquet(config.INDEX_PATH)
    k = idx[idx["index"] == "KOSPI"].sort_values("date").reset_index(drop=True)
    o, c = k["open"].to_numpy(), k["close"].to_numpy()
    pos = pd.Series(np.arange(len(k)), index=k["date"])
    p = pos.reindex(ds["date"]).to_numpy()
    ok = ~np.isnan(p)
    p = np.where(ok, p, 0).astype(int)
    for h in (10, 20):
        r = np.full(len(ds), np.nan)
        j = p + h
        valid = ok & (j < len(k))
        r[valid] = c[j[valid]] / o[p[valid] + 1] - 1      # 다음날 시가 → h일 후 종가 (전략과 같은 창)
        ds[f"kospi{h}"] = r
    ds["exK10"] = ds[HOLD] - ds["kospi10"]
    ds["exK20"] = ds[H20] - ds["kospi20"]
    return ds


def walk(d: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    """연도별: KMeans 1회 + 라벨별 LGB. 반환: 검증 구간 행 + 라벨별 날짜 내 순위."""
    out = []
    for y in YEARS:
        cut = pd.Timestamp(f"{y}-01-01")
        tr = d[d.date < cut - pd.Timedelta(days=config.EMBARGO_DAYS + 20)].copy()   # 20일 라벨 겹침 보호
        te = d[(d.date >= cut) & (d.date < pd.Timestamp(f"{y+1}-01-01"))].copy()
        if te.empty:
            continue
        km = PatternModel(k=10).fit(tr)
        tr["cluster"], te["cluster"] = km.km_.labels_, km.predict(te)
        X = feats + ["cluster"]
        sub = tr.sample(min(len(tr), 250_000), random_state=0)
        for lname, col in LABELS.items():
            s = sub[sub[col].notna()]
            m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=31, min_child_samples=500,
                                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5,
                                  verbose=-1, random_state=0)
            m.fit(s[X], s[col].clip(-0.3, 0.3), categorical_feature=["cluster"])
            te[f"rank_{col}"] = pd.Series(m.predict(te[X]), index=te.index).groupby(te["date"]).rank(pct=True)
        out.append(te)
    return pd.concat(out, ignore_index=True)


def sim(te: pd.DataFrame, rank_col: str, hold: int, phase: int, sample_dates: np.ndarray) -> pd.Series:
    """10거래일(=샘플 2칸) 단위 수익률 시계열."""
    ret_col = HOLD if hold == 10 else H20
    step = 2 if hold == 10 else 4                         # 샘플 간격 5일 기준
    n_pick = N_POS if hold == 10 else N_POS // 2
    grid = sample_dates[phase % 2::2]                     # 10일 간격 평가 격자
    rows = []
    if hold == 10:
        reb = sample_dates[phase::step]
        top = te[te.date.isin(reb)].sort_values(["date", rank_col], ascending=[True, False]).groupby("date").head(n_pick)
        r = top.groupby("date")[ret_col].sum() / n_pick
        return r.reindex(reb, fill_value=0.0)
    # 20일: 슬리브 2개 (위상 phase, phase+2), 각 20일마다 교체 → 슬리브 수익률을 20일 단위로 계산 후 결합
    sleeves = []
    for s_off in (phase, phase + 2):
        reb = sample_dates[s_off % 4::step]
        top = te[te.date.isin(reb)].sort_values(["date", rank_col], ascending=[True, False]).groupby("date").head(n_pick)
        r = (top.groupby("date")[ret_col].sum() / n_pick).reindex(reb, fill_value=0.0)
        sleeves.append((1 + r).cumprod())
    # 두 슬리브 자산곡선(각 50%)을 날짜 합집합에 맞춰 결합 → 20일 단위 근사 수익률
    eq = pd.concat(sleeves, axis=1).sort_index().ffill().fillna(1.0)
    tot = eq.mean(axis=1)
    return tot.pct_change().fillna(tot.iloc[0] - 1)


def perf(r: pd.Series) -> dict:
    eq = (1 + r).cumprod()
    days = (r.index[-1] - r.index[0]) / np.timedelta64(365, "D")
    return {"CAGR": eq.iloc[-1] ** (1 / max(days, 0.1)) - 1, "MDD": (eq / eq.cummax() - 1).min()}


def kospi_curve(dates: np.ndarray) -> dict:
    idx = pd.read_parquet(config.INDEX_PATH)
    k = idx[idx["index"] == "KOSPI"].set_index("date")["close"].sort_index()
    k = k[(k.index >= dates[0]) & (k.index <= dates[-1])]
    yrs = (k.index[-1] - k.index[0]).days / 365
    return {"CAGR": (k.iloc[-1] / k.iloc[0]) ** (1 / yrs) - 1, "MDD": (k / k.cummax() - 1).min()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra-features", default="", help="쉼표로 구분한 추가 특성 열 (P2-c 데이터 보강 후)")
    ap.add_argument("--tag", default="base")
    ap.add_argument("--true-mcap", action="store_true", help="유니버스 필터에 KRX 실제 시가총액 사용")
    ap.add_argument("--labels", default=",".join(LABELS), help="쉼표 구분: " + ",".join(LABELS))
    ap.add_argument("--universes", default=",".join(UNIVERSES))
    args = ap.parse_args()
    t0 = time.time()
    labels = {k: LABELS[k] for k in args.labels.split(",")}
    LABELS.clear(); LABELS.update(labels)
    unis = {k: UNIVERSES[k] for k in args.universes.split(",")}
    UNIVERSES.clear(); UNIVERSES.update(unis)
    ds = add_kospi_labels(load())
    from core.data_loader import load_panel
    pv = load_panel(["date", "code", "value_20d"])
    pv["code"] = pv["code"].astype(str)
    ds = ds.merge(pv, on=["date", "code"], how="left")
    feats = FEATURES + [c for c in args.extra_features.split(",") if c]
    if len(feats) > len(FEATURES) or args.true_mcap:
        extra = pd.read_parquet(config.DATA_DIR / "extra_features.parquet")
        ds = ds.merge(extra, on=["date", "code"], how="left")
    if args.true_mcap:
        n_miss = ds["mcap_true"].isna().mean()
        print(f"실제 시총 사용 (결측 {n_miss:.2%}는 근사치로 대체)")
        ds["mcap"] = ds["mcap_true"].fillna(ds["mcap"])
    sample_dates = np.sort(ds.date.unique())
    sample_dates = sample_dates[sample_dates >= np.datetime64(f"{YEARS[0]}-01-01")]
    kb = kospi_curve(sample_dates)

    rows, yearly = [], {}
    for uname, um in UNIVERSES.items():
        d = ds[np.asarray(um(ds))].copy()
        d["mkt10"] = d.groupby("date")[HOLD].transform("mean")
        d["ex10"] = d[HOLD] - d["mkt10"]
        te = walk(d, feats)
        for lname, col in LABELS.items():
            for hold in (10, 20):
                phases = range(2) if hold == 10 else range(4)
                res = [perf(sim(te, f"rank_{col}", hold, ph, sample_dates)) for ph in phases]
                cg = [r["CAGR"] for r in res]
                md_ = [r["MDD"] for r in res]
                # 상위 10% 후보의 KOSPI 대비 초과(날짜 평균)와 양(+) 연도 수
                top = te[te[f"rank_{col}"] >= 0.9]
                exk = top.groupby("date")["exK10" if hold == 10 else "exK20"].mean()
                yr = exk.groupby(exk.index.year).mean()
                rows.append({"유니버스": uname, "학습 라벨": lname, "보유": f"{hold}일",
                             "CAGR 평균": np.mean(cg), "CAGR 최저": np.min(cg), "CAGR 최고": np.max(cg),
                             "MDD 평균": np.mean(md_), "KOSPI 대비 CAGR": np.mean(cg) - kb["CAGR"],
                             "상위10% KOSPI대비 초과(회당)": exk.mean(), "초과+연도": f"{(yr > 0).sum()}/{len(yr)}"})
                r0 = sim(te, f"rank_{col}", hold, 0, sample_dates)
                yearly[f"{uname} | {lname} | {hold}일"] = (1 + r0).groupby(r0.index.year).prod() - 1
        print(f"{uname} 완료 {time.time()-t0:.0f}초", flush=True)

    tab = pd.DataFrame(rows)
    P = lambda x: f"{x:+.1%}" if isinstance(x, (float, np.floating)) else x
    ytab = pd.DataFrame(yearly).T
    idx = pd.read_parquet(config.INDEX_PATH)
    k = idx[idx["index"] == "KOSPI"].set_index("date")["close"].sort_index()
    ky = k.groupby(k.index.year).last().pct_change()
    ytab.loc["KOSPI"] = ky.reindex(ytab.columns)
    md = [f"# P2-c walk-forward ({args.tag}): {N_POS}종목, 라벨·보유기간 비교", "",
          f"- 검증 {YEARS[0]}~{YEARS[-1]}, 비용 {config.ROUND_TRIP_COST:.2%} 차감, 동일비중 종목당 {1/N_POS:.0%}",
          f"- 특성: 기본 {len(FEATURES)}개" + (f" + 추가 {len(feats)-len(FEATURES)}개" if len(feats) > len(FEATURES) else ""),
          f"- KOSPI 같은 기간: CAGR {kb['CAGR']:+.1%}, MDD {kb['MDD']:+.1%}",
          "- CAGR 평균/최저/최고 = 리밸런싱 시작일(위상)별 결과 (10일 보유 2개, 20일 보유 4개)", "",
          tab.map(P).to_markdown(index=False), "", "## 연도별 (위상 0)", "", ytab.map(P).to_markdown(), ""]
    path = config.REPORT_DIR / f"p2c_{args.tag}.md"
    path.write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print(f"저장: {path} ({time.time()-t0:.0f}초)")


if __name__ == "__main__":
    main()
