"""P2-h: 슬롯 포트폴리오 · 손절/목표가 백테스트 — "추천을 실제 계좌(1,000만 원, N칸)로 운영하면?"

입력: P2-e walk-forward 신호(reports/p2e_signals.parquet, 2019~2026, 매년 그 이전 데이터로만 학습한 OOS 등급).
신호는 5거래일(주 1회) 간격 → 운영도 주 1회 리밸런싱으로 가정 (실전 매일 신호와의 차이는 리포트에 명시).

공통 규칙 (사전 등록, 결과 보고 바꾸지 않음):
  - 신호일 t 종가 기준 매수 등급 후보 → 빈 칸만 채움 → t+1 시가 매수 (정수 주, 칸 금액 = 전일 평가금액 / N)
  - 기본 청산: 신호일 + 20거래일 종가 (검증 규칙). 손절/목표 변형은 장중 고가·저가로 판정,
    같은 날 둘 다 닿으면 손절 우선, 갭이면 시가 체결. 상장폐지는 마지막 종가로 청산. 거래정지일은 체결 안 됨.
  - 비용: 매수 수수료+슬리피지, 매도 세금+수수료+슬리피지 (왕복 약 0.43%)
  - 기본 채우기: 모델 순위 높은 순, 신호일 1회 최대 ceil(N/4)종목 (20일 보유 = 4주 → 주마다 고르게 분산)
변형: 칸 수 5/10/15 · 한 번에 다 채우기 · 확신도 순/확신도 하 제외 · 그룹 쏠림 제한 · KOSPI 200일선 아래 신규 매수 중단
      · 손절 7/10/15% · ATR 손절 2/3배 · ATR 손절 2배+목표 3배 · 앱 계획(그룹 MAE/MFE 기반 손절·목표, 전량/3분할)
기준선: 매수 등급 전체 동일가중(성과 기록 방식) · 주간 상위 5 (성과 기록 상위 5 방식) · 유니버스 전체 · KOSPI 보유
과최적화 점검: 2019~2022 / 2023~2026 두 구간 성과를 따로 보고, 두 구간 모두에서 나은 변형만 채택 후보로 본다.

  .venv\\Scripts\\python.exe -m scripts.p2h_portfolio
출력: reports/p2h_portfolio.md, reports/p2h_equity.csv, reports/p2h_trades.parquet
"""
from __future__ import annotations

import math
import time
import warnings
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

import config

warnings.filterwarnings("ignore")
H20 = "x_T20_s0_t0"
YEARS = list(range(2019, 2027))
BUY_C = config.COST["commission"] + config.COST["slippage"]
SELL_C = config.COST["sell_tax"] + config.COST["commission"] + config.COST["slippage"]
CAPITAL = 10_000_000
HOLD = 20
CAND_PATH = config.REPORT_DIR / "p2h_cands.parquet"
HALVES = [("2019~2022", "2019-01-01", "2022-12-31"), ("2023~2026", "2023-01-01", "2026-12-31")]


# ------------------------------------------------------------------ 데이터 준비
def prep() -> pd.DataFrame:
    """P2-e 신호 + 확신도 + 그룹 MAE/MFE 중앙값(학습 구간) + ATR%. 연도별 KMeans 를 P2-e 와 똑같이 재적합해 붙인다."""
    if CAND_PATH.exists():
        return pd.read_parquet(CAND_PATH)
    from core.clustering import PatternModel
    from scripts.p2_walkforward import load
    sig = pd.read_parquet(config.REPORT_DIR / "p2e_signals.parquet")
    ds = load()
    parts = []
    for y in YEARS:
        cut = pd.Timestamp(f"{y}-01-01")
        tr = ds[ds.date < cut - pd.Timedelta(days=config.EMBARGO_DAYS + 20)]
        te = ds[(ds.date >= cut) & (ds.date < pd.Timestamp(f"{y + 1}-01-01"))]
        km = PatternModel(k=10).fit(tr)
        c = km.predict_with_confidence(te)
        med = (tr.assign(cl=km.km_.labels_).groupby("cl").agg(mae_med=("mae10", "median"), mfe_med=("mfe10", "median")))
        df = pd.DataFrame({"date": te.date.to_numpy(), "code": te.code.to_numpy(), "cl_chk": c.cluster.to_numpy(),
                           "conf": c.confidence.to_numpy(), "atr_pct": te.atr_pct.to_numpy(), "close": te.close.to_numpy()})
        parts.append(df.join(med, on="cl_chk"))
        print(f"  준비 {y}", flush=True)
    m = sig.merge(pd.concat(parts), on=["date", "code"], how="inner")
    agree = (m.cluster == m.cl_chk).mean()
    assert agree > 0.999, f"군집 재현 불일치 {agree:.4f}"
    m = m.drop(columns="cl_chk")
    m.to_parquet(CAND_PATH, index=False)
    return m


def load_prices(codes, start, end):
    p = pd.read_parquet(config.PANEL_PATH, columns=["date", "code", "open", "high", "low", "close"],
                        filters=[("date", ">=", start), ("date", "<=", end)])
    p["code"] = p.code.astype(str)
    p = p[p.code.isin(set(codes))]
    idx = pd.read_parquet(config.INDEX_PATH)
    k = idx[idx["index"] == "KOSPI"].sort_values("date").set_index("date")["close"]
    cal = k.loc[start:end].index
    cols = sorted(p.code.unique())
    mats = {f: p.pivot(index="date", columns="code", values=f).reindex(index=cal, columns=cols).to_numpy("float64")
            for f in ("open", "high", "low", "close")}
    kospi_on = (k > k.rolling(200).mean()).reindex(cal).to_numpy()
    return cal, cols, mats, k.reindex(cal), kospi_on


# ------------------------------------------------------------------ 시뮬레이터
@dataclass(frozen=True)
class Cfg:
    name: str
    slots: int = 10
    cap: int | None = None          # 신호일 1회 최대 신규 매수 (None = ceil(N/4))
    order: str = "rank"             # rank / conf / excl_low
    cluster_cap: float | None = None
    regime: bool = False            # KOSPI 200일선 아래면 신규 매수 중단
    exit: str = "time"              # time / pct / atr / atr_tgt / app / app3
    stop: float = 0.0               # pct: 손절 % / atr: ATR 배수
    target: float = 0.0             # atr_tgt: 목표 ATR 배수
    universe: str = "buy"           # buy / top5 / all  (top5·all 은 코호트 동일가중 기준선)
    cohort: bool = False            # True: 신호일마다 평가금액/(보유일/5) 를 후보 전체에 균등(소수 주)
    hold: int = HOLD                # 시간 청산 거래일


class Sim:
    def __init__(self, cands: pd.DataFrame):
        start = cands.date.min() - pd.Timedelta(days=400)
        end = cands.date.max() + pd.Timedelta(days=60)
        self.cal, cols, M, self.kospi, self.kon = load_prices(cands.code.unique(), start, end)
        self.O, self.H, self.L, self.C = M["open"], M["high"], M["low"], M["close"]
        self.Cf = pd.DataFrame(self.C).ffill().to_numpy()
        valid = ~np.isnan(self.C)
        self.last_valid = np.where(valid.any(0), len(self.cal) - 1 - np.argmax(valid[::-1], axis=0), -1)
        col = {c: i for i, c in enumerate(cols)}
        pos = {d: i for i, d in enumerate(self.cal)}
        c = cands[cands.code.isin(col) & cands.date.isin(pos)].copy()
        c["j"] = c.code.map(col)
        c["t"] = c.date.map(pos)
        c["lvl"] = np.where(c.conf >= 0.3, 2, np.where(c.conf >= 0.1, 1, 0))
        self.c = c
        self.t0 = int(c.t.min())
        self.t1 = min(int(c.t.max()) + 61, len(self.cal) - 1)

    def candidates(self, cfg: Cfg) -> dict:
        c = self.c[self.c["valid"]] if "valid" in self.c else self.c[self.c[H20].notna()]   # 유효 표본 (데이터 왜곡 점프 제외)
        if cfg.universe in ("buy", "top5"):
            c = c[c.grade == "매수"]
        if cfg.order == "excl_low":
            c = c[c.lvl > 0]
        if cfg.order.startswith("random"):
            c = c.assign(_k=np.random.default_rng(int(cfg.order[6:] or 0)).random(len(c))).sort_values(["t", "_k"])
        elif cfg.order == "rank_asc":
            c = c.sort_values(["t", "rank_"])
        elif cfg.order == "score":
            c = c.sort_values(["t", "score"], ascending=[True, False])
        elif cfg.order == "lowvol":
            c = c.sort_values(["t", "atr_pct"])
        elif cfg.order == "skip10":
            c = c.sort_values(["t", "rank_"], ascending=[True, False])
            c = c[c.groupby("t").cumcount() >= 10]
        else:
            keys = ["t", "lvl", "rank_"] if cfg.order == "conf" else ["t", "rank_"]
            c = c.sort_values(keys, ascending=[True] + [False] * (len(keys) - 1))
        if cfg.universe == "top5":
            c = c.groupby("t").head(5)
        return {t: g for t, g in c.groupby("t")}

    def levels(self, cfg: Cfg, r, entry: float):
        """(손절가, 목표가, 1R 가격) — 해당 없으면 None."""
        if cfg.exit == "pct":
            return entry * (1 - cfg.stop), None, None
        if cfg.exit == "atr":
            return entry * (1 - cfg.stop * r.atr_pct), None, None
        if cfg.exit == "atr_tgt":
            return entry * (1 - cfg.stop * r.atr_pct), entry * (1 + cfg.target * r.atr_pct), None
        if cfg.exit in ("app", "app3"):
            sp = max(abs(r.mae_med) * 1.5, 0.03)
            tp = max(r.mfe_med, sp * 1.5)
            return entry * (1 - sp), entry * (1 + tp), (entry * (1 + sp) if cfg.exit == "app3" else None)
        return None, None, None

    def run(self, cfg: Cfg):
        N = cfg.slots
        cap = cfg.cap or math.ceil(N * 5 / cfg.hold)
        end_t = min(self.t1, int(self.c.t.max()) + cfg.hold + 1)
        sig = self.candidates(cfg)
        cash, positions, pending, trades = float(CAPITAL), [], [], []
        T = len(self.cal)
        eq = np.full(T, np.nan)
        expo = np.zeros(T)
        eq[self.t0] = CAPITAL

        def sell(p, qty, px, t, why):
            nonlocal cash
            cash += qty * px * (1 - SELL_C)
            p["proceeds"] += qty * px * (1 - SELL_C)
            p["qty"] -= qty
            if p["qty"] <= 1e-9:
                trades.append({"code": p["code"], "signal": self.cal[p["sig"]], "entry_date": self.cal[p["t_in"]],
                               "exit_date": self.cal[t], "ret": p["proceeds"] / p["cost"] - 1, "why": why,
                               "cluster": p["cl"], "lvl": p["lvl"], "rank": p["rank"], "days": t - p["t_in"] + 1})

        for t in range(self.t0 + 1, end_t + 1):
            prev_eq = eq[t - 1]
            # 1) 시가 매수
            if pending:
                budget = prev_eq / (cfg.hold / 5) / len(pending) if cfg.cohort else prev_eq / N
                for r in pending:
                    o = self.O[t, r.j]
                    if not (o > 0):
                        continue
                    qty = budget / (o * (1 + BUY_C))
                    if not cfg.cohort:
                        qty = math.floor(min(qty, cash / (o * (1 + BUY_C))))
                    if qty <= 0:
                        continue
                    cost = qty * o * (1 + BUY_C)
                    cash -= cost
                    sp, tp, r1 = self.levels(cfg, r, o)
                    positions.append({"code": r.code, "j": r.j, "qty": qty, "qty0": qty, "entry": o, "cost": cost,
                                      "proceeds": 0.0, "t_in": t, "sig": r.t, "t_out": r.t + cfg.hold, "stop": sp,
                                      "target": tp, "r1": r1, "cl": r.cluster, "lvl": r.lvl, "rank": r.rank_})
                pending = []
            # 2) 장중 손절/목표 · 시간 청산
            keep = []
            for p in positions:
                j = p["j"]
                o, h, l, c = self.O[t, j], self.H[t, j], self.L[t, j], self.C[t, j]
                if np.isnan(c):
                    if t > self.last_valid[j]:                       # 상장폐지 → 마지막 종가
                        sell(p, p["qty"], self.Cf[t, j], t, "상폐")
                    else:
                        keep.append(p)                               # 거래정지: 대기
                    continue
                sp, tp = p["stop"], p["target"]
                if sp is not None and o <= sp:
                    sell(p, p["qty"], o, t, "손절(갭)")
                elif sp is not None and l <= sp:
                    sell(p, p["qty"], sp, t, "손절")
                else:
                    if p["r1"] is not None and h >= p["r1"]:         # 3분할 1차: +1R 에서 1/3, 손절선 본전으로
                        q = math.floor(p["qty0"] / 3) if not cfg.cohort else p["qty0"] / 3
                        if q > 0:
                            sell(p, q, max(o, p["r1"]), t, "1차")
                        p["r1"] = None
                        p["stop"] = p["entry"]
                    if tp is not None and p["qty"] > 0 and h >= tp:
                        q = p["qty"] if cfg.exit != "app3" else min(p["qty"], math.floor(p["qty0"] / 3) or p["qty"])
                        sell(p, q, max(o, tp), t, "목표")
                        p["target"] = None
                if p["qty"] > 1e-9 and t >= p["t_out"]:
                    sell(p, p["qty"], c, t, "20일")
                if p["qty"] > 1e-9:
                    keep.append(p)
            positions = keep
            # 3) 종가 평가
            val = sum(p["qty"] * self.Cf[t, p["j"]] for p in positions)
            eq[t] = cash + val
            expo[t] = val / eq[t] if eq[t] > 0 else 0
            # 4) 신호일: 다음날 매수 대상 선정
            if t in sig and not (cfg.regime and not self.kon[t]):
                g = sig[t]
                if cfg.cohort:
                    pending = list(g.itertuples())
                else:
                    held = {p["code"] for p in positions}
                    free = min(N - len(positions), cap)
                    per = eq[t] / N
                    ccount = pd.Series([p["cl"] for p in positions]).value_counts().to_dict()
                    ccap = math.floor(N * cfg.cluster_cap) if cfg.cluster_cap else N
                    for r in g.itertuples():
                        if free <= 0:
                            break
                        if r.code in held or r.close * (1 + BUY_C) > per or ccount.get(r.cluster, 0) >= ccap:
                            continue
                        pending.append(r)
                        held.add(r.code)
                        ccount[r.cluster] = ccount.get(r.cluster, 0) + 1
                        free -= 1
        s = pd.Series(eq, index=self.cal).iloc[self.t0:end_t + 1].ffill()
        return s, pd.Series(expo, index=self.cal).iloc[self.t0:end_t + 1], pd.DataFrame(trades)


# ------------------------------------------------------------------ 지표
def metrics(eq: pd.Series, expo: pd.Series | None = None, trades: pd.DataFrame | None = None) -> dict:
    r = eq.pct_change().dropna()
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    dd = eq / eq.cummax() - 1
    out = {"총수익": eq.iloc[-1] / eq.iloc[0] - 1, "연수익(CAGR)": (eq.iloc[-1] / eq.iloc[0]) ** (1 / yrs) - 1,
           "연변동성": r.std() * np.sqrt(252), "샤프": r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else np.nan,
           "최대낙폭": dd.min()}
    if expo is not None:
        out["평균 투자비중"] = expo.mean()
    if trades is not None and len(trades):
        out["거래수"] = len(trades)
        out["승률"] = (trades.ret > 0).mean()
        out["거래당 평균"] = trades.ret.mean()
    return out


def yearly(eq: pd.Series) -> pd.Series:
    e = eq.groupby(eq.index.year).last()
    first = eq.iloc[0]
    return e / pd.concat([pd.Series([first], index=[e.index[0] - 1]), e]).shift(1).iloc[1:] - 1


def half_metrics(eq: pd.Series) -> dict:
    out = {}
    for name, a, b in HALVES:
        e = eq.loc[a:b]
        m = metrics(e)
        out[name] = (m["연수익(CAGR)"], m["최대낙폭"], m["샤프"])
    return out


def universe_sleeves(c: pd.DataFrame, cal: pd.DatetimeIndex) -> pd.Series:
    """유니버스 전체 동일가중 기준선 (근사): 신호일 코호트 20일 비용후 평균수익, 4개 슬리브가 주마다 번갈아 재투자."""
    c = c[c[H20].notna()]
    coh = (c.groupby("date")[H20].mean() - config.ROUND_TRIP_COST).sort_index()
    sleeves = np.ones(4) * CAPITAL / 4
    pts = {}
    for i, (d, r) in enumerate(coh.items()):
        sleeves[i % 4] *= 1 + r
        pts[d] = sleeves.sum()
    s = pd.Series(pts)
    return pd.concat([pd.Series([CAPITAL], index=[s.index[0] - pd.Timedelta(days=1)]), s])


# ------------------------------------------------------------------ 실행
VARIANTS = [
    Cfg("기본: 10칸·순위순·주 최대 3·20일 보유"),
    Cfg("5칸", slots=5), Cfg("15칸", slots=15), Cfg("20칸", slots=20),
    Cfg("10칸 한 번에 채우기(주 최대 10)", cap=10),
    Cfg("확신도 상→중→하 순", order="conf"), Cfg("확신도 하 제외", order="excl_low"),
    Cfg("[탐색] 순위 상위 10 건너뛰기", order="skip10"), Cfg("[탐색] 순위 낮은 순(매수 등급 안)", order="rank_asc"),
    Cfg("[탐색] 저변동 순(ATR 낮은 순)", order="lowvol"),
    Cfg("[탐색] 무작위 1", order="random1"), Cfg("[탐색] 무작위 2", order="random2"), Cfg("[탐색] 무작위 3", order="random3"),
    Cfg("같은 그룹 최대 50%", cluster_cap=0.5),
    Cfg("KOSPI 200일선 아래 신규 중단", regime=True),
    Cfg("손절 7%", exit="pct", stop=0.07), Cfg("손절 10%", exit="pct", stop=0.10), Cfg("손절 15%", exit="pct", stop=0.15),
    Cfg("ATR 손절 2배", exit="atr", stop=2.0), Cfg("ATR 손절 3배", exit="atr", stop=3.0),
    Cfg("ATR 손절 2배 + 목표 3배", exit="atr_tgt", stop=2.0, target=3.0),
    Cfg("앱 계획: 손절·목표 전량", exit="app"), Cfg("앱 계획: 3분할 매도·본전 손절", exit="app3"),
]
BENCH = [
    Cfg("[기준] 매수 등급 전체 동일가중", universe="buy", cohort=True),
    Cfg("[기준] 주간 상위 5 동일가중", universe="top5", cohort=True),
]


def fmt(x, pct=True, d=1):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "-"
    return f"{x * 100:+.{d}f}%" if pct else f"{x:.2f}"


def main():
    t0 = time.time()
    cands = prep()
    print(f"후보 {len(cands):,}행, 매수 {int((cands.grade == '매수').sum()):,}", flush=True)
    sim = Sim(cands)
    rows, curves, ylist = [], {}, {}
    base_trades = None
    for cfg in BENCH + VARIANTS:
        eq, ex, tr = sim.run(cfg)
        m = metrics(eq, ex, tr if not cfg.cohort else None)
        h = half_metrics(eq)
        rows.append({"변형": cfg.name, **m, **{f"{k} CAGR": v[0] for k, v in h.items()},
                     **{f"{k} MDD": v[1] for k, v in h.items()}, **{f"{k} 샤프": v[2] for k, v in h.items()}})
        curves[cfg.name] = eq
        ylist[cfg.name] = yearly(eq)
        if cfg is VARIANTS[0]:
            base_trades = tr
        print(f"  {cfg.name:<32} CAGR {m['연수익(CAGR)']:+.1%}  MDD {m['최대낙폭']:+.1%}  샤프 {m['샤프']:.2f}", flush=True)
    uni = universe_sleeves(sim.c, sim.cal)
    kospi = sim.kospi.loc[curves[VARIANTS[0].name].index] / sim.kospi.loc[curves[VARIANTS[0].name].index[0]] * CAPITAL
    for nm, eq in [("[기준] 유니버스 전체 동일가중(근사)", uni), ("[기준] KOSPI 보유", kospi)]:
        m, h = metrics(eq), half_metrics(eq)
        if nm.startswith("[기준] 유니버스"):            # 주 단위 근사 곡선 → 일간 샤프 의미 없음
            m["샤프"] = np.nan
            h = {k: (v[0], v[1], np.nan) for k, v in h.items()}
        rows.append({"변형": nm, **m, **{f"{k} CAGR": v[0] for k, v in h.items()},
                     **{f"{k} MDD": v[1] for k, v in h.items()}, **{f"{k} 샤프": v[2] for k, v in h.items()}})
        curves[nm] = eq
        ylist[nm] = yearly(eq)
    res = pd.DataFrame(rows).set_index("변형")
    Y = pd.DataFrame(ylist).T
    pd.DataFrame(curves).to_csv(config.REPORT_DIR / "p2h_equity.csv", encoding="utf-8-sig")
    base_trades.to_parquet(config.REPORT_DIR / "p2h_trades.parquet", index=False)
    write_report(res, Y, base_trades, time.time() - t0)
    print(f"완료 {time.time() - t0:.0f}초 → reports/p2h_portfolio.md")


def write_report(res: pd.DataFrame, Y: pd.DataFrame, tr: pd.DataFrame, secs: float):
    base = res.loc[VARIANTS[0].name]
    L = ["# P2-h 리포트: 슬롯 포트폴리오 · 손절/목표가 백테스트", "",
         f"- 기간 2019-01 ~ 2026-11 (P2-e walk-forward OOS 신호, 주 1회 신호), 자본 {CAPITAL:,}원, 정수 주, 왕복 비용 약 0.43%",
         "- 공통: 빈 칸만 채움 · 다음날 시가 매수 · 칸 금액 = 전일 평가금액/N · 기본 청산 = 신호일+20거래일 종가",
         "- 2019~2022 / 2023~2026 두 구간 모두에서 기본보다 나은 변형만 채택 후보", "",
         "## 1. 전체 성과", "",
         "| 변형 | 연수익 | 최대낙폭 | 샤프 | 투자비중 | 거래수 | 승률 | 거래당 | 19~22 연수익 / MDD | 23~26 연수익 / MDD |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for n, r in res.iterrows():
        L.append(f"| {n} | {fmt(r['연수익(CAGR)'])} | {fmt(r['최대낙폭'])} | {fmt(r['샤프'], False)} | "
                 f"{fmt(r.get('평균 투자비중'), d=0)} | {'' if pd.isna(r.get('거래수')) else int(r['거래수'])} | "
                 f"{fmt(r.get('승률'), d=0)} | {fmt(r.get('거래당 평균'))} | "
                 f"{fmt(r['2019~2022 CAGR'])} / {fmt(r['2019~2022 MDD'])} | {fmt(r['2023~2026 CAGR'])} / {fmt(r['2023~2026 MDD'])} |")
    L += ["", "## 2. 연도별 수익", "", "| 변형 | " + " | ".join(str(c) for c in Y.columns) + " |",
          "|---|" + "---|" * len(Y.columns)]
    for n, r in Y.iterrows():
        L.append(f"| {n} | " + " | ".join(fmt(v) for v in r) + " |")
    L += ["", "## 3. 두 구간 모두에서 기본보다 나은 변형 (연수익·샤프 기준)", ""]
    ok = []
    for n, r in res.iterrows():
        if n.startswith("[") or n == VARIANTS[0].name:
            continue
        better = all(r[f"{h} CAGR"] > base[f"{h} CAGR"] and r[f"{h} 샤프"] > base[f"{h} 샤프"] for h, _, _ in HALVES)
        if better:
            ok.append(n)
    L.append("- " + (", ".join(ok) if ok else "없음 (기본 규칙 유지)"))
    if len(tr):
        L += ["", "## 4. 기본 규칙 거래 상세", "",
              f"- 거래 {len(tr)}건, 승률 {(tr.ret > 0).mean():.0%}, 평균 {tr.ret.mean():+.2%}, 중앙 {tr.ret.median():+.2%}",
              f"- 20일 회전 비용: 연 약 12.6회 × 왕복 0.43% ≈ 연 5.4% (모든 변형 공통 부담)",
              f"- 청산 사유: {tr.why.value_counts().to_dict()}",
              f"- 확신도별 평균: {tr.groupby('lvl').ret.agg(['size', 'mean']).round(4).to_dict('index')} (0=하, 1=중, 2=상)"]
    L += ["", f"_실행 {secs:.0f}초. 재현: `.venv\\Scripts\\python.exe -m scripts.p2h_portfolio`_"]
    (config.REPORT_DIR / "p2h_portfolio.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
