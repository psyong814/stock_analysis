"""앱 서비스 계층: 운영 모델·최신 등급·그룹 자산을 읽어 화면용 JSON 을 만든다."""
from __future__ import annotations

import math
import threading

import joblib
import numpy as np
import pandas as pd

import config
from core import analog, index_timing, live
from core.data_loader import fetch_listing
from core.features import shape_vectors
from core.recommend import HOLD_DAYS, VALIDATED, Production, explain

NORMAL_BUY_SHARE = 0.07          # P2-e 검증 기간 매수 등급 평균 비중
CONCENTRATION_LIMIT = 0.12


def _py(x):
    if isinstance(x, dict):
        return {str(k): _py(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_py(v) for v in x]
    if isinstance(x, np.ndarray):
        return [_py(v) for v in x.tolist()]
    if isinstance(x, (np.floating, float)):
        return None if (isinstance(x, float) or isinstance(x, np.floating)) and math.isnan(x) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, (pd.Timestamp, np.datetime64)):
        return str(pd.Timestamp(x).date())
    if hasattr(x, "isoformat"):
        return x.isoformat()
    return x


class Service:
    def __init__(self):
        self._lock = threading.Lock()
        self._mtime = None
        self.reload()

    def _files_mtime(self):
        return tuple(p.stat().st_mtime if p.exists() else 0 for p in (live.CS_PATH, live.ASSETS_PATH, analog.ANALOG_PATH))

    def fresh(self):
        """데이터 파일(최신 등급·자산)이 바뀌었으면 자동으로 다시 읽는다 — 서버 재시작 불필요."""
        if self._files_mtime() != self._mtime:
            self.reload()

    def reload(self):
        with self._lock:
            self._mtime = self._files_mtime()
            self.prod = Production.load()
            self.cs = pd.read_parquet(live.CS_PATH)
            self.assets = joblib.load(live.ASSETS_PATH)
            self.analog = joblib.load(analog.ANALOG_PATH) if analog.ANALOG_PATH.exists() else None
            self.listing = fetch_listing()
            self.names = self.listing.set_index("code")["name"].to_dict()
            self.fund = pd.read_parquet(live.FUND_PATH).set_index("code") if live.FUND_PATH.exists() else pd.DataFrame()
            try:
                self.regime = index_timing.current_signal(index_timing.load_kospi(), 1)
            except Exception:  # noqa: BLE001
                self.regime = None

    def group_class(self, c: int) -> str:
        if c in self.prod.avoid:
            return "회피군"
        if c in self.prod.good:
            return "기대값+"
        return "중립군"

    # ------------------------------------------------------------ 공통
    def status(self) -> dict:
        uni = self.cs[self.cs.in_universe]
        share = (uni.grade == "매수").mean()
        return _py({"asof": self.cs["date"].max(), "model_trained_until": self.prod.trained_until,
                    "n_stocks": len(self.cs), "n_universe": len(uni),
                    "grades": uni.grade.value_counts().to_dict(), "buy_share": share,
                    "concentration": share > CONCENTRATION_LIMIT, "normal_buy_share": NORMAL_BUY_SHARE,
                    "regime": (self.regime or {}).get("state")})

    def search(self, q: str, limit: int = 15) -> list[dict]:
        q = (q or "").strip()
        if not q:
            return []
        cs = self.cs[["code", "name", "market", "grade"]]
        hit = cs[cs.code.str.startswith(q) | cs.name.fillna("").str.contains(q, case=False, regex=False)]
        hit = hit.assign(exact=(hit.name == q) | (hit.code == q)).sort_values(["exact", "name"], ascending=[False, True])
        return _py(hit.head(limit).drop(columns="exact").to_dict("records"))

    # ------------------------------------------------------------ 종목 분석
    def analyze(self, code: str, capital: float, hold: int = 20, risk: float = 0.02,
                max_pos: int = config.MAX_POSITIONS, min_n: int = 300) -> dict:
        r = self.cs[self.cs.code == code]
        if r.empty:
            return {"error": "분석할 수 없는 종목입니다 (최근 거래 데이터 없음, 상장 1년 미만, 거래정지 등)."}
        row = r.iloc[0]
        hold = hold if hold in (5, 10, 20) else 20
        e = explain(row, self.prod, capital / max_pos * config.MAX_POSITIONS)
        c = int(row.cluster)
        hs = self.assets["hstats"][c]
        H = hs[hold]
        warnings = []
        if not row.in_universe:
            warnings.append("유동성·시가총액 기준(20일 평균 거래대금 10억·시총 500억 등) 미달 종목: 검증 대상 밖이라 신뢰도가 낮습니다.")
        if row.match_conf < 0.10:
            warnings.append(f"패턴이 두 그룹의 경계에 있습니다(확신도 {row.match_conf:.0%}). 2순위 그룹 '{e['second_group']}'도 참고하세요.")
        if H["n"] < min_n:
            warnings.append(f"그룹 표본 {H['n']}개 < 최소 표본수 {min_n}개: 통계 신뢰도가 낮습니다.")
        st = self.status()
        if row.grade == "매수" and st["concentration"]:
            warnings.append(f"오늘 매수 등급이 유니버스의 {st['buy_share']:.0%}로 평소({NORMAL_BUY_SHARE:.0%})보다 많습니다. "
                            "시장 급락 후 반등 기대가 겹친 신호일 수 있어, 여러 종목을 동시에 사면 같은 방향에 집중됩니다.")
        if self.regime and self.regime["state"].startswith("OFF") and row.grade == "매수":
            warnings.append("KOSPI가 하락 추세(OFF) 구간입니다. 개별 매수 신호도 보수적으로(분할·소액) 접근하세요.")
        if hold != HOLD_DAYS:
            warnings.append(f"등급(매수/중립/회피)은 {HOLD_DAYS}일 보유 기준으로 검증되었습니다. {hold}일 통계는 참고용입니다.")

        price = self._price(code)
        price = price[price.index <= pd.Timestamp(row["date"])]       # 등급 기준일까지만 (갱신 중 불일치 방지)
        my_shape = shape_vectors(price["close"].to_numpy(), np.array([len(price) - 1]))[0]
        plan = self._plan(row, hs, capital, risk, max_pos, hold)
        an = self._analog(row, my_shape)
        if an and row.grade == "회피" and row.get("avoid_strength") in ("강", "약"):
            warnings.insert(0, "회피 강도 '강': 비슷했던 과거 사례들도 대체로 약했습니다 (검증: 이후 20일 평균 −1.6%)."
                            if row.avoid_strength == "강" else
                            "회피 강도 '약': 회피 등급이지만 비슷했던 과거 사례 결과는 상대적으로 양호했습니다 (검증: 이후 20일 평균 −0.5%). 보유 중이면 급하게 던질 필요는 낮습니다.")
        return _py({
            "code": code, "name": self.names.get(code, code), "market": row.market, "date": row["date"],
            "close": row.close, "change": price["close"].pct_change().iloc[-1], "mcap": row.mcap,
            "recommendation": e, "warnings": warnings, "hold": hold,
            "timing": {"grade": row.grade, "p_up": H["p_up"], "p_down": 1 - H["p_up"], "mean": H["mean"], "median": H["median"],
                       "n": H["n"], "q10": H["q10"], "q90": H["q90"], "validated": VALIDATED[row.grade]},
            "group": {"id": c, "name": self.prod.names[c], "class": self.group_class(c), "conf": row.match_conf,
                      "second": self.prod.names[int(row.cluster2)], "rank": row.rank_,
                      **self._rank_pos(row.score)},
            "similarity": self._group_sims(row),
            "regime": {"state": (self.regime or {}).get("state"), "rule": (self.regime or {}).get("rule")},
            "plan": plan,
            "chart": self._chart(price),
            "pattern": {"mine": my_shape, "group": self.assets["mean_shape"][c],
                        "future": an if an else self.assets.get("fpath", {}).get(c),
                        "future_src": f"비슷했던 과거 사례 {an['k']}개" if an else f"같은 그룹 G{c} 과거 사례"},
            "analog": an,
            "dist": {"bins": self.assets["bins"], "counts": self.assets["hist"][c][hold]},
            "similar": self._similar(row, c),
            "indicators": {k: row[k] for k in ("rsi14", "bb_pctb", "ma_dist_20", "ma_dist_60", "ma_dist_200", "r20", "r120",
                                               "dd_250", "vol_ratio_5_60", "atr_pct")},
        })

    def _rank_pos(self, score: float) -> dict:
        """오늘 유니버스 안에서 모델 점수 순위 (1위 = 점수 최고). 유니버스 밖 종목도 유니버스 점수 사이 위치로 계산."""
        u = self.cs.loc[self.cs.in_universe, "score"].to_numpy()
        return {"rank_pos": int((u > score).sum()) + 1, "n_uni": int(len(u))}

    def _group_sims(self, row: pd.Series) -> list[dict]:
        emb = self.prod.km.embed(row.to_frame().T)
        d = self.prod.km.km_.transform(emb)[0]
        w = 1 / np.maximum(d, 1e-9) ** 2
        w = w / w.sum()
        order = np.argsort(-w)
        return [{"id": int(i), "name": self.prod.names[int(i)], "sim": float(w[i]), "class": self.group_class(int(i)),
                 "ret20": self.assets["hstats"][int(i)][20]["mean"]} for i in order]

    def _plan(self, row, hs, capital, risk, max_pos, hold) -> dict:
        close = float(row.close)
        stop_pct = max(abs(hs["mae"]) * 1.5, 0.03)                     # 그룹 10일 최대하락 중앙 × 1.5 (최소 3%)
        target_pct = max(hs["mfe"], stop_pct * 1.5)
        per = capital / max_pos
        risk_amt = capital * risk / stop_pct
        amount = min(per, risk_amt)
        shares = int(amount // close) if close > 0 else 0
        s1, s2 = int(shares * 0.4), int(shares * 0.3)
        s3 = shares - s1 - s2
        stop, r1, target = close * (1 - stop_pct), close * (1 + stop_pct), close * (1 + target_pct)
        sell1, sell2 = shares // 3, shares // 3
        sell3 = shares - sell1 - sell2
        rows = [
            {"step": "1차 매수", "cond": "다음 거래일 시가 이후 확인 진입", "ratio": "40%", "qty": s1, "amount": s1 * close, "price": close, "side": "buy"},
            {"step": "2차 매수", "cond": "+1~2% 상승 후 지지 확인 / 20일선 눌림", "ratio": "30%", "qty": s2, "amount": s2 * close, "price": close * 1.015, "side": "buy"},
            {"step": "3차 매수", "cond": "거래량 동반 재상승", "ratio": "30%", "qty": s3, "amount": s3 * close, "price": None, "side": "buy"},
            {"step": "1차 매도", "cond": f"+1R(+{stop_pct:.1%}) 도달 → 손절선 본전으로 상향", "ratio": "1/3", "qty": sell1, "amount": None, "price": r1, "side": "sell"},
            {"step": "2차 매도", "cond": "목표가(그룹 최대상승 중앙값)", "ratio": "1/3", "qty": sell2, "amount": None, "price": target, "side": "sell"},
            {"step": "3차 매도", "cond": f"트레일링 스톱 또는 {hold}거래일 시간청산", "ratio": "나머지", "qty": sell3, "amount": None, "price": None, "side": "sell"},
            {"step": "손절", "cond": "전량 · 손절가 이탈 또는 회피 등급 전환", "ratio": "100%", "qty": shares, "amount": None, "price": stop, "side": "stop"},
        ]
        return {"applicable": row.grade == "매수", "amount": shares * close, "per_max": per, "risk_amount": risk_amt,
                "risk": risk, "max_loss": shares * close * stop_pct, "max_loss_pct": shares * close * stop_pct / capital if capital else 0,
                "stop": stop, "target": target, "stop_pct": stop_pct, "target_pct": target_pct, "hold": hold,
                "exp": self.assets["hstats"][int(row.cluster)][hold]["mean"], "rows": rows}

    def _price(self, code: str) -> pd.DataFrame:
        return pd.read_parquet(config.PRICE_DIR / f"{code}.parquet").tail(320)

    def _chart(self, p: pd.DataFrame) -> dict:
        c = p["close"].astype(float)
        ma = {n: c.rolling(n).mean() for n in (20, 60, 120)}
        sd = c.rolling(20).std()
        p = p.tail(250)
        idx = p.index

        def series(s):
            s = s.reindex(idx)
            return [{"time": str(t.date()), "value": float(v)} for t, v in s.items() if pd.notna(v)]
        return {
            "candles": [{"time": str(t.date()), "open": float(o), "high": float(h), "low": float(l), "close": float(cl)}
                        for t, o, h, l, cl in zip(idx, p.open, p.high, p.low, p.close)],
            "volume": [{"time": str(t.date()), "value": float(v), "up": bool(cl >= o)} for t, v, o, cl in zip(idx, p.volume, p.open, p.close)],
            "ma20": series(ma[20]), "ma60": series(ma[60]), "ma120": series(ma[120]),
            "bb_up": series(ma[20] + 2 * sd), "bb_dn": series(ma[20] - 2 * sd),
        }

    def _analog(self, row: pd.Series, my_shape: np.ndarray) -> dict | None:
        """유사 사례 K=200 예측 (모양+맥락). 등급은 바꾸지 않고 참고 예측·회피 강도로만 사용 (P2-f)."""
        if self.analog is None:
            return None
        shape = np.asarray(row["shape"]) if "shape" in row and row["shape"] is not None else my_shape
        q = analog.query(self.analog, shape, row[analog.CTX].to_numpy("float64"), code=row.code)
        for x in q["cases"]:
            x["name"] = self.names.get(x["code"], x["code"])
        uni = self.cs[self.cs.in_universe & self.cs.an_ex_raw.notna()] if "an_ex_raw" in self.cs else None
        q["rank"] = float((uni.an_ex_raw < q["raw"]["ex20"]).mean()) if uni is not None and len(uni) else None
        q["avoid_strength"] = row.get("avoid_strength")
        q["n_pos8"] = sum(x["h20"] > 0 for x in q["cases"])
        return q

    def _similar(self, row: pd.Series, c: int, k: int = 6) -> list[dict]:
        case = self.assets["cases"][c]
        q = self.prod.km.embed(row.to_frame().T)[0]
        d = np.linalg.norm(case["emb"] - q, axis=1)
        out, seen = [], set()
        for i in np.argsort(d):
            code = case["code"][i]
            if code in seen or code == row.code:
                continue
            seen.add(code)
            out.append({"code": code, "name": self.names.get(code, code), "date": case["date"][i], "h20": case["h20"][i],
                        "sim": float(1 / (1 + d[i]))})
            if len(out) >= k:
                break
        return out

    # ------------------------------------------------------------ 그룹(패턴) 탐색
    def groups(self, hold: int = 20) -> dict:
        hold = hold if hold in (5, 10, 20) else 20
        uni = self.cs[self.cs.in_universe]
        out = []
        for c in range(self.prod.km.k):
            hs = self.assets["hstats"][c]
            today = uni[uni.cluster == c]
            rep = today.sort_values("match_conf", ascending=False)          # 대표 종목 = 그룹 중심에 가장 가까운(확신도 높은) 종목
            out.append({"id": c, "name": self.prod.names[c], "class": self.group_class(c),
                        "shape": self.assets["mean_shape"][c], "stats": hs[hold], "mae": hs["mae"], "mfe": hs["mfe"],
                        "fwd": {h: hs[h]["mean"] for h in (5, 10, 20)}, "fwd_med": {h: hs[h]["median"] for h in (5, 10, 20)},
                        "years": hs["years"], "hist": self.assets["hist"][c][hold],
                        "future": self.assets.get("fpath", {}).get(c),
                        "today_n": len(today), "today_share": len(today) / max(len(uni), 1),
                        "grades": today.grade.value_counts().to_dict(),
                        "representatives": [{"code": x.code, "name": x["name"], "grade": x.grade, "conf": x.match_conf,
                                             "rank": x.rank_, "close": x.close, "change": x.get("change"),
                                             "shape": list(x["shape"]) if "shape" in x else None}
                                            for _, x in rep.head(12).iterrows()]})
        out.sort(key=lambda g: -g["stats"]["mean"])
        return _py({"hold": hold, "bins": self.assets["bins"], "groups": out})

    # ------------------------------------------------------------ 백테스트 / 재무 / 모델
    def backtest(self) -> dict:
        return _py(self.assets.get("backtest", {}))

    def fundamentals(self, code: str) -> dict:
        if self.fund.empty or code not in self.fund.index:
            return {"error": "재무 데이터 없음 (DART 미제출·금융업 등)"}
        f = self.fund.loc[code]
        q = {1: "1분기", 2: "반기", 3: "3분기", 4: "사업보고서"}
        uni = self.fund
        def pctile(col, higher_better=True):
            v = f[col]
            if pd.isna(v):
                return None
            s = uni[col].dropna()
            p = (s < v).mean()
            return p if higher_better else 1 - p
        return _py({"code": code, "name": self.names.get(code, code), "report": f"{int(f.year)}년 {q[int(f.q)]}", "avail": f.avail,
                    "rev_ttm": f.rev_ttm, "op_ttm": f.op_ttm, "ni_ttm": f.ni_ttm, "equity": f.equity, "liab": f.liab,
                    "per": f.per, "pbr": f.pbr, "psr": f.psr, "roe": f.roe, "op_margin": f.op_margin, "debt_ratio": f.debt_ratio,
                    "rev_growth": f.rev_growth, "op_growth": f.op_growth,
                    "pct": {"roe": pctile("roe"), "op_margin": pctile("op_margin"), "debt_ratio": pctile("debt_ratio", False),
                            "rev_growth": pctile("rev_growth")},
                    "flags": [m for m, cond in (("자본잠식", f.equity <= 0), ("최근 1년 적자", f.ni_ttm < 0),
                                                ("부채비율 200% 초과", f.debt_ratio > 2), ("영업적자", f.op_ttm < 0)) if bool(cond)]})

    def model_info(self) -> dict:
        st = self.prod.cluster_stats
        return _py({"trained_until": self.prod.trained_until, "k": self.prod.km.k, "pca_dims": self.prod.km.pca_.n_components_,
                    "n_train": int(st.n.sum()), "avoid": [self.prod.names[c] for c in sorted(self.prod.avoid)],
                    "good": [self.prod.names[c] for c in sorted(self.prod.good)], "hold_days": HOLD_DAYS,
                    "rules": {"회피": "시장대비 하위 3개 그룹 매칭 또는 모델 순위 하위 20%",
                              "매수": "회피 아님 + 그룹 20일 기대값>0 + 모델 순위 상위 30%", "중립": "나머지"},
                    "validated": VALIDATED})

    # ------------------------------------------------------------ 오늘의 추천 / 시장
    def recommendations(self, capital: float, max_pos: int = config.MAX_POSITIONS, top: int = 10) -> dict:
        uni = self.cs[self.cs.in_universe]
        buy = uni[uni.grade == "매수"].sort_values("rank_", ascending=False)
        per = capital / max_pos
        items = [{"code": r.code, "name": r["name"], "close": r.close, "group": self.prod.names[int(r.cluster)],
                  "rank": r.rank_, **self._rank_pos(r.score), "match_conf": r.match_conf, "amount": per,
                  "an8": None if pd.isna(r.get("an8_pos", np.nan)) else int(r.an8_pos),
                  "pick": bool(pd.notna(r.get("an8_pos", np.nan)) and r.an8_pos >= 7),
                  "group_ret20": self.assets["hstats"][int(r.cluster)][20]["mean"]}
                 for _, r in buy.head(top).iterrows()]
        avoid = uni[uni.grade == "회피"].sort_values("rank_").head(10)
        return _py({"status": self.status(), "buy": items, "n_buy": len(buy), "hold_days": HOLD_DAYS,
                    "avoid_examples": [{"code": r.code, "name": r["name"], "group": self.prod.names[int(r.cluster)], "rank": r.rank_}
                                       for _, r in avoid.iterrows()],
                    "group_mix": buy.cluster.map(self.prod.names).value_counts().to_dict(),
                    "an8_all": [{"code": r.code, "name": r["name"], "an8": int(r.an8_pos)} for _, r in buy.iterrows()
                                if "an8_pos" in buy and pd.notna(r.an8_pos) and r.an8_pos >= 7]})

    def tracking(self) -> dict:
        from core import paper, tracking
        return _py({**tracking.summary(), "paper": paper.load()})

    def market(self) -> dict:
        c = index_timing.load_kospi()
        s = index_timing.current_signal(c, 1)
        k = c.tail(250)
        return _py({**s, "series": [{"time": str(t.date()), "value": float(v)} for t, v in k.items()]})
