"""추천 성과 실전 기록 (전진 검증, forward test).

매일 갱신(build_live) 때 그날의 등급·추천을 **한 번만** 저장(이후 수정하지 않음)하고,
이후 실제 시세로 5/10/20거래일 결과를 채운다. 자동매매 전환 여부는 미리 정한 기준(CRITERIA)으로 판단.

  data/tracking/snapshots.parquet : (asof, code) 유니버스 전 종목의 그날 등급·순위·추천 여부  [추가만, 수정 금지]
  data/tracking/outcomes.parquet  : (asof, code) 진입가(다음날 시가)·h일 후 종가·비용 후 수익  [매번 재계산]

수익 정의 = 검증(P2-e)과 동일: 신호일 다음 거래일 시가 진입 → 신호일+h 거래일 종가 청산, 왕복비용 0.43% 차감.
"""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

import config
from core.data_loader import load_panel

TRACK_DIR = config.DATA_DIR / "tracking"
TRACK_DIR.mkdir(exist_ok=True)
SNAP_PATH = TRACK_DIR / "snapshots.parquet"
OUT_PATH = TRACK_DIR / "outcomes.parquet"
HORIZONS = (5, 10, 20)
N_REC = 5
N_TOP, AN8_MIN = 10, 7   # 매수 대상 = 매수 등급 모델 순위 상위 10 중 '비슷한 과거 사례 8개' 중 7개 이상 플러스 (사용자 결정 2026-12-04)


def pick_flags(g: pd.DataFrame) -> pd.Series:
    """하루치 스냅샷(g) → 매수 대상 여부. 사례 기록(an8_pos)이 없는 날은 모두 False."""
    if "an8_pos" not in g:
        return pd.Series(False, index=g.index)
    top = g[g.grade == "매수"].sort_values("rank_", ascending=False).head(N_TOP)
    return g.index.isin(top.index[top.an8_pos >= AN8_MIN])
CLOSE_SAFE = (15, 40)    # 이 시각 이전에는 오늘 기록 안 함 (정규장 15:30 마감 + 여유)
COLS = ["asof", "code", "name", "grade", "rank_", "cluster", "group_name", "match_conf", "an_rank", "avoid_strength",
        "close", "value_20d", "rec", "rec_rank", "an8_pos", "pick"]

# 자동매매 전환 기준 (2026-11-27 사전 등록: 결과를 본 뒤 바꾸지 않는다)
CRITERIA = {
    "min_days": 40,          # 20일 결과가 확정된 기록일 수
    "min_months": 3,         # 첫 기록일 ~ 마지막 확정 기록일
    "buy_excess": 0.01,      # 매수 등급 20일 평균 − 유니버스 평균 ≥ +1%p (검증 약 +1.8%p)
    "avoid_excess": 0.0,     # 회피 등급 20일 평균 − 유니버스 평균 < 0 (검증 약 −1.4%p)
    "weekly_share": 2 / 3,   # 주 단위 '매수 > 회피' 비율
    "rec_excess": 0.0,       # 추천 5종목 20일 평균 − 유니버스 평균 > 0
}


def record(cs: pd.DataFrame, trained_until=None) -> bool:
    """오늘(cs 기준일) 스냅샷 저장. 이미 그날 기록이 있으면 아무것도 하지 않는다(불변)."""
    asof = pd.Timestamp(cs["date"].max())
    now = datetime.now()
    if asof.date() == now.date() and (now.hour, now.minute) < CLOSE_SAFE:
        print(f"성과 기록 건너뜀: {now:%H:%M} 은 장 마감 전이라 오늘 시세가 종가가 아님 ({CLOSE_SAFE[0]}:{CLOSE_SAFE[1]:02d} 이후 다시 갱신)")
        return False                                             # 장중 가격으로 영구 기록되는 것 방지
    snaps = pd.read_parquet(SNAP_PATH) if SNAP_PATH.exists() else pd.DataFrame(columns=COLS)
    if len(snaps) and (pd.to_datetime(snaps["asof"]) == asof).any():
        return False
    u = cs[cs["in_universe"]].copy()
    u["asof"] = asof
    buy = u[u.grade == "매수"].sort_values("rank_", ascending=False)
    u["rec"] = u["code"].isin(buy["code"].head(N_REC))
    u["rec_rank"] = u["code"].map({c: i + 1 for i, c in enumerate(buy["code"].head(N_REC))})
    u["pick"] = pick_flags(u)
    for c in COLS:
        if c not in u:
            u[c] = np.nan
    u = u[COLS].assign(code=lambda d: d.code.astype(str), recorded_at=datetime.now().isoformat(timespec="seconds"),
                       model_until=str(pd.Timestamp(trained_until).date()) if trained_until is not None else None)
    out = pd.concat([snaps, u], ignore_index=True) if len(snaps) else u
    tmp = SNAP_PATH.with_suffix(".tmp")
    out.to_parquet(tmp, index=False)
    tmp.replace(SNAP_PATH)
    return True


def update_outcomes(panel: pd.DataFrame | None = None) -> pd.DataFrame:
    """스냅샷 각 (asof, code)의 실제 결과를 현재 시세로 계산."""
    if not SNAP_PATH.exists():
        return pd.DataFrame()
    s = pd.read_parquet(SNAP_PATH, columns=["asof", "code"])
    s["asof"] = pd.to_datetime(s["asof"])
    codes = set(s["code"].astype(str))
    if panel is None:
        panel = load_panel(["date", "code", "open", "close"])
    panel = panel[panel["code"].astype(str).isin(codes)]
    cal = pd.Index(sorted(panel["date"].unique()))
    rows = []
    for code, d in panel.groupby(panel["code"].astype(str), sort=False):
        d = d.set_index("date").reindex(cal)
        last = d["close"].last_valid_index()
        op = d["open"].to_numpy()
        cl = d["close"].ffill().to_numpy()                       # 거래정지 구간은 마지막 종가 유지
        for t in s.loc[s.code == code, "asof"]:
            i = cal.get_indexer([t])[0]
            r = {"asof": t, "code": code}
            if i < 0 or i + 1 >= len(cal) or np.isnan(op[i + 1]):
                rows.append(r)
                continue
            r["entry_date"], r["entry"] = cal[i + 1], float(op[i + 1])
            for h in HORIZONS:
                j = i + h                                        # 신호일 + h 거래일 종가 청산
                if j < len(cal):
                    r[f"ret{h}"] = cl[j] / r["entry"] - 1 - config.ROUND_TRIP_COST
            r["days"] = int(len(cal) - 1 - i)                     # 신호일 이후 지난 거래일 수
            r["last_close"] = float(cl[-1])
            r["halted"] = bool(last < cal[-1])                   # 최근 시세 없음(거래정지·상폐)
            rows.append(r)
    o = pd.DataFrame(rows)
    o.to_parquet(OUT_PATH, index=False)
    return o


def _excess(df: pd.DataFrame, col: str) -> pd.Series:
    return df[col] - df.groupby("asof")[col].transform("mean")


def summary() -> dict:
    """성과 기록 화면용 요약."""
    if not SNAP_PATH.exists():
        return {"n_days": 0}
    s = pd.read_parquet(SNAP_PATH)
    s["asof"] = pd.to_datetime(s["asof"])
    o = pd.read_parquet(OUT_PATH) if OUT_PATH.exists() else pd.DataFrame(columns=["asof", "code"])
    o["asof"] = pd.to_datetime(o["asof"])
    d = s.merge(o, on=["asof", "code"], how="left")
    for h in HORIZONS:
        if f"ret{h}" not in d:
            d[f"ret{h}"] = np.nan
        d[f"ex{h}"] = _excess(d, f"ret{h}")
    days = sorted(d["asof"].unique())
    out = {"n_days": len(days), "first": days[0], "last": days[-1], "criteria": CRITERIA, "horizons": HORIZONS}

    # 등급별 (날짜 가중: 날짜별 평균 → 평균)
    by = {}
    an8 = d["an8_pos"] if "an8_pos" in d else pd.Series(np.nan, index=d.index)
    d["pick"] = np.concatenate([pick_flags(g) for _, g in d.groupby("asof", sort=False)]) if len(d) else False
    d["buy_rank"] = d[d.grade == "매수"].groupby("asof")["rank_"].rank(ascending=False, method="first")
    extra = [("매수대상", d[d.pick]), ("사례8", d[(d.grade == "매수") & (an8 == 8)]), ("사례7", d[(d.grade == "매수") & (an8 >= 7)])]
    for g, x in list(d.groupby("grade")) + [("추천5", d[d.rec.astype(bool)]), ("전체", d)] + extra:
        if not len(x):
            continue
        r = {"n_rows": int(len(x)), "n_days": int(x["asof"].nunique())}
        for h in HORIZONS:
            v = x.dropna(subset=[f"ret{h}"])
            dd = v.groupby("asof")
            r[f"days{h}"] = int(v["asof"].nunique())
            r[f"mean{h}"] = float(dd[f"ret{h}"].mean().mean()) if len(v) else None
            r[f"ex{h}"] = float(dd[f"ex{h}"].mean().mean()) if len(v) else None
            r[f"pup{h}"] = float(dd[f"ret{h}"].apply(lambda z: (z > 0).mean()).mean()) if len(v) else None
        by[g] = r
    out["by_grade"] = by

    # 주 단위 매수 vs 회피 (20일 확정분)
    v = d.dropna(subset=["ex20"])
    wk = v.assign(week=v["asof"].dt.to_period("W").astype(str)).groupby(["week", "grade"])["ex20"].mean().unstack()
    weekly = []
    if {"매수", "회피"} <= set(wk.columns):
        wk = wk.dropna(subset=["매수", "회피"])
        weekly = [{"week": w, "buy": float(r["매수"]), "avoid": float(r["회피"])} for w, r in wk.iterrows()]
    out["weekly"] = weekly

    # 기준 판정
    b, a, rc = by.get("매수", {}), by.get("회피", {}), by.get("추천5", {})
    done_days = sorted(v["asof"].unique())
    months = ((done_days[-1] - days[0]).days / 30.4) if done_days else 0
    ws = (np.mean([w["buy"] > w["avoid"] for w in weekly]) if weekly else None)
    C = CRITERIA

    def chk(val, ok, ready):
        return {"value": val, "ok": (bool(ok) if ready and val is not None else None)}
    out["check"] = {
        "기간": {"value": f"20일 확정 {len(done_days)}일 / 목표 {C['min_days']}일 · {months:.1f}개월 / {C['min_months']}개월",
               "ok": len(done_days) >= C["min_days"] and months >= C["min_months"]},
        "매수 등급 초과수익": chk(b.get("ex20"), (b.get("ex20") or -1) >= C["buy_excess"], len(done_days) > 0),
        "회피 등급 초과수익": chk(a.get("ex20"), (a.get("ex20") if a.get("ex20") is not None else 1) < C["avoid_excess"], len(done_days) > 0),
        "주 단위 매수>회피": chk(ws, (ws or 0) >= C["weekly_share"], bool(weekly)),
        "추천 5종목 초과수익": chk(rc.get("ex20"), (rc.get("ex20") or -1) > C["rec_excess"], len(done_days) > 0),
    }
    out["ready"] = bool(out["check"]["기간"]["ok"])
    out["pass"] = out["ready"] and all(x["ok"] for x in out["check"].values())

    # 추천 종목 목록 (최근 순) — 매수 대상(새 규칙)과 이전 규칙(상위 5)
    def rec_rows(r, rank_col):
        return [{"asof": x["asof"], "code": x.code, "name": x["name"], "rank": None if pd.isna(x[rank_col]) else int(x[rank_col]),
                 "group": x.group_name, "an8": None if pd.isna(x.get("an8_pos", np.nan)) else int(x.an8_pos),
                 "close": x.close, "entry": x.get("entry"), "days": x.get("days"), "last_close": x.get("last_close"),
                 **{f"ret{h}": x.get(f"ret{h}") for h in HORIZONS}, **{f"ex{h}": x.get(f"ex{h}") for h in HORIZONS}}
                for _, x in r.iterrows()]
    out["picks"] = rec_rows(d[d.pick].sort_values(["asof", "buy_rank"], ascending=[False, True]), "buy_rank")
    out["recs"] = rec_rows(d[d.rec.astype(bool)].sort_values(["asof", "rec_rank"], ascending=[False, True]).head(500), "rec_rank")
    out["pick_rule"] = {"top": N_TOP, "an8_min": AN8_MIN}
    # 기록일별 등급 수
    out["daily"] = [{"asof": t, **g.grade.value_counts().to_dict(), "model_until": g.model_until.iloc[0] if "model_until" in g else None}
                    for t, g in d.groupby("asof")]
    return out
