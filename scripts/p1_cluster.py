"""P1-2: 패턴 클러스터링 + 군집별 사후 통계 + 학습/검증(OOS) 비교.

  .venv\\Scripts\\python.exe -m scripts.p1_cluster --search          # k 후보 비교
  .venv\\Scripts\\python.exe -m scripts.p1_cluster --k 12            # 최종 모델·리포트

학습: SPLIT_DATE 이전(끝 30일 엠바고 제외) / 검증: SPLIT_DATE 이후 — 검증 구간 정보는 모델·군집 선택에 쓰지 않는다.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from scipy.stats import kruskal, spearmanr
from sklearn.metrics import silhouette_score

import config
from core.clustering import PatternModel, name_clusters
from core.features import FEATURES
from core.stats import COST, bootstrap_ci, cluster_stats

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)


def load_split():
    ds = pd.read_parquet(config.DATASET_PATH)
    ds = ds[ds["tb_ret"].notna() & ds["ret10"].notna()].reset_index(drop=True)
    split = pd.Timestamp(config.SPLIT_DATE)
    train = ds[ds["date"] < split - pd.Timedelta(days=config.EMBARGO_DAYS)].reset_index(drop=True)
    test = ds[ds["date"] >= split].reset_index(drop=True)
    return train, test


def evaluate_k(k, train, test, min_n=300):
    m = PatternModel(k=k).fit(train)
    tr, te = train.copy(), test.copy()
    tr["cluster"] = m.km_.labels_
    te["cluster"] = m.predict(te)
    s_tr, s_te = cluster_stats(tr).drop("ALL"), cluster_stats(te).drop("ALL")
    ok = (s_tr["n"] >= min_n) & (s_te["n"] >= min_n)
    rho = spearmanr(s_tr.loc[ok, "tb_mean"], s_te.loc[ok, "tb_mean"]).statistic
    rho_p = spearmanr(s_tr.loc[ok, "p_up10"], s_te.loc[ok, "p_up10"]).statistic
    # 정직한 성과: 학습 구간에서 가장 좋았던 군집을 골라 검증 구간에서 측정
    best = s_tr.loc[ok, "tb_mean"].idxmax()
    worst = s_tr.loc[ok, "tb_mean"].idxmin()
    sub = np.random.default_rng(0).choice(len(tr), 15000, replace=False)
    sil = silhouette_score(m.embed(tr.iloc[sub]), tr["cluster"].iloc[sub])
    kw = kruskal(*[g["tb_ret"].to_numpy() for _, g in te.groupby("cluster") if len(g) >= min_n]).pvalue
    return {
        "k": k, "pca_dims": m.pca_.n_components_, "silhouette": sil,
        "rho_tb": rho, "rho_pup": rho_p, "kruskal_p_test": kw,
        "test_spread": s_te.loc[ok, "tb_mean"].max() - s_te.loc[ok, "tb_mean"].min(),
        "best_train_on_test_ex": s_te.loc[best, "ex_tb"],
        "worst_train_on_test_ex": s_te.loc[worst, "ex_tb"],
    }


def pct(x):
    return f"{x:+.2%}" if pd.notna(x) else ""


def report(k, train, test):
    t0 = time.time()
    m = PatternModel(k=k).fit(train)
    train = train.copy(); test = test.copy()
    train["cluster"] = m.km_.labels_
    test["cluster"] = m.predict(test)

    prof = pd.DataFrame(m.zscores(train), columns=FEATURES).groupby(train["cluster"]).mean()
    names = name_clusters(prof)
    s_tr, s_te = cluster_stats(train), cluster_stats(test)

    # 레짐별 (검증 구간)
    reg = test.dropna(subset=["regime"])
    s_bull = cluster_stats(reg[reg.regime == 1])
    s_bear = cluster_stats(reg[reg.regime == 0])

    rows = []
    for c in range(k):
        a, b = s_tr.loc[c], s_te.loc[c]
        lo, hi = bootstrap_ci((test.loc[test.cluster == c, "tb_ret"] - COST).to_numpy())
        rows.append({
            "군집": c, "이름": names[c],
            "학습 n": int(a.n), "검증 n": int(b.n),
            "학습 P(10일>0)": f"{a.p_up10:.1%}", "검증 P(10일>0)": f"{b.p_up10:.1%}",
            "학습 목표선도달": f"{a.p_tb_win:.1%}", "검증 목표선도달": f"{b.p_tb_win:.1%}",
            "학습 TB기대값": pct(a.tb_mean), "검증 TB기대값": pct(b.tb_mean),
            "검증 95%CI": f"[{lo:+.2%}, {hi:+.2%}]",
            "검증 초과(vs전체)": pct(b.ex_tb),
            "상승장 TB": pct(s_bull.loc[c, "tb_mean"]) if c in s_bull.index else "",
            "하락장 TB": pct(s_bear.loc[c, "tb_mean"]) if c in s_bear.index else "",
            "MAE중앙": pct(b.mae_med), "MFE중앙": pct(b.mfe_med),
        })
    tab = pd.DataFrame(rows).sort_values("군집")

    base_rows = pd.DataFrame([
        {"구간": "학습 전체", "n": int(s_tr.loc["ALL", "n"]), "P(10일>0)": f"{s_tr.loc['ALL','p_up10']:.1%}",
         "목표선도달": f"{s_tr.loc['ALL','p_tb_win']:.1%}", "TB기대값": pct(s_tr.loc["ALL", "tb_mean"])},
        {"구간": "검증 전체", "n": int(s_te.loc["ALL", "n"]), "P(10일>0)": f"{s_te.loc['ALL','p_up10']:.1%}",
         "목표선도달": f"{s_te.loc['ALL','p_tb_win']:.1%}", "TB기대값": pct(s_te.loc["ALL", "tb_mean"])},
        {"구간": "검증-상승장", "n": int(s_bull.loc["ALL", "n"]), "P(10일>0)": f"{s_bull.loc['ALL','p_up10']:.1%}",
         "목표선도달": f"{s_bull.loc['ALL','p_tb_win']:.1%}", "TB기대값": pct(s_bull.loc["ALL", "tb_mean"])},
        {"구간": "검증-하락장", "n": int(s_bear.loc["ALL", "n"]), "P(10일>0)": f"{s_bear.loc['ALL','p_up10']:.1%}",
         "목표선도달": f"{s_bear.loc['ALL','p_tb_win']:.1%}", "TB기대값": pct(s_bear.loc["ALL", "tb_mean"])},
    ])

    key = ["r20", "r120", "ma_dist_200", "dd_250", "vol20", "rsi14", "bb_width", "vol_ratio_5_60", "rs_120"]
    prof_out = prof[key].round(2)
    prof_out.insert(0, "이름", [names[c] for c in prof_out.index])

    m.names_ = names
    m.save(config.MODEL_DIR / f"pattern_kmeans_k{k}_train.joblib")

    md = [f"# P1 리포트: 특성 KMeans (k={k})", "",
          f"- 학습: ~{(pd.Timestamp(config.SPLIT_DATE) - pd.Timedelta(days=config.EMBARGO_DAYS)).date()} / 검증(OOS): {config.SPLIT_DATE}~",
          f"- 라벨: 다음날 시가 진입, 트리플 배리어 10일(+{config.LABEL['tb_up_atr']}ATR / −{config.LABEL['tb_dn_atr']}ATR), 비용 {COST:.2%} 차감",
          f"- PCA {m.pca_.n_components_}차원 (분산 {config and m.pca_var:.0%})", "",
          "## 기준선", "", base_rows.to_markdown(index=False), "",
          "## 군집별 결과", "", tab.to_markdown(index=False), "",
          "## 군집 특성 프로필 (학습 구간 z-평균)", "", prof_out.to_markdown(), ""]
    path = config.REPORT_DIR / f"p1_report_k{k}.md"
    path.write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print(f"\n저장: {path} ({time.time()-t0:.0f}초)")
    return m, train, test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--search", action="store_true")
    ap.add_argument("--k", type=int, default=12)
    args = ap.parse_args()
    train, test = load_split()
    print(f"학습 {len(train):,} / 검증 {len(test):,}")
    if args.search:
        res = []
        for k in (6, 8, 10, 12, 15, 20, 25):
            t0 = time.time()
            r = evaluate_k(k, train, test)
            res.append(r)
            print(f"k={k:2d} 완료 ({time.time()-t0:.0f}초)", flush=True)
        out = pd.DataFrame(res)
        print(out.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        out.to_csv(config.REPORT_DIR / "p1_k_search.csv", index=False)
    else:
        report(args.k, train, test)


if __name__ == "__main__":
    main()
