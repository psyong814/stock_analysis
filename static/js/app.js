"use strict";
const $ = (s) => document.querySelector(s);
const pct = (x, d = 1) => (x == null || isNaN(x)) ? "-" : `${x >= 0 ? "+" : ""}${(x * 100).toFixed(d)}%`;
const pct0 = (x) => (x == null || isNaN(x)) ? "-" : `${(x * 100).toFixed(0)}%`;
const won = (x) => (x == null || isNaN(x)) ? "-" : Math.round(x).toLocaleString("ko-KR");
const eok = (x) => (x == null || isNaN(x)) ? "-" : (Math.abs(x) >= 1e12 ? `${(x / 1e12).toFixed(1)}조` : `${Math.round(x / 1e8).toLocaleString()}억`);
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const GRADE = { "매수": "buy", "회피": "avoid", "중립": "neutral" };
const CLASS = { "회피군": "avoid", "기대값+": "buy", "중립군": "neutral" };
const topPct = (rank) => `상위 ${Math.max(1, Math.round(100 - rank * 100))}%`;
const kv = (rows) => rows.map(([k, v]) => `<div class="kv"><span>${k}</span><span>${v}</span></div>`).join("");
const signCls = (x) => (x == null ? "" : x >= 0 ? "up" : "down");
let charts = {}, current = null, lastAnalysis = null, groupCache = null;

// ---------------------------------------------------------------- 입력값
const params = () => ({
  capital: Number(($("#capital").value || "").replace(/[^0-9]/g, "")) || 10000000,
  hold: Number($("#hold").value) || 20, risk: Number($("#risk").value) || 2,
  max_pos: Number($("#maxpos").value) || 10, min_n: Number($("#minn").value) || 0,
});
const qs = () => new URLSearchParams(Object.entries(params())).toString();
const SAVE = ["capital", "hold", "risk", "maxpos", "minn"];
try { SAVE.forEach((id) => { const v = localStorage.getItem("sp_" + id); if (v) $("#" + id).value = v; }); } catch (e) {}
SAVE.forEach((id) => $("#" + id).addEventListener("change", () => {
  if (id === "capital") $("#capital").value = params().capital.toLocaleString("ko-KR");
  try { localStorage.setItem("sp_" + id, $("#" + id).value); } catch (e) {}
  if (current) refreshCurrent();
}));
async function api(path, opts) { const r = await fetch(path, opts); if (!r.ok) throw new Error(r.status); return r.json(); }

// ---------------------------------------------------------------- 뷰 전환
let view = "analyze";
document.querySelectorAll("[data-view]").forEach((b) => b.addEventListener("click", () => show(b.dataset.view)));
document.querySelectorAll("[data-goto]").forEach((a) => a.addEventListener("click", (e) => { e.preventDefault(); show(a.dataset.goto); }));
function show(v) {
  view = v;
  document.querySelectorAll("[data-view]").forEach((b) => b.classList.toggle("on", b.dataset.view === v));
  document.querySelectorAll(".view").forEach((s) => (s.hidden = s.id !== `view-${v}`));
  if (["analyze", "groups", "backtest", "fund"].includes(v)) setHeader(lastAnalysis);
  if (v === "recs") loadRecs();
  if (v === "groups") loadGroups();
  if (v === "backtest") loadBacktest();
  if (v === "fund") loadFund();
  if (v === "model") loadModel();
}
function refreshCurrent() { if (view === "analyze") analyze(current); else if (view === "groups") loadGroups(true); else if (view === "fund") loadFund(); }
$("#run").addEventListener("click", () => {
  if (!current && sugItems.length) return pick(sugItems[0]);
  if (current) { show("analyze"); analyze(current); }
});

// ---------------------------------------------------------------- 상태
async function loadStatus() {
  try {
    const s = await api("/api/status"); const g = s.grades || {};
    $("#status").innerHTML = `기준일 <b>${s.asof}</b> 종가<br>유니버스 ${s.n_universe}종목 · 매수 ${g["매수"] || 0} / 중립 ${g["중립"] || 0} / 회피 ${g["회피"] || 0}<br>` +
      `시장 레짐: ${s.regime || "-"}<br>모델 학습 ~${s.model_trained_until}` + (s.update?.running ? `<br>⏳ 데이터 갱신 중` : "");
  } catch (e) { $("#status").textContent = "서버 연결 실패"; }
}
setInterval(loadStatus, 60000);

// ---------------------------------------------------------------- 검색
let sugIdx = -1, sugItems = [];
$("#q").addEventListener("input", debounce(async () => {
  const q = $("#q").value.trim();
  if (!q) { $("#suggest").hidden = true; sugItems = []; return; }
  sugItems = await api(`/api/search?q=${encodeURIComponent(q)}`); sugIdx = -1;
  $("#suggest").innerHTML = sugItems.map((s, i) =>
    `<li data-i="${i}"><span>${s.name} <span class="mute small">${s.code}</span></span><span class="pill g-${GRADE[s.grade]}">${s.grade}</span></li>`).join("")
    || `<li class="mute">결과 없음</li>`;
  $("#suggest").hidden = false;
}, 200));
$("#q").addEventListener("keydown", (e) => {
  const lis = [...$("#suggest").querySelectorAll("li[data-i]")];
  if (e.key === "ArrowDown") sugIdx = Math.min(sugIdx + 1, lis.length - 1);
  else if (e.key === "ArrowUp") sugIdx = Math.max(sugIdx - 1, 0);
  else if (e.key === "Enter") { const s = sugItems[Math.max(sugIdx, 0)]; if (s) pick(s); return; }
  else return;
  e.preventDefault(); lis.forEach((l, i) => l.classList.toggle("sel", i === sugIdx));
});
$("#suggest").addEventListener("click", (e) => { const li = e.target.closest("li[data-i]"); if (li) pick(sugItems[+li.dataset.i]); });
document.addEventListener("click", (e) => { if (!e.target.closest(".search")) $("#suggest").hidden = true; });
function pick(s) { $("#q").value = s.name; $("#suggest").hidden = true; open(s.code); }
function open(code) { current = code; show("analyze"); analyze(code); }
function debounce(f, ms) { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => f(...a), ms); }; }

// ---------------------------------------------------------------- 종목 분석
async function analyze(code) {
  if (!code) return;
  const d = await api(`/api/analyze/${code}?${qs()}`);
  if (d.error) { $("#a-empty").hidden = false; $("#a-body").hidden = true; $("#a-empty").innerHTML = `<p>${d.error}</p>`; return; }
  lastAnalysis = d; current = code;
  $("#a-empty").hidden = true; $("#a-body").hidden = false;
  setHeader(d);
  $("#warn").innerHTML = d.warnings.map((w) => `<li>${w}</li>`).join("");

  const g = d.group, t = d.timing, rec = d.recommendation, p = d.plan;
  $("#c-group").innerHTML = `<div class="hero">G${g.id} · ${g.name}</div>` +
    `<div class="kv"><span>확신도</span><span>${pct0(g.conf)}</span></div><div class="bar"><i style="width:${Math.max(3, g.conf * 100)}%"></i></div>` +
    kv([["그룹 성격", `<span class="pill g-${CLASS[g.class]}">${g.class}</span>`], ["2위 그룹", g.second],
        ["모델 순위", topPct(g.rank)], ["시장 레짐", d.regime.state ? (d.regime.state.startsWith("ON") ? "상승장 (KOSPI 추세 ON)" : "약세장 (KOSPI 추세 OFF)") : "-"]]);

  const gc = GRADE[t.grade], conf = g.conf >= .3 ? "신뢰 상" : g.conf >= .1 ? "신뢰 중" : "신뢰 하";
  const label = { "매수": "매수 우호", "중립": "중립 (관망)", "회피": "회피 경고" }[t.grade];
  $("#h-timing").textContent = `타이밍 신호 (${d.hold}일 보유)`;
  $("#c-timing").innerHTML = `<div class="hero t-${gc}">${label} <span class="badge g-${gc}">${conf}</span></div>` + kv([
    ["상승확률", `<span class="up">${pct0(t.p_up)}</span> <span class="mute small">(같은 등급 검증 ${pct0(t.validated.p_up20)})</span>`],
    ["하락확률", `<span class="down">${pct0(t.p_down)}</span>`],
    ["평균 / 중앙 수익", `${pct(t.mean)} / ${pct(t.median)}`],
    ["10~90% 범위", `${pct(t.q10)} ~ ${pct(t.q90)}`], ["표본수 n", t.n.toLocaleString()]]);

  $("#c-plan").innerHTML = p.applicable ? kv([
    ["진입", "다음 거래일 시가 이후"], ["목표가", `<span class="up">${won(p.target)} (+${(p.target_pct * 100).toFixed(1)}%)</span>`],
    ["손절가", `<span class="down">${won(p.stop)} (−${(p.stop_pct * 100).toFixed(1)}%)</span>`],
    ["최적 보유", `<b>${p.hold} 거래일</b>`], ["기대값(비용 반영)", pct(p.exp)], ["매수 금액", `${won(p.amount)}원`]])
    : `<div class="hero t-${gc}" style="font-size:16px">${rec.action}</div><p class="small mute">${rec.reasons.join(" · ") || "강한 신호 없음"}</p>` +
      kv([["참고 목표가", won(p.target)], ["참고 손절가", won(p.stop)], ["그룹 기대값", pct(p.exp)]]);

  // 그룹 유사도
  $("#c-sims").innerHTML = d.similarity.map((s) =>
    `<div class="sim ${s.id === g.id ? "me" : ""}" data-gid="${s.id}"><span class="nm">G${s.id} ${s.name}</span>` +
    `<div class="bar"><i style="width:${(s.sim / d.similarity[0].sim) * 100}%"></i></div><b>${pct0(s.sim)}</b>` +
    `<span class="pill g-${CLASS[s.class]}">${s.class}</span></div>`).join("");
  $("#c-sims").querySelectorAll("[data-gid]").forEach((el) => el.addEventListener("click", () => { selGroup = +el.dataset.gid; show("groups"); }));

  // 자금 배분
  const P = params();
  $("#h-alloc").textContent = `자금 배분 · 분할 매매 계획 (총 ${won(P.capital)}원 · 위험 상한 ${P.risk}% · 최대 ${P.max_pos}종목 · 보유 최대 ${p.hold}일)`;
  $("#c-alloc").innerHTML = (p.applicable ? "" : `<p class="small t-${gc}"><b>현재 등급이 '${t.grade}'이라 실행 대상이 아닙니다.</b> 매수 등급이 되었을 때 적용할 계획을 참고로 보여드립니다.</p>`) +
    `<table><tr><th>구분</th><th>조건</th><th>비중</th><th>수량</th><th>금액</th><th>가격</th></tr>` +
    p.rows.map((r) => `<tr class="${r.side}"><td>${r.step}</td><td>${r.cond}</td><td>${r.ratio}</td><td>${r.qty}주</td><td>${r.amount == null ? "-" : won(r.amount) + "원"}</td><td>${r.price == null ? "추적" : won(r.price)}</td></tr>`).join("") +
    `</table><div class="kv" style="margin-top:6px"><span>권장 총 매수금액</span><span>${won(p.amount)}원 (종목 상한 ${won(p.per_max)}원, 위험 ${P.risk}% 기준 ${won(p.risk_amount)}원 중 작은 값) · 손절 시 최대손실 ≈ ${won(p.max_loss)}원 (${(p.max_loss_pct * 100).toFixed(1)}%)</span></div>`;

  drawCandles(d.chart);
  drawPattern(d.pattern, g);
  $("#h-dist").textContent = `같은 그룹의 과거 ${d.hold}일 수익률 분포 (비용 후)`;
  drawDist("#dist", d.dist, "dist");
  $("#similar").innerHTML = `<tr><th>종목</th><th>당시 날짜</th><th>이후 20일</th></tr>` +
    d.similar.map((s) => `<tr><td>${s.name}</td><td>${s.date}</td><td class="${signCls(s.h20)}">${pct(s.h20)}</td></tr>`).join("");
  const I = d.indicators;
  $("#ind").innerHTML = [["RSI(14)", I.rsi14?.toFixed(0)], ["볼린저 %B", I.bb_pctb?.toFixed(2)], ["20일선 대비", pct(I.ma_dist_20)],
    ["60일선 대비", pct(I.ma_dist_60)], ["200일선 대비", pct(I.ma_dist_200)], ["20일 수익률", pct(I.r20)], ["120일 수익률", pct(I.r120)],
    ["52주 고점 대비", pct(I.dd_250)], ["거래량(5일/60일)", I.vol_ratio_5_60?.toFixed(2)], ["ATR/가격", pct(I.atr_pct)]]
    .map(([k, v]) => `<div><span class="mute small">${k}</span><b>${v ?? "-"}</b></div>`).join("");
}

function setHeader(d) {
  if (!d) { $("#t-name").textContent = "종목을 검색하세요"; ["#t-code", "#t-close", "#t-chg", "#t-date"].forEach((s) => ($(s).textContent = "")); return; }
  $("#t-name").textContent = d.name; $("#t-code").textContent = `${d.code} · ${d.market}`;
  $("#t-close").textContent = won(d.close); $("#t-close").className = "big " + signCls(d.change);
  $("#t-chg").textContent = `${d.change >= 0 ? "▲" : "▼"} ${pct(Math.abs(d.change), 2).replace("+", "")}`; $("#t-chg").className = signCls(d.change);
  $("#t-date").textContent = `${d.date} 종가 기준 · 시총 ${eok(d.mcap)}`;
}

function drawCandles(c) {
  const el = $("#chart"); el.innerHTML = "";
  if (!window.LightweightCharts) { el.textContent = "차트 라이브러리를 불러오지 못했습니다 (인터넷 연결 확인)."; return; }
  const ch = LightweightCharts.createChart(el, { autoSize: true, layout: { background: { color: "#ffffff" }, textColor: css("--mute") },
    grid: { vertLines: { color: css("--line") }, horzLines: { color: css("--line") } } });
  const up = css("--up"), dn = css("--down");
  ch.addCandlestickSeries({ upColor: up, downColor: dn, borderUpColor: up, borderDownColor: dn, wickUpColor: up, wickDownColor: dn }).setData(c.candles);
  const line = (data, color, w = 1, style = 0) => ch.addLineSeries({ color, lineWidth: w, lineStyle: style, priceLineVisible: false, lastValueVisible: false }).setData(data);
  line(c.ma20, "#f2a541"); line(c.ma60, "#2bb673"); line(c.ma120, "#8c7bff", 2);
  line(c.bb_up, "#9aa5b8", 1, 2); line(c.bb_dn, "#9aa5b8", 1, 2);
  const v = ch.addHistogramSeries({ priceScaleId: "vol", priceFormat: { type: "volume" } });
  ch.priceScale("vol").applyOptions({ scaleMargins: { top: 0.82, bottom: 0 } });
  v.setData(c.volume.map((x) => ({ time: x.time, value: x.value, color: x.up ? up + "55" : dn + "55" })));
  ch.timeScale().fitContent();
}
function drawPattern(p, g) {
  charts.pattern?.destroy();
  // 가로축: 과거 점 1개 = 3거래일(1칸), 오늘 = 0, 이후는 하루 = 2/3칸 (2배 확대 표시)
  const n = p.mine.length, xs = (i) => -(n - 1 - i), FX = 1.5;
  const hist = (arr) => arr.map((v, i) => ({ x: xs(i), y: v }));
  const f = p.future, a = p.mine[n - 1], acc = css("--acc");
  const fut = (q) => [{ x: 0, y: a, d: 0 }, ...f.z[q].map((v, k) => ({ x: (k + 1) / FX, y: a + v, d: k + 1 }))];
  const line = { pointRadius: 0, tension: .3, borderWidth: 0 };
  const ds = [
    { label: "내 종목", data: hist(p.mine), borderColor: acc, borderWidth: 2.5, pointRadius: (c) => c.dataIndex === n - 1 ? 4 : 0, pointBackgroundColor: acc, tension: .3 },
    { label: `G${g.id} 대표`, data: hist(p.group), borderColor: "#9aa5b8", borderDash: [5, 4], borderWidth: 2, pointRadius: 0, tension: .3 }];
  if (f) ds.push(
    { label: "_q90", data: fut("q90"), ...line },
    { label: "이후 80% 구간", data: fut("q10"), ...line, fill: "-1", backgroundColor: acc + "1a" },
    { label: "_q75", data: fut("q75"), ...line },
    { label: "이후 50% 구간", data: fut("q25"), ...line, fill: "-1", backgroundColor: acc + "40" },
    { label: "이후 중앙", data: fut("q50"), borderColor: acc, borderDash: [3, 3], borderWidth: 1.8, pointRadius: 0, tension: .3, _future: true });
  const XM = 21 / FX, tick = (v) => v === xs(0) ? "120일 전" : v === 0 ? "오늘 ●" : v === XM ? "+21일" : "";
  charts.pattern = new Chart($("#pattern"), { type: "line", data: { datasets: ds },
    options: { maintainAspectRatio: false, interaction: { mode: "nearest", intersect: false },
      plugins: { legend: { position: "bottom", labels: { boxWidth: 12, filter: (it) => !it.text.startsWith("_") } },
        tooltip: { filter: (t) => t.dataset._future && t.raw.d > 0,
          callbacks: { title: (t) => `오늘 +${t[0].raw.d}일 (과거 G${g.id} 사례)`,
            label: (t) => { const k = t.raw.d - 1, R = f.ret; return [`중앙 ${pct(R.q50[k])} · 평균 ${pct(R.mean[k])}`, `50% 구간 ${pct(R.q25[k])} ~ ${pct(R.q75[k])}`, `80% 구간 ${pct(R.q10[k])} ~ ${pct(R.q90[k])}`, `상승 비율 ${pct0(R.p_up[k])}`]; } } } },
      scales: { x: { type: "linear", min: xs(0), max: f ? XM : 0, afterBuildTicks: (ax) => { ax.ticks = [xs(0), 0, XM].filter((v) => v <= ax.max).map((v) => ({ value: v })); },
                     ticks: { autoSkip: false, maxRotation: 0, callback: tick }, grid: { color: (c) => c.tick?.value === 0 ? "#c9d1de" : "transparent" } },
                y: { grid: { color: css("--line") } } } } });
  $("#pattern-note").innerHTML = f
    ? `● 오른쪽 = 같은 그룹 과거 ${f.n.toLocaleString()}건이 <b>실제로</b> 이어간 경로(종가·비용 전). 20일 후 중앙 <b class="${signCls(f.ret.q50[19])}">${pct(f.ret.q50[19])}</b>, 50% 구간 ${pct(f.ret.q25[19])}~${pct(f.ret.q75[19])}, 80% 구간 ${pct(f.ret.q10[19])}~${pct(f.ret.q90[19])}. 예측선이 아니라 과거 분포이며, 음영이 넓을수록 방향이 불확실합니다. (이후 구간은 가로 2배 확대)`
    : "";
}
function drawDist(sel, d, key) {
  charts[key]?.destroy();
  const n = d.counts.length;
  const labels = d.counts.map((_, i) => i === 0 ? `≤${Math.round(d.bins[1] * 100)}%` : i === n - 1 ? `≥${Math.round(d.bins[i] * 100)}%` : `${Math.round(d.bins[i] * 100)}%`);
  charts[key] = new Chart($(sel), { type: "bar",
    data: { labels, datasets: [{ data: d.counts, backgroundColor: d.counts.map((_, i) => d.bins[i] + 0.01 >= 0 ? css("--up") : css("--down")) }] },
    options: { maintainAspectRatio: false, plugins: { legend: { display: false } },
      scales: { x: { ticks: { maxRotation: 0, autoSkip: true }, grid: { display: false } }, y: { grid: { color: css("--line") } } } } });
}

// ---------------------------------------------------------------- 그룹 탐색
let selGroup = null;
// 패턴 미니 차트: 왼쪽 120일 전 → ● 오늘(XT) → 오른쪽 끝 +21일(과거 같은 그룹 사례의 이후 경로)
const PW = 300, PH = 70, XE = PW - 8, FWD = 21, FZ = 2, XT = XE * 120 / (120 + FWD * FZ);   // FZ: 이후 구간 가로 확대 배율
const scaleOf = (arrs) => { const all = arrs.flat().filter((v) => v != null && isFinite(v)); return [Math.min(...all), Math.max(...all)]; };
const yOf = (sc) => (v) => PH - 8 - ((v - sc[0]) / (sc[1] - sc[0] || 1)) * (PH - 16);
const svgLine = (arr, color, dash = "", sc = null, width = 2.2, endDot = false) => {
  const y = yOf(sc || scaleOf([arr]));
  const pts = arr.map((v, i) => `${(i / (arr.length - 1)) * XT},${y(v)}`).join(" ");
  const dot = endDot ? `<circle cx="${XT}" cy="${y(arr[arr.length - 1])}" r="4" fill="${color}"/>` : "";
  return `<polyline fill="none" stroke="${color}" stroke-width="${width}" ${dash ? `stroke-dasharray="${dash}"` : ""} points="${pts}"/>${dot}`;
};
// 오늘 이후: anchor(오늘 값)에서 그룹 과거 경로 분위수(z 단위)를 이어 그림. 음영 진함=50% 구간, 옅음=80% 구간, 점선=중앙
const futPts = (f, q, a) => [[XT, a], ...f.z[q].map((v, k) => [XT + ((k + 1) / FWD) * (XE - XT), a + v])];
const futVals = (f, a) => f ? ["q10", "q90"].flatMap((q) => f.z[q].map((v) => a + v)) : [];
const svgFuture = (f, a, sc, color) => {
  if (!f) return "";
  const y = yOf(sc), P = (pts) => pts.map(([x, v]) => `${x},${y(v)}`).join(" ");
  const band = (lo, hi, op) => `<polygon fill="${color}" fill-opacity="${op}" stroke="none" points="${P([...futPts(f, lo, a), ...futPts(f, hi, a).reverse()])}"/>`;
  return band("q10", "q90", 0.10) + band("q25", "q75", 0.20) +
    `<polyline fill="none" stroke="${color}" stroke-width="1.8" stroke-dasharray="3 3" points="${P(futPts(f, "q50", a))}"/>`;
};
const svgAxis = () => `<line x1="${XT}" x2="${XT}" y1="0" y2="${PH - 10}" stroke="#c9d1de" stroke-dasharray="2 3"/>` +
  `<text x="0" y="${PH - 1}" font-size="9" fill="#9aa5b8">120일 전</text>` +
  `<text x="${XT}" y="${PH - 1}" font-size="9" fill="#5b46e5" text-anchor="middle">오늘</text>` +
  `<text x="${PW}" y="${PH - 1}" font-size="9" fill="#9aa5b8" text-anchor="end">+20일</text>`;
const futText = (f) => f ? `20일 후 중앙 <b class="${signCls(f.ret.q50[19])}">${pct(f.ret.q50[19])}</b> · 50% 구간 ${pct(f.ret.q25[19], 0)}~${pct(f.ret.q75[19], 0)}` : "";
async function loadGroups(force) {
  if (!groupCache || force || groupCache.hold !== params().hold) groupCache = await api(`/api/groups?hold=${params().hold}`);
  const G = groupCache, sims = {};
  (lastAnalysis?.similarity || []).forEach((s) => (sims[s.id] = s.sim));
  const myG = lastAnalysis?.group?.id;
  const mine = lastAnalysis?.pattern?.mine;
  $("#g-intro").innerHTML = `학습된 패턴 유형 <b>${G.groups.length}개</b> — 최근 120일 차트 모양·추세·변동성·거래량으로 묶었습니다. ` +
    `모든 그래프는 <b>왼쪽=120일 전, ●=오늘, 오른쪽 음영=오늘 이후 20일</b>(과거 같은 그룹 사례가 실제로 움직인 범위: 진한 음영 50%, 옅은 음영 80%, 점선 중앙)입니다.${G.hold}일 보유 시 과거 평균이 높은 순서. ` +
    (lastAnalysis ? `<span style="color:var(--acc)">━ ${lastAnalysis.name}</span>의 현재 모양을 모든 패턴(회색 점선 ┅ 그룹 대표)에 겹쳐 보여드립니다.`
                  : "종목을 분석하면 내 종목 모양이 모든 패턴에 겹쳐 표시됩니다.") + ` 카드를 클릭하면 대표 종목을 볼 수 있습니다.`;
  $("#g-grid").innerHTML = G.groups.map((g) => {
    const s = g.stats, me = g.id === myG;
    const base = mine || g.shape, anchor = base[base.length - 1];
    const sc = scaleOf([g.shape, mine || [], futVals(g.future, anchor)]);
    const lines = svgFuture(g.future, anchor, sc, css("--acc")) + (mine
      ? svgLine(g.shape, "#9aa5b8", "5 4", sc, 2) + svgLine(mine, css("--acc"), "", sc, me ? 2.6 : 1.6, true)
      : svgLine(g.shape, css("--acc"), "", sc, 2.2, true));
    return `<div class="card c4 gcard ${me ? "me" : ""} ${g.id === selGroup ? "sel" : ""}" data-g="${g.id}">
      <h3>G${g.id} · ${g.name} <span class="pill g-${CLASS[g.class]}" style="float:right">${g.class}</span></h3>
      <svg viewBox="0 0 ${PW} ${PH}" preserveAspectRatio="none">${lines}${svgAxis()}</svg>
      <div class="row"><span>${G.hold}일 평균 <b class="${signCls(s.mean)}">${pct(s.mean)}</b></span><span>상승확률 <b>${pct0(s.p_up)}</b></span><span>표본 <b>${s.n.toLocaleString()}</b></span></div>
      <div class="row"><span>오늘 이후 평균 5일 <b class="${signCls(g.fwd[5])}">${pct(g.fwd[5])}</b> · 10일 <b class="${signCls(g.fwd[10])}">${pct(g.fwd[10])}</b> · 20일 <b class="${signCls(g.fwd[20])}">${pct(g.fwd[20])}</b></span></div>
      ${g.future ? `<div class="row"><span>경로(비용 전) ${futText(g.future)}</span></div>` : ""}
      <div class="row"><span>오늘 소속 <b>${g.today_n}종목</b> (${pct0(g.today_share)})</span>${sims[g.id] != null ? `<span>내 종목 유사도 <b>${pct0(sims[g.id])}</b></span>` : ""}</div>
      ${sims[g.id] != null ? `<div class="bar"><i style="width:${sims[g.id] * 100}%"></i></div>` : ""}
      <div class="mute small">대표: ${g.representatives.slice(0, 3).map((x) => x.name).join(", ") || "-"} ▸</div>
    </div>`;
  }).join("");
  $("#g-grid").querySelectorAll("[data-g]").forEach((el) => el.addEventListener("click", () => {
    selGroup = +el.dataset.g; loadGroups().then(() => $("#g-detail").scrollIntoView({ behavior: "smooth", block: "start" }));
  }));
  const sg = G.groups.find((g) => g.id === (selGroup ?? myG)) || G.groups[0];
  const yrs = Object.entries(sg.years);
  const gr = sg.grades || {};
  const repCards = sg.representatives.map((x) => {
    const base = x.shape || sg.shape, anchor = base[base.length - 1];
    const sc = scaleOf([sg.shape, x.shape || [], futVals(sg.future, anchor)]);
    return `<div class="card c3 rep" data-code="${x.code}"><h3>${x.name} <span class="pill g-${GRADE[x.grade]}" style="float:right">${x.grade}</span></h3>
      <svg viewBox="0 0 ${PW} ${PH}" preserveAspectRatio="none">${svgFuture(sg.future, anchor, sc, css("--acc"))}${svgLine(sg.shape, "#9aa5b8", "5 4", sc, 1.6)}${x.shape ? svgLine(x.shape, css("--acc"), "", sc, 2, true) : ""}${svgAxis()}</svg>
      <div class="row"><span>${won(x.close)} <span class="${signCls(x.change)}">${pct(x.change, 2)}</span></span><span>확신도 <b>${pct0(x.conf)}</b></span></div></div>`;
  }).join("");
  $("#g-detail").innerHTML = `<div class="card c12"><h3>G${sg.id} · ${sg.name} — 오늘 대표 종목 (그룹 모양에 가장 가까운 순, 클릭하면 분석)</h3>
      <p class="small mute">오늘 이 그룹 ${sg.today_n}종목 = 매수 ${gr["매수"] || 0} · 중립 ${gr["중립"] || 0} · 회피 ${gr["회피"] || 0}. 회색 점선 = 그룹 대표 모양, 보라색 = 각 종목의 최근 120일(● 오늘), ● 오른쪽 음영 = 과거 이 그룹 ${sg.future ? sg.future.n.toLocaleString() + "건" : ""}에서 실제로 이어진 20일 경로(진한 음영 50%, 옅은 음영 80% 구간, 점선 중앙값). 예측이 아니라 과거 분포입니다.
      과거에 이 모양 이후 평균: 5일 ${pct(sg.fwd[5])}, 10일 ${pct(sg.fwd[10])}, 20일 ${pct(sg.fwd[20])} (중앙 ${pct(sg.fwd_med[20])}).</p></div>
    ${repCards || '<div class="card c12">오늘 이 그룹에 속한 종목이 없습니다.</div>'}
    <div class="card c6"><h3>G${sg.id} ${G.hold}일 수익률 분포 (비용 후)</h3><div class="cbox s"><canvas id="g-dist"></canvas></div></div>
    <div class="card c6"><h3>G${sg.id} 연도별 20일 평균 · 보유 중 최대 하락/상승(중앙) ${pct(sg.mae)} / ${pct(sg.mfe)}</h3><div class="cbox s"><canvas id="g-year"></canvas></div></div>`;
  drawDist("#g-dist", { bins: G.bins, counts: sg.hist }, "gdist");
  charts.gyear?.destroy();
  charts.gyear = new Chart($("#g-year"), { type: "bar", data: { labels: yrs.map((y) => y[0]),
    datasets: [{ data: yrs.map((y) => y[1]), backgroundColor: yrs.map((y) => y[1] >= 0 ? css("--up") : css("--down")) }] },
    options: { maintainAspectRatio: false, plugins: { legend: { display: false }, tooltip: { callbacks: { label: (t) => pct(t.raw) } } },
      scales: { y: { ticks: { callback: (v) => pct(v, 0) } } } } });
  $("#g-detail").querySelectorAll("[data-code]").forEach((el) => el.addEventListener("click", () => open(el.dataset.code)));
  return true;
}

// ---------------------------------------------------------------- 오늘의 추천
async function loadRecs() {
  const r = await api(`/api/recommendations?${qs()}`); const s = r.status, g = s.grades || {};
  $("#t-name").textContent = "오늘의 추천"; $("#t-code").textContent = ""; $("#t-close").textContent = ""; $("#t-chg").textContent = "";
  $("#t-date").textContent = `${s.asof} 종가 기준 · 다음 거래일 행동`;
  let html = [["✅ 매수", g["매수"] || 0, "buy"], ["⏸ 중립", g["중립"] || 0, "neutral"], ["⚠️ 회피", g["회피"] || 0, "avoid"]]
    .map(([k, n, c]) => `<div class="card c3"><h3>${k}</h3><div class="stat t-${c}">${n}</div><span class="mute small">유니버스 ${s.n_universe}종목 중</span></div>`).join("");
  html += `<div class="card c3"><h3>매수 등급 비중</h3><div class="stat">${pct0(s.buy_share)}</div><span class="mute small">평소 ${pct0(s.normal_buy_share)}</span></div>`;
  if (s.concentration) html += `<div class="card c12" style="border-color:var(--avoid);background:var(--avoid-bg)">⚠️ <b>집중 경고</b>: 오늘은 매수 등급이 평소보다 많습니다. 시장 급락 후 반등 기대가 겹친 신호일 수 있어, 여러 종목을 한꺼번에 사면 시장 방향 한쪽에 몰립니다. 분할·분산하세요.</div>`;
  $("#r-summary").innerHTML = html;
  $("#r-buy").innerHTML = `<tr><th>종목</th><th>종가</th><th>그룹</th><th>모델 순위</th><th>그룹 20일 평균</th><th>종목당 금액</th></tr>` +
    r.buy.map((b) => `<tr data-code="${b.code}"><td>${b.name}</td><td>${won(b.close)}</td><td>${b.group}</td><td>${topPct(b.rank)}</td><td class="${signCls(b.group_ret20)}">${pct(b.group_ret20)}</td><td>${won(b.amount)}</td></tr>`).join("") +
    `<tr><td colspan="6" class="mute small">권장 보유 ${r.hold_days}거래일 · 매수 등급 총 ${r.n_buy}종목 중 상위 ${r.buy.length}개 · 그룹 구성 ${Object.entries(r.group_mix).map(([k, v]) => `${k} ${v}`).join(", ")}</td></tr>`;
  $("#r-avoid").innerHTML = `<tr><th>종목</th><th>그룹</th></tr>` + r.avoid_examples.map((a) => `<tr data-code="${a.code}"><td>${a.name}</td><td>${a.group}</td></tr>`).join("");
  loadMarket();
}
["#r-buy", "#r-avoid"].forEach((id) => $(id).addEventListener("click", (e) => { const tr = e.target.closest("tr[data-code]"); if (tr) open(tr.dataset.code); }));
async function loadMarket() {
  const m = await api("/api/market"); const on = m.state.startsWith("ON");
  $("#mk-state").innerHTML = `<div class="hero ${on ? "t-buy" : "t-avoid"}">${on ? "상승 추세 (ON)" : "하락/약세 추세 (OFF)"}</div>` + kv([
    ["KOSPI", won(m.close)], ["적용 규칙", m.rule], ["이동평균", won(m.ma)], ["상승 전환선", won(m.buy_above)], ["전환까지", pct(m.distance_to_switch)]]) +
    `<p class="small mute">OFF 구간에서는 개별 매수 신호도 보수적으로 보세요.</p>`;
  const el = $("#mk-chart"); el.innerHTML = ""; if (!window.LightweightCharts) return;
  const ch = LightweightCharts.createChart(el, { autoSize: true, layout: { background: { color: "#ffffff" }, textColor: css("--mute") }, grid: { vertLines: { color: css("--line") }, horzLines: { color: css("--line") } } });
  ch.addLineSeries({ color: css("--acc"), lineWidth: 2 }).setData(m.series); ch.timeScale().fitContent();
}

// ---------------------------------------------------------------- 백테스트
async function loadBacktest() {
  const b = await api("/api/backtest");
  if (!b.by_grade) { $("#b-grade").innerHTML = "<tr><td>검증 결과 파일이 없습니다 (scripts/p2e_stock_timing.py 실행 필요)</td></tr>"; return; }
  const order = ["회피", "중립", "매수"];
  $("#b-grade").innerHTML = `<tr><th>등급</th><th>비중</th><th>5일 평균</th><th>10일 평균</th><th>20일 평균</th><th>5일 상승확률</th><th>10일 상승확률</th><th>20일 상승확률</th></tr>` +
    order.map((g) => { const x = b.by_grade[g]; return `<tr><td><span class="pill g-${GRADE[g]}">${g}</span></td><td>${pct0(x.share)}</td>` +
      [x.mean5, x.mean10, x.mean20].map((v) => `<td class="${signCls(v)}">${pct(v)}</td>`).join("") + [x.pup5, x.pup10, x.pup20].map((v) => `<td>${pct0(v)}</td>`).join("") + "</tr>"; }).join("") +
    `<tr><td colspan="8" class="mute small">기간 ${b.period}, 다음날 시가 진입, 매매비용 0.43% 차감</td></tr>`;
  const yrs = Object.keys(b.by_year), keys = ["매수", "중립", "회피", "전체"], col = { "매수": css("--buy"), "중립": "#9aa5b8", "회피": css("--avoid"), "전체": "#333" };
  charts.byear?.destroy();
  charts.byear = new Chart($("#b-year"), { type: "bar", data: { labels: yrs, datasets: keys.map((k) => ({ label: k, data: yrs.map((y) => b.by_year[y][k]), backgroundColor: col[k] })) },
    options: { maintainAspectRatio: false, plugins: { tooltip: { callbacks: { label: (t) => `${t.dataset.label} ${pct(t.raw)}` } } }, scales: { y: { ticks: { callback: (v) => pct(v, 0) } } } } });
  $("#b-year-t").innerHTML = `<tr><th>연도</th>${keys.map((k) => `<th>${k}</th>`).join("")}</tr>` +
    yrs.map((y) => `<tr><td>${y}</td>${keys.map((k) => `<td class="${signCls(b.by_year[y][k])}">${pct(b.by_year[y][k])}</td>`).join("")}</tr>`).join("");
}

// ---------------------------------------------------------------- 가치·재무
async function loadFund() {
  if (!current) { $("#f-body").innerHTML = `<div class="card c12">먼저 종목을 검색해 분석하세요.</div>`; return; }
  const f = await api(`/api/fundamentals/${current}`);
  if (f.error) { $("#f-body").innerHTML = `<div class="card c12">${f.error}</div>`; return; }
  const pc = (x) => x == null ? "-" : `상위 ${Math.max(1, Math.round(100 - x * 100))}%`;
  $("#f-body").innerHTML = `
    <div class="card c4"><h3>최근 공시 (${f.report}, ${f.avail} 이후 사용)</h3>${kv([["매출 (최근 4분기)", eok(f.rev_ttm)], ["영업이익", `<span class="${signCls(f.op_ttm)}">${eok(f.op_ttm)}</span>`], ["순이익", `<span class="${signCls(f.ni_ttm)}">${eok(f.ni_ttm)}</span>`], ["자본총계", eok(f.equity)], ["부채총계", eok(f.liab)]])}</div>
    <div class="card c4"><h3>가치 지표</h3>${kv([["PER", f.per > 0 ? f.per.toFixed(1) + "배" : "적자"], ["PBR", f.pbr > 0 ? f.pbr.toFixed(2) + "배" : "-"], ["PSR", f.psr ? f.psr.toFixed(2) + "배" : "-"]])}</div>
    <div class="card c4"><h3>품질·성장 (전체 상장사 대비)</h3>${kv([["ROE", `${pct(f.roe)} <span class="mute small">${pc(f.pct.roe)}</span>`], ["영업이익률", `${pct(f.op_margin)} <span class="mute small">${pc(f.pct.op_margin)}</span>`], ["부채비율", `${pct0(f.debt_ratio)} <span class="mute small">${pc(f.pct.debt_ratio)}</span>`], ["매출 성장(YoY)", `${pct(f.rev_growth)} <span class="mute small">${pc(f.pct.rev_growth)}</span>`], ["영업이익 성장", pct(f.op_growth)]])}</div>
    <div class="card c12"><h3>재무 위험 신호</h3>${f.flags.length ? f.flags.map((x) => `<span class="pill g-avoid" style="margin-right:6px">${x}</span>`).join("") : '<span class="pill g-buy">특이 위험 신호 없음</span>'}
      <p class="small mute">재무 지표는 10~20일 스윙 신호에는 효과가 확인되지 않아 등급에 반영하지 않았습니다(연구 §7-G). 중장기 판단과 위험 점검용 참고 정보입니다.</p></div>`;
}

// ---------------------------------------------------------------- 모델·설정
async function loadModel() {
  const m = await api("/api/model"); const s = await api("/api/status");
  $("#t-name").textContent = "모델 학습/설정"; $("#t-code").textContent = ""; $("#t-close").textContent = ""; $("#t-chg").textContent = ""; $("#t-date").textContent = "";
  $("#m-body").innerHTML = `
    <div class="card c6"><h3>운영 모델</h3>${kv([["학습 데이터", `~${m.trained_until} (${m.n_train.toLocaleString()} 표본)`], ["패턴 그룹 수", `${m.k}개 (PCA ${m.pca_dims}차원)`], ["회피 그룹", m.avoid.join(", ")], ["기대값+ 그룹", m.good.join(", ")], ["검증 보유기간", `${m.hold_days}거래일`]])}</div>
    <div class="card c6"><h3>등급 규칙</h3>${kv(Object.entries(m.rules))}</div>
    <div class="card c12"><h3>데이터 갱신</h3><p class="small">시세 증분 수집 → KOSPI → 최신 등급·그룹 자산을 다시 계산합니다 (약 30~40분, 백그라운드). 모델 재학습은 월 1회 <code>scripts/train_production.py</code>.</p>
      <button id="refresh" class="ghost" ${s.update?.running ? "disabled" : ""}>${s.update?.running ? "⏳ 갱신 중…" : "데이터 갱신 시작"}</button>
      ${s.update?.finished ? `<p class="small mute">마지막 갱신: ${s.update.finished} · ${s.update.ok ? "성공" : "실패"}</p>` : ""}</div>`;
  $("#refresh")?.addEventListener("click", async () => {
    if (!confirm("데이터 갱신을 시작할까요? (약 30~40분)")) return;
    const r = await api("/api/refresh", { method: "POST" }); alert(r.message); loadModel(); loadStatus();
  });
}

loadStatus();
