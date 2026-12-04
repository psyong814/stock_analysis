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
function show(v, fromHistory) {
  if (!fromHistory) {                                      // 브라우저 뒤로/앞으로 가기로 이전 화면 복귀
    const st = history.state || {};
    if (st.v !== v || (st.code || null) !== (current || null)) history.pushState({ v, code: current || null }, "", `#${v}${current ? "/" + current : ""}`);
  }
  view = v;
  document.querySelectorAll("[data-view]").forEach((b) => b.classList.toggle("on", b.dataset.view === v));
  document.querySelectorAll(".view").forEach((s) => (s.hidden = s.id !== `view-${v}`));
  if (["analyze", "groups", "backtest", "fund"].includes(v)) setHeader(lastAnalysis);
  if (v === "recs") loadRecs();
  if (v === "track") loadTrack();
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
      `시장 레짐: ${s.regime || "-"}<br>모델 학습 ~${s.model_trained_until}`;
    const u = s.update || {}, rt = s.retrain || {}, b = $("#refresh-side");
    b.disabled = !!(u.running || rt.running); b.textContent = u.running ? "⏳ 갱신 중…" : rt.running ? "⏳ 재학습 중…" : "↻ 데이터 갱신";
    $("#refresh-info").innerHTML = u.running ? updProgress(u)
      : rt.running ? `${rt.step || "재학습"} · 끝나면 새 모델로 교체`
      : u.finished ? `마지막 갱신 ${u.finished.replace("T", " ").slice(5, 16)} · ${u.ok ? "성공" : '<span class="t-avoid">실패</span>'}${updSummary(u.summary)}`
      : u.summary?.finished ? `마지막 갱신 ${u.summary.finished.replace("T", " ").slice(5, 16)}${updSummary(u.summary)}` : "장 마감 후 하루 1번 · 성과 기록 포함";
    if (u.running !== loadStatus._running && loadStatus._running) { if (view === "track") loadTrack(); }
    loadStatus._running = u.running;
    clearTimeout(loadStatus._t);
    if (u.running) loadStatus._t = setTimeout(loadStatus, 10000);           // 갱신 중에는 10초마다 진행률 갱신
  } catch (e) { $("#status").textContent = "서버 연결 실패"; }
}
setInterval(loadStatus, 60000);
// 마지막 갱신 요약: 시세 기준일·못 받은 종목·지수 기준일
function updSummary(m) {
  if (!m) return "";
  const f = m.failed || [], out = [];
  if (m.last_date) out.push(`시세 ${m.last_date.slice(5)}`);
  if (f.length) out.push(`<span class="t-avoid" title="${f.map((x) => x.name).join(", ")}">못 받은 종목 ${f.length}개${f.length <= 3 ? ` (${f.map((x) => x.name).join(", ")})` : ""}</span>`);
  else if (m.ok != null) out.push("전 종목 수집");
  if (m.index_last && m.last_date && m.index_last < m.last_date) out.push(`<span class="t-avoid">KOSPI 지수 ${m.index_last.slice(5)}까지</span>`);
  if (m.gave_up) out.push('<span class="t-avoid">인터넷 끊김으로 일부 건너뜀</span>');
  if (m.minutes) out.push(`수집 ${m.minutes}분`);
  return out.length ? `<br><span class="small">${out.join(" · ")}</span>` : "";
}
// 데이터 갱신 진행률: 단계 n/4 · 시세 수집이면 종목 수·실패·남은 시간(최근 속도 기준)
function updProgress(u) {
  const p = u.progress, head = `${u.started?.slice(11, 16)} 시작`;
  if (!p || !p.stage) return `${head} · 준비 중…`;
  const now = Date.now() / 1000, el = Math.max(now - p.stage_started, 1);
  let s = `${head} · <b>${p.step ?? "-"}/${p.steps} ${p.stage}</b>`;
  if (p.total) {
    // 남은 시간 = 최근 약 3분(이 화면이 본 진행 기록) 속도 기준, 기록이 부족하면 단계 시작 이후 평균
    const H = (updProgress._h = (updProgress._h || []).filter((x) => x.st === p.stage_started && p.ts - x.ts <= 180));
    if (!H.length || H[H.length - 1].ts !== p.ts) H.push({ ts: p.ts, done: p.done, st: p.stage_started });
    const recent = H.length >= 2 && H[H.length - 1].ts - H[0].ts >= 30 ? (H[H.length - 1].done - H[0].done) / (H[H.length - 1].ts - H[0].ts) : null;
    const pc = p.done / p.total, rate = recent ?? p.done / el, left = rate > 0 ? (p.total - p.done) / rate / 60 : null;
    s += `<div class="bar" style="margin:4px 0"><i style="width:${Math.max(2, pc * 100)}%"></i></div>` +
      `${p.done.toLocaleString()} / ${p.total.toLocaleString()} (${pct0(pc)})` + (p.fail ? ` · <span class="t-avoid">실패 ${p.fail}</span>` : "") +
      (left != null && p.done > 20 ? ` · 약 ${Math.ceil(left)}분 남음` : "");
    if (now - p.ts > 120) s += `<br><span class="t-avoid">2분 넘게 진행이 없습니다 (인터넷 연결 확인)</span>`;
  } else s += ` · ${Math.floor(el / 60)}분째`;
  if (p.note) s += `<br><span class="t-avoid">${p.note} · 인터넷이 돌아오면 자동으로 이어서 받습니다 (최대 10분 대기)</span>`;
  return s;
}
async function startRefresh() {
  const n = new Date(), wd = n.getDay(), hm = n.getHours() * 60 + n.getMinutes();
  if (wd >= 1 && wd <= 5 && hm >= 8 * 60 && hm < 15 * 60 + 40 &&
      !confirm("지금은 장중(15:40 이전)입니다.\n오늘 시세가 종가로 확정되지 않아 성과 기록은 저장되지 않고, 등급도 장중 가격 기준이 됩니다.\n16시 이후 갱신을 권장합니다. 그래도 진행할까요?")) return;
  if (!confirm("데이터 갱신을 시작할까요?\n시세 수집 → 등급 계산 → 성과 기록 저장 (약 30~40분, 그동안 앱은 계속 사용 가능)")) return;
  const r = await api("/api/refresh", { method: "POST" }); alert(r.message); loadStatus();
}
$("#refresh-side").addEventListener("click", startRefresh);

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
window.addEventListener("popstate", (e) => {
  const st = e.state || { v: "analyze", code: null };
  const changed = st.code && st.code !== current;
  if (st.code) current = st.code;
  show(st.v, true);
  if (changed && st.v === "analyze") analyze(current);
  else if (changed) refreshCurrent();
});
function debounce(f, ms) { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => f(...a), ms); }; }

// 그룹 매칭 확신도 → 신뢰 상(≥30%)·중(10~30%)·하(<10%). 그룹 통계를 이 종목에 적용해도 되는 정도 (수익 예측 아님)
const confLvl = (c) => c >= .3 ? ["상", "g-buy"] : c >= .1 ? ["중", "g-neutral"] : ["하", "g-avoid"];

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
        ["모델 순위", g.rank_pos ? `${g.n_uni.toLocaleString()}종목 중 <b>${g.rank_pos}위</b> <span class="mute small">(${topPct(g.rank)})</span>` : topPct(g.rank)], ["시장 레짐", d.regime.state ? (d.regime.state.startsWith("ON") ? "상승장 (KOSPI 추세 ON)" : "약세장 (KOSPI 추세 OFF)") : "-"]]);

  const gc = GRADE[t.grade], conf = `신뢰 ${confLvl(g.conf)[0]}`;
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
  drawAnalog(d.analog);
  const I = d.indicators;
  $("#ind").innerHTML = [["RSI(14)", I.rsi14?.toFixed(0)], ["볼린저 %B", I.bb_pctb?.toFixed(2)], ["20일선 대비", pct(I.ma_dist_20)],
    ["60일선 대비", pct(I.ma_dist_60)], ["200일선 대비", pct(I.ma_dist_200)], ["20일 수익률", pct(I.r20)], ["120일 수익률", pct(I.r120)],
    ["52주 고점 대비", pct(I.dd_250)], ["거래량(5일/60일)", I.vol_ratio_5_60?.toFixed(2)], ["ATR/가격", pct(I.atr_pct)]]
    .map(([k, v]) => `<div><span class="mute small">${k}</span><b>${v ?? "-"}</b></div>`).join("");
}

// 참고용 현재가 (네이버 오늘 봉, 60초 캐시). 분석·등급은 종가 기준 그대로.
let quoteTimer = null;
async function loadQuote(d) {
  clearTimeout(quoteTimer);
  const el = $("#t-quote"); if (!el) return;
  if (!d || !["analyze", "groups", "backtest", "fund"].includes(view)) { el.innerHTML = ""; return; }
  const q = await api(`/api/quote/${d.code}`).catch(() => null);
  if (current !== d.code) return;
  if (!q || q.error || !q.date || q.date <= String(d.date).slice(0, 10)) { el.innerHTML = ""; return; }
  const n = new Date(), wd = n.getDay(), hm = n.getHours() * 60 + n.getMinutes();
  const today = `${n.getFullYear()}-${String(n.getMonth() + 1).padStart(2, "0")}-${String(n.getDate()).padStart(2, "0")}`;
  const live = q.date === today && wd >= 1 && wd <= 5 && hm >= 9 * 60 && hm < 15 * 60 + 30;
  const vsBase = q.price / d.close - 1, vsPrev = q.prev_close ? q.price / q.prev_close - 1 : null, p = d.plan || {};
  let warn = "";
  if (p.stop && q.price <= p.stop) warn = ` · <span class="pill g-avoid">참고 손절가(${won(p.stop)}) 아래</span>`;
  else if (p.target && q.price >= p.target) warn = ` · <span class="pill g-buy">참고 목표가(${won(p.target)}) 도달</span>`;
  el.innerHTML = `<span class="pill g-neutral">${live ? "현재가" : `${q.date.slice(5)} 종가`}</span> <b class="${signCls(vsPrev)}">${won(q.price)}</b>` +
    (vsPrev == null ? "" : ` <span class="${signCls(vsPrev)}">${vsPrev >= 0 ? "▲" : "▼"} ${pct(Math.abs(vsPrev), 2).replace("+", "")}</span>`) +
    ` <span class="mute">· 분석 기준가(${String(d.date).slice(5, 10)} 종가) 대비 ${pct(vsBase, 1)} · ${q.source} ${q.fetched} 조회, 지연 가능·참고용${live ? "" : " (데이터 갱신 전)"}</span>${warn}`;
  if (live) quoteTimer = setTimeout(() => current === d.code && loadQuote(d), 60000);
}

function setHeader(d) {
  loadQuote(d);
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
    options: { maintainAspectRatio: false, interaction: { mode: "nearest", axis: "x", intersect: false },
      plugins: { legend: { position: "bottom", labels: { boxWidth: 12, filter: (it) => !it.text.startsWith("_") } },
        tooltip: { filter: (t) => t.dataset._future && t.raw.d > 0,
          callbacks: { title: (t) => t.length ? `오늘 +${t[0].raw.d}일 (${p.future_src || "과거 사례"})` : "",
            label: (t) => { if (!t.raw?.d) return ""; const k = t.raw.d - 1, R = f.ret; return [`중앙 ${pct(R.q50[k])} · 평균 ${pct(R.mean[k])}`, `50% 구간 ${pct(R.q25[k])} ~ ${pct(R.q75[k])}`, `80% 구간 ${pct(R.q10[k])} ~ ${pct(R.q90[k])}`, `상승 비율 ${pct0(R.p_up[k])}`]; } } } },
      scales: { x: { type: "linear", min: xs(0), max: f ? XM : 0, afterBuildTicks: (ax) => { ax.ticks = [xs(0), 0, XM].filter((v) => v <= ax.max).map((v) => ({ value: v })); },
                     ticks: { autoSkip: false, maxRotation: 0, callback: tick }, grid: { color: (c) => c.tick?.value === 0 ? "#c9d1de" : "transparent" } },
                y: { grid: { color: css("--line") } } } } });
  $("#pattern-note").innerHTML = f
    ? `● 오른쪽 = ${p.future_src || "같은 그룹 과거 사례"}가 <b>실제로</b> 이어간 경로(종가·비용 전·보정 전 — 확률·기대수익은 '유사 사례 기반 예측' 카드의 보정값을 보세요). 20일 후 중앙 <b class="${signCls(f.ret.q50[19])}">${pct(f.ret.q50[19])}</b>, 50% 구간 ${pct(f.ret.q25[19])}~${pct(f.ret.q75[19])}, 80% 구간 ${pct(f.ret.q10[19])}~${pct(f.ret.q90[19])}. 예측선이 아니라 과거 분포이며, 음영이 넓을수록 방향이 불확실합니다. (이후 구간은 가로 2배 확대)`
    : "";
}
function drawAnalog(a) {
  if (!a) { $("#analog-sum").innerHTML = '<p class="mute small">유사 사례집이 없습니다 (scripts.build_live 실행 필요).</p>'; $("#analog-cases").innerHTML = ""; return; }
  const c = a.cal || a.raw, R = a.ret;
  const verdict = a.rank == null ? "" : a.rank < 0.2 ? `<span class="pill g-avoid">하위 ${pct0(Math.max(a.rank, 0.01))}</span>`
    : a.rank >= 0.8 ? `<span class="pill g-buy">상위 ${pct0(Math.max(1 - a.rank, 0.01))}</span>` : `<span class="pill g-neutral">중간 (상위 ${pct0(1 - a.rank)})</span>`;
  $("#analog-sum").innerHTML =
    `<div class="kv"><span>20일 후 상승 확률 (보정)</span><span><b>${pct0(c.p_up20)}</b> <span class="mute small">사례 그대로 ${pct0(a.raw.p_up20)}</span></span></div>
     <div class="kv"><span>시장 평균 대비 초과수익 (보정)</span><span><b class="${signCls(c.ex20)}">${pct(c.ex20)}</b> <span class="mute small">사례 그대로 ${pct(a.raw.ex20)}</span></span></div>
     <div class="kv"><span>오늘 유니버스 안 순위</span><span>${verdict}</span></div>
     <div class="kv"><span>사례 가격 경로 (보정 전·비용 전)</span><span>중앙 <b class="${signCls(R.q50[19])}">${pct(R.q50[19])}</b> · 50% ${pct(R.q25[19], 0)}~${pct(R.q75[19], 0)} · 80% ${pct(R.q10[19], 0)}~${pct(R.q90[19], 0)}</span></div>
     <div class="kv"><span>사례 구성</span><span>${a.k}개 · ${a.n_codes}종목 · ${a.year_span[0]}~${a.year_span[1]}년</span></div>
     <p class="small mute" style="margin:8px 0 0">모양(120일)과 상황(수익률·이평 거리·변동성·거래량 등 18개)이 가장 비슷했던 과거 ${a.k}개 사례가 이후 실제로 어땠는지입니다.
     '보정'은 2019~2026 실전 검증에서 이 숫자가 실제로 얼마나 맞았는지로 고친 값입니다(사례 그대로의 숫자는 극단에서 과장됨).
     검증상 <b>하위 판별(약할 종목 거르기)은 잘 맞고, 상위는 효과가 작아</b> 매수 등급은 바꾸지 않고 참고·회피 강도로만 씁니다.</p>`;
  $("#h-cases").innerHTML = `가장 비슷했던 과거 사례 ${a.cases.length}개 — 회색 = 당시까지 120일, 색 선 = 그 후 실제 21일 (빨강 상승·파랑 하락)` +
    (a.n_pos8 != null ? ` · <span class="pill ${a.n_pos8 === 8 ? "g-buy" : a.n_pos8 >= 7 ? "g-neutral" : ""}">${a.n_pos8}/${a.cases.length} 플러스</span>` : "") +
    (a.n_pos8 >= 7 && lastAnalysis?.recommendation?.grade === "매수" ? ` <span class="small" style="font-weight:400">매수 등급 + 사례 ${a.n_pos8}/8 — 검증상 상대적으로 나았던 조합 (20일 이익 확률 ${a.n_pos8 === 8 ? "61" : "56"}%)</span>` : "");
  $("#analog-cases").innerHTML = a.cases.map((x) => {
    const last = x.shape[x.shape.length - 1], fut = x.fz.map((v) => last + v);
    const sc = scaleOf([x.shape, fut]), y = yOf(sc), col = x.h20 >= 0 ? css("--up") : css("--down");
    const pts = [[XT, last], ...fut.map((v, k) => [XT + ((k + 1) / FWD) * (XE - XT), v])].map(([px, v]) => `${px},${y(v)}`).join(" ");
    return `<div class="case"><div class="row"><b style="color:var(--text)">${x.name}</b><span>${x.date}</span></div>
      ${spark(`${svgLine(x.shape, "#9aa5b8", "", sc, 1.6, true)}<polyline fill="none" stroke="${col}" stroke-width="2.2" vector-effect="non-scaling-stroke" points="${pts}"/>`)}
      <div class="row"><span>이후 20일 (비용 후)</span><b class="${signCls(x.h20)}">${pct(x.h20)}</b></div></div>`;
  }).join("");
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
  return `<polyline fill="none" stroke="${color}" stroke-width="${width}" vector-effect="non-scaling-stroke" ${dash ? `stroke-dasharray="${dash}"` : ""} points="${pts}"/>${dot}`;
};
// 오늘 이후: anchor(오늘 값)에서 그룹 과거 경로 분위수(z 단위)를 이어 그림. 음영 진함=50% 구간, 옅음=80% 구간, 점선=중앙
const futPts = (f, q, a) => [[XT, a], ...f.z[q].map((v, k) => [XT + ((k + 1) / FWD) * (XE - XT), a + v])];
const futVals = (f, a) => f ? ["q10", "q90"].flatMap((q) => f.z[q].map((v) => a + v)) : [];
const svgFuture = (f, a, sc, color) => {
  if (!f) return "";
  const y = yOf(sc), P = (pts) => pts.map(([x, v]) => `${x},${y(v)}`).join(" ");
  const band = (lo, hi, op) => `<polygon fill="${color}" fill-opacity="${op}" stroke="none" points="${P([...futPts(f, lo, a), ...futPts(f, hi, a).reverse()])}"/>`;
  return band("q10", "q90", 0.10) + band("q25", "q75", 0.20) +
    `<polyline fill="none" stroke="${color}" stroke-width="1.8" stroke-dasharray="3 3" vector-effect="non-scaling-stroke" points="${P(futPts(f, "q50", a))}"/>`;
};
// 축 글자는 SVG 밖(HTML)에 둬야 가로로 늘어나 찌그러지지 않음
const svgAxis = () => `<line x1="${XT}" x2="${XT}" y1="0" y2="${PH}" stroke="#c9d1de" stroke-dasharray="2 3" vector-effect="non-scaling-stroke"/>`;
const spark = (inner) => `<div class="spark"><svg viewBox="0 0 ${PW} ${PH}" preserveAspectRatio="none">${inner}${svgAxis()}</svg>
  <div class="pax"><span>120일 전</span><span class="t" style="left:${(XT / PW) * 100}%">오늘</span><span class="e">+20일</span></div></div>`;
async function loadGroups(force) {
  if (!groupCache || force || groupCache.hold !== params().hold) groupCache = await api(`/api/groups?hold=${params().hold}`);
  const G = groupCache, sims = {};
  (lastAnalysis?.similarity || []).forEach((s) => (sims[s.id] = s.sim));
  const myG = lastAnalysis?.group?.id;
  const mine = lastAnalysis?.pattern?.mine;
  $("#g-intro").innerHTML = `<div class="legend">
      <span>패턴 <b>${G.groups.length}개</b> · ${G.hold}일 평균 높은 순</span>
      ${lastAnalysis ? `<span><i class="lg me"></i>${lastAnalysis.name}</span>` : ""}
      <span><i class="lg grp"></i>그룹 대표 모양</span>
      <span><i class="lg band"></i>오늘 이후 과거 사례 범위</span>
      <span class="mute">카드를 누르면 대표 종목</span></div>`;
  $("#g-grid").innerHTML = G.groups.map((g) => {
    const s = g.stats, me = g.id === myG, sim = sims[g.id];
    const base = mine || g.shape, anchor = base[base.length - 1];
    const sc = scaleOf([g.shape, mine || [], futVals(g.future, anchor)]);
    const lines = svgFuture(g.future, anchor, sc, css("--acc")) + (mine
      ? svgLine(g.shape, "#9aa5b8", "5 4", sc, 2) + svgLine(mine, css("--acc"), "", sc, me ? 2.6 : 1.8, true)
      : svgLine(g.shape, css("--acc"), "", sc, 2.2, true));
    return `<div class="card c4 gcard ${me ? "me" : ""} ${g.id === selGroup ? "sel" : ""}" data-g="${g.id}">
      <div class="gc-head"><span class="gc-id">G${g.id}</span><span class="gc-name">${g.name}</span><span class="pill g-${CLASS[g.class]}">${g.class}</span></div>
      ${spark(lines)}
      <div class="gc-stats">
        <div><small>${G.hold}일 평균</small><b class="${signCls(s.mean)}">${pct(s.mean)}</b></div>
        <div><small>상승확률</small><b>${pct0(s.p_up)}</b></div>
        <div><small>오늘 소속</small><b>${g.today_n}<em>종목</em></b></div>
      </div>
      ${sim != null ? `<div class="gc-sim"><small>${me ? "내 종목 그룹" : "내 종목 유사도"}</small><div class="bar"><i style="width:${sim * 100}%"></i></div><b>${pct0(sim)}</b></div>` : ""}
      <div class="gc-rep">${g.representatives.slice(0, 3).map((x) => x.name).join(" · ") || "-"}</div>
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
    return `<div class="card c3 rep" data-code="${x.code}">
      <div class="gc-head"><span class="gc-name">${x.name}</span><span class="pill g-${GRADE[x.grade]}">${x.grade}</span></div>
      ${spark(svgFuture(sg.future, anchor, sc, css("--acc")) + svgLine(sg.shape, "#9aa5b8", "5 4", sc, 1.6) + (x.shape ? svgLine(x.shape, css("--acc"), "", sc, 2, true) : ""))}
      <div class="row"><span>${won(x.close)}원 <span class="${signCls(x.change)}">${pct(x.change, 2)}</span></span><span>확신도 <b>${pct0(x.conf)}</b></span></div></div>`;
  }).join("");
  $("#g-detail").innerHTML = `<div class="card c12"><div class="gc-head"><span class="gc-id">G${sg.id}</span><span class="gc-name">${sg.name} — 오늘 대표 종목</span><span class="mute small">그룹 모양에 가까운 순 · 누르면 분석</span></div>
      <div class="detail-kv">
        <div><small>오늘 소속</small><b>${sg.today_n}종목</b><span class="mute small">매수 ${gr["매수"] || 0} · 중립 ${gr["중립"] || 0} · 회피 ${gr["회피"] || 0}</span></div>
        <div><small>과거 이후 평균 5 / 10 / 20일</small><b><span class="${signCls(sg.fwd[5])}">${pct(sg.fwd[5])}</span> / <span class="${signCls(sg.fwd[10])}">${pct(sg.fwd[10])}</span> / <span class="${signCls(sg.fwd[20])}">${pct(sg.fwd[20])}</span></b><span class="mute small">비용 후 · 표본 ${sg.stats.n.toLocaleString()}</span></div>
        ${sg.future ? `<div><small>20일 후 범위 (사례 50%)</small><b>${pct(sg.future.ret.q25[19], 0)} ~ ${pct(sg.future.ret.q75[19], 0)}</b><span class="mute small">중앙 ${pct(sg.future.ret.q50[19])} · 비용 전</span></div>` : ""}
      </div></div>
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
  // 모든 행에 같은 값(그룹·그룹 평균·종목당 금액)은 아래 줄로 모으고, 종목마다 다른 신뢰도를 보여 준다
  const groups = [...new Set(r.buy.map((b) => b.group))], oneGroup = groups.length === 1;
  const rankCell = (b) => b.rank_pos ? `<b>${b.rank_pos}위</b> <span class="mute small">/ ${b.n_uni}</span>` : topPct(b.rank);
  const confCell = (b) => { const [l, c] = confLvl(b.match_conf); return `<span class="pill ${c}">${l}</span> <span class="mute small">${pct0(b.match_conf)}</span>`; };
  const an8Cell = (n) => n == null ? '<span class="mute">-</span>' : `<span class="pill ${n === 8 ? "g-buy" : n >= 7 ? "g-neutral" : ""}" style="${n < 7 ? "color:var(--muted)" : ""}">${n}/8</span>`;
  const ncol = oneGroup ? 5 : 6;
  $("#r-buy").innerHTML = `<tr><th>종목</th><th>종가</th>${oneGroup ? "" : "<th>그룹 (20일 평균)</th>"}<th>모델 순위</th><th title="매칭 그룹과 닮은 정도: 상 ≥30% · 중 10~30% · 하 <10%">신뢰</th><th title="가장 비슷했던 과거 사례 8개 중 이후 20일이 플러스였던 수">사례 8개</th></tr>` +
    r.buy.map((b) => `<tr data-code="${b.code}"${b.pick ? ' style="background:var(--buy-bg)"' : ""}><td>${b.pick ? "🎯 " : ""}${b.name}</td><td>${won(b.close)}</td>` +
      (oneGroup ? "" : `<td>${b.group} <span class="${signCls(b.group_ret20)} small">${pct(b.group_ret20)}</span></td>`) +
      `<td>${rankCell(b)}</td><td>${confCell(b)}</td><td>${an8Cell(b.an8)}</td></tr>`).join("") +
    `<tr><td colspan="${ncol}" class="mute small">` +
      (oneGroup && r.buy.length ? `그룹 <b>${groups[0]}</b> (과거 20일 평균 <span class="${signCls(r.buy[0].group_ret20)}">${pct(r.buy[0].group_ret20)}</span>) · ` : "") +
      `종목당 ${won(r.buy[0]?.amount || 0)}원 · 권장 보유 ${r.hold_days}거래일 · 매수 등급 총 ${r.n_buy}종목 중 상위 ${r.buy.length}개 · 그룹 구성 ${Object.entries(r.group_mix).map(([k, v]) => `${k} ${v}`).join(", ")}<br>` +
      `신뢰 = 매칭 그룹과 닮은 정도(상 ≥30% · 중 10~30% · 하 <10%). 그룹 통계를 그 종목에 적용해도 되는 정도이며 수익 예측은 아닙니다.<br>` +
      `사례 8개 = 종목 화면의 '가장 비슷했던 과거 사례 8개' 중 이후 20일이 플러스였던 수. 검증(2019~2026): 매수 등급 중 <b>8/8</b>(약 2%)은 20일 평균 +6.4%·이익 확률 61%, 7/8 +4.9%·56%, 그 외 +0.9~2.4%·47~52%. 아직 검증 중인 가설이며 KOSPI 대비 우위는 미확인.<br>` +
      `<b>🎯 매수 대상</b> (위 상위 10개 중 사례 7/8 이상, 종목당 ${won(r.buy[0]?.amount || 0)}원): ${r.buy.filter((b) => b.pick).map((b) => `${b.name} ${b.an8}/8`).join(" · ") || "오늘은 없음 (매수 쉬기)"}<br>` +
      `<b>매수 등급 전체 중 사례 7개 이상</b> (참고): ${(r.an8_all || []).length ? r.an8_all.map((x) => `<a href="#" data-open="${x.code}">${x.name}</a> ${x.an8}/8`).join(" · ") : "오늘은 없음"}</td></tr>`;
  $("#r-avoid").innerHTML = `<tr><th>종목</th><th>그룹</th></tr>` + r.avoid_examples.map((a) => `<tr data-code="${a.code}"><td>${a.name}</td><td>${a.group}</td></tr>`).join("");
  loadMarket();
}
["#r-buy", "#r-avoid"].forEach((id) => $(id).addEventListener("click", (e) => {
  const a = e.target.closest("[data-open]"); if (a) { e.preventDefault(); open(a.dataset.open); return; }
  const tr = e.target.closest("tr[data-code]"); if (tr) open(tr.dataset.code); }));
async function loadMarket() {
  const m = await api("/api/market"); const on = m.state.startsWith("ON");
  $("#mk-state").innerHTML = `<div class="hero ${on ? "t-buy" : "t-avoid"}">${on ? "상승 추세 (ON)" : "하락/약세 추세 (OFF)"}</div>` + kv([
    ["KOSPI", won(m.close)], ["적용 규칙", m.rule], ["이동평균", won(m.ma)], ["상승 전환선", won(m.buy_above)], ["전환까지", pct(m.distance_to_switch)]]) +
    `<p class="small mute">OFF 구간에서는 개별 매수 신호도 보수적으로 보세요.</p>`;
  const el = $("#mk-chart"); el.innerHTML = ""; if (!window.LightweightCharts) return;
  const ch = LightweightCharts.createChart(el, { autoSize: true, layout: { background: { color: "#ffffff" }, textColor: css("--mute") }, grid: { vertLines: { color: css("--line") }, horzLines: { color: css("--line") } } });
  ch.addLineSeries({ color: css("--acc"), lineWidth: 2 }).setData(m.series); ch.timeScale().fitContent();
}

// ---------------------------------------------------------------- 성과 기록 (전진 검증)
async function loadTrack() {
  const s = await api("/api/tracking");
  $("#t-name").textContent = "성과 기록"; ["#t-code", "#t-close", "#t-chg"].forEach((x) => ($(x).textContent = ""));
  if (!s.n_days) { $("#t-date").textContent = ""; $("#t-body").innerHTML = `<div class="card c12">아직 기록이 없습니다. 장 마감 후 '데이터 갱신'을 실행하면 그날 등급과 추천이 저장됩니다.</div>`; return; }
  $("#t-date").textContent = `${s.first} 부터 ${s.n_days}일 기록 · 마지막 ${s.last}`;
  const C = s.criteria, B = s.by_grade;
  const mark = (ok) => ok == null ? '<span class="pill g-neutral">대기</span>' : ok ? '<span class="pill g-buy">충족</span>' : '<span class="pill g-avoid">미달</span>';
  const target = { "기간": "", "매수 등급 초과수익": `≥ ${pct(C.buy_excess)}p`, "회피 등급 초과수익": "< 0", "주 단위 매수>회피": `≥ ${pct0(C.weekly_share)}`, "추천 5종목 초과수익": "> 0" };
  const val = (k, v) => v == null ? "-" : typeof v === "string" ? v : k.startsWith("주 단위") ? pct0(v) : `<b class="${signCls(v)}">${pct(v)}p</b>`;
  const verdict = s.pass ? '<span class="pill g-buy">기준 통과 — 모의투자 자동매매 검토 가능</span>'
    : s.ready ? '<span class="pill g-avoid">기간은 찼지만 기준 미달 — 자동매매 보류</span>' : '<span class="pill g-neutral">기록 중 — 판단하기엔 아직 이릅니다</span>';
  const row = (g, lab) => { const x = B[g]; if (!x) return ""; return `<tr><td>${lab}</td><td>${x.n_days}</td>` +
    [5, 10, 20].map((h) => x[`mean${h}`] == null ? `<td class="mute">진행 중</td>` : `<td class="${signCls(x[`mean${h}`])}">${pct(x[`mean${h}`])}</td>`).join("") +
    `<td>${x.ex20 == null ? "-" : `<b class="${signCls(x.ex20)}">${pct(x.ex20)}p</b>`}</td><td>${x.pup20 == null ? "-" : pct0(x.pup20)}</td></tr>`; };
  const status = (r) => r.ret20 != null ? "완료" : r.days == null ? "진입 대기" : `${r.days}일째`;
  const now = (r) => r.entry && r.last_close ? r.last_close / r.entry - 1 : null;
  $("#t-body").innerHTML = `
    ${paperCard(s.paper)}
    <div class="card c12" id="mock-card"><h3>🏦 KIS 모의 계좌</h3><p class="mute small">불러오는 중…</p></div>
    <div class="card c12"><h3>자동매매 전환 기준 (2026-11-27 사전 등록 · 결과를 보고 바꾸지 않음)</h3>
      <div style="margin-bottom:8px">${verdict}</div>
      <table><tr><th>항목</th><th>현재</th><th>목표</th><th>판정</th></tr>
      ${Object.keys(target).filter((k) => s.check[k]).map((k) => [k, s.check[k]]).map(([k, c]) => `<tr><td>${k}</td><td>${val(k, c.value)}</td><td>${target[k]}</td><td>${mark(k === "기간" ? (c.ok ? true : null) : c.ok)}</td></tr>`).join("")}</table>
      <p class="small mute" style="margin:8px 0 0">초과수익 = 같은 날 유니버스 전체 평균 대비. 수익 = 신호 다음날 시가 매수 → 5/10/20거래일 뒤 종가, 매매비용 0.43% 차감 (백테스트와 같은 방식). 검증값: 매수 약 +1.8%p, 회피 약 −1.4%p.</p></div>
    <div class="card c12"><h3>등급별 실전 성과 (날짜별 평균의 평균)</h3>
      <table><tr><th>구분</th><th>기록일</th><th>5일</th><th>10일</th><th>20일</th><th>20일 유니버스 대비</th><th>20일 이익 비율</th></tr>
      ${row("매수대상", "🎯 매수 대상 (상위 10 중 사례 7/8+)")}${row("추천5", "⭐ 추천 5종목 (이전 규칙·사전 등록 기준)")}${row("사례8", "🧩 매수 · 사례 8/8 (가설)")}${row("사례7", "🧩 매수 · 사례 7/8 이상 (가설)")}${row("매수", '<span class="pill g-buy">매수</span>')}${row("중립", '<span class="pill g-neutral">중립</span>')}${row("회피", '<span class="pill g-avoid">회피</span>')}${row("전체", "유니버스 전체")}</table></div>
    <div class="card c12"><h3>🎯 매수 대상 기록: 종목별 (매수 등급 상위 ${s.pick_rule?.top || 10} 중 사례 ${s.pick_rule?.an8_min || 7}/8 이상, 줄을 누르면 날짜별 기록)</h3>
      ${pickTable(s.picks || [], status, now)}
      <p class="small mute" style="margin:8px 0 0">종목마다 한 줄로 모았습니다 (최근 기록 순). 줄을 누르면 추천된 날짜별 순위·사례·진입가·수익이 펼쳐집니다. 수익 = 다음날 시가 진입 → 현재까지(비용 전) / 20일 확정(비용 후). 평균 수익 = 그 종목 기록들의 평균. 사례 기록은 2026-12-02부터.</p></div>
    <div class="card c12"><details><summary class="small" style="cursor:pointer"><b>이전 규칙 기록: 매수 등급 순위 상위 5 (날짜순, ${(s.recs || []).length}건)</b> · 사전 등록 기준 '추천 5종목' 판정용</summary>
      <div class="scrollbox"><table class="click"><thead><tr><th>기록일</th><th>순위</th><th>종목</th><th>그룹</th><th>기록일 종가</th><th>진입가(다음날 시가)</th><th>상태</th><th>현재까지</th><th>5일</th><th>10일</th><th>20일</th></tr></thead><tbody>
      ${s.recs.map((r) => `<tr data-code="${r.code}"><td>${r.asof}</td><td>${r.rank}</td><td>${r.name}</td><td class="small">${r.group || ""}</td><td>${won(r.close)}</td><td>${r.entry ? won(r.entry) : "-"}</td><td>${status(r)}</td>
        <td class="${signCls(now(r))}">${now(r) == null ? "-" : pct(now(r))}</td>${[5, 10, 20].map((h) => `<td class="${signCls(r[`ret${h}`])}">${r[`ret${h}`] == null ? "-" : pct(r[`ret${h}`])}</td>`).join("")}</tr>`).join("")}</tbody></table></div>
      <p class="small mute" style="margin:8px 0 0">'현재까지'는 비용 전 진입가 대비, 5/10/20일은 비용 후 확정 수익입니다.</p></details></div>
    <div class="card c12"><h3>기록일별 등급 수</h3>
      <div class="scrollbox" style="max-height:280px"><table><thead><tr><th>기록일</th><th>매수</th><th>중립</th><th>회피</th><th>모델 학습 기준</th></tr></thead><tbody>
      ${s.daily.slice().reverse().map((x) => `<tr><td>${x.asof}</td><td>${x["매수"] || 0}</td><td>${x["중립"] || 0}</td><td>${x["회피"] || 0}</td><td class="mute">~${x.model_until || "-"}</td></tr>`).join("")}</tbody></table></div></div>`;
  $("#t-body").querySelectorAll("tr[data-code]").forEach((el) => el.addEventListener("click", () => open(el.dataset.code)));
  bindPickTable($("#t-body"));
  loadMock();
}

// 🏦 KIS 모의 계좌 (실제 주문·가짜 돈) — core/autotrade.py. 아침 출근 전 '오늘 주문 실행' 버튼.
async function loadMock() {
  const el = $("#mock-card"); if (!el) return;
  const m = await api("/api/mock").catch(() => null);
  if (!m || !m.ready) { el.innerHTML = `<h3>🏦 KIS 모의 계좌</h3><p class="mute">${m?.message || "모의 계좌에 연결하지 못했습니다."}</p>`; return; }
  const B = m.balance || {}, P = m.plan || {}, H = B.holdings || [], now = Object.fromEntries(H.map((h) => [h.code, h]));
  const wonS = (x) => x == null ? "-" : `<span class="${signCls(x)}">${x >= 0 ? "+" : "−"}${won(Math.abs(x))}원</span>`;
  const tile = (l, v, sub) => `<div class="pt-tile"><div class="small mute">${l}</div><div class="pt-val">${v}</div>${sub ? `<div class="small mute">${sub}</div>` : ""}</div>`;
  const ok = !P.done_today && /동시호가|장중/.test(P.market_open_soon || "") && ((P.buys || []).length || (P.sells || []).length);
  const live = (m.ledger || []).filter((x) => ["ordered", "held", "sell_ordered"].includes(x.status));
  const st = { ordered: "체결 대기", held: "보유", sell_ordered: "매도 주문", closed: "매도 완료", unfilled: "미체결" };
  const row = (x) => { const h = now[x.code], cur = h?.price, ret = x.buy_price && cur ? cur / x.buy_price - 1 : null;
    return `<tr data-code="${x.code}"><td><b>${x.name}</b></td><td class="small mute">${String(x.signal).slice(5)} · ${x.rank}위${x.an8 != null ? ` · ${x.an8}/8` : ""}</td>` +
      `<td>${String(x.buy_date).slice(5)} · ${x.buy_price ? won(x.buy_price) : "체결 확인 중"}</td><td>${x.qty.toLocaleString()}</td><td>${cur ? won(cur) : "-"}</td>` +
      `<td class="${signCls(ret)}">${ret == null ? "-" : pct(ret)}</td><td>${st[x.status] || x.status}${x.days_left != null ? ` · ${x.days_left ? `${x.days_left}거래일 남음` : "내일 아침 매도"}` : ""}</td></tr>`; };
  const closed = (m.ledger || []).filter((x) => x.status === "closed");
  el.innerHTML = `<h3>🏦 KIS 모의 계좌 · 실제 주문(가짜 돈)으로 같은 규칙 실행</h3>
    ${m.error ? `<p class="t-avoid small">${m.error}</p>` : ""}
    <div class="pt-tiles">
      ${tile("총 평가", `<b>${won(B.total_eval)}원</b>`, `주식 ${won(B.stock_eval)}원`)}
      ${tile("평가 손익", `<b>${wonS(B.pnl)}</b>`, `보유 ${H.length}종목`)}
      ${tile("예수금 (D+2)", `<b>${won(B.d2_cash)}원</b>`, `오늘 ${won(B.cash)}원`)}
      ${tile("지금", `<b>${P.market_open_soon || "-"}</b>`, P.done_today ? "오늘 주문 실행 완료" : "")}
      ${tile("매도 완료", `<b>${closed.length}건</b>`, closed.length ? `평균 ${pct(closed.reduce((s, x) => s + (x.ret || 0), 0) / closed.length)}` : "첫 매도는 20거래일 뒤")}
    </div>
    <div class="mock-plan">
      <b>☀️ 오늘 아침 주문 계획</b> <span class="small mute">(전 거래일 ${String(P.prev_day || "").slice(5)} 저녁 매수 대상 기준 · 08:30~09:00 실행 시 시가 체결)</span>
      <div class="small" style="margin:6px 0">매수 ${(P.buys || []).length}건: ${(P.buys || []).map((b) => `<b>${b.name}</b> ${b.qty ? `${b.qty.toLocaleString()}주 (약 ${won(b.qty * b.est_price)}원)` : "수량 0"}`).join(" · ") || "없음"}<br>
        매도 ${(P.sells || []).length}건: ${(P.sells || []).map((s) => `<b>${s.name}</b> ${s.qty.toLocaleString()}주 (${s.held_days}거래일 보유)`).join(" · ") || "없음"}
        ${(P.notes || []).length ? `<br><span class="mute">${P.notes.join(" · ")}</span>` : ""}</div>
      <button id="mock-run" class="rt-go" ${ok ? "" : "disabled"}>▶ 오늘 주문 실행 (모의)</button>
      <span class="small mute">${P.done_today ? "오늘은 이미 실행했습니다." : ok ? "하루 한 번만 실행됩니다." : "평일 08:30~15:20 에 주문할 것이 있을 때 누를 수 있습니다."}</span>
    </div>
    <h4 style="margin:14px 0 6px">보유·주문 중 (${live.length})</h4>
    ${live.length ? `<div class="scrollbox" style="max-height:280px"><table class="click"><thead><tr><th>종목</th><th>기록일 · 순위 · 사례</th><th>매수 (체결가)</th><th>수량</th><th>현재가</th><th>수익률</th><th>상태</th></tr></thead><tbody>${live.map(row).join("")}</tbody></table></div>` : `<p class="mute small">아직 없음</p>`}
    ${(m.runs || []).length ? `<details style="margin-top:8px"><summary class="small" style="cursor:pointer"><b>실행 기록 ${m.runs.length}건</b></summary><div class="small">${m.runs.map((r) => `<div><b>${r.date}</b> ${String(r.at).slice(11, 16)} (${r.phase}) — ${(r.results || []).join(" · ") || "주문 없음"}</div>`).join("")}</div></details>` : ""}
    <p class="small mute" style="margin:8px 0 0">가상 계좌(계산)와 같은 매수 대상을 실제 모의 주문으로 실행합니다. 매수: 종목당 약 100만 원·시장가 / 매도: 기록일 + 20거래일이 지나면 다음 아침 시장가(가상 계좌는 20거래일째 종가 — 하룻밤 차이). 모의 서버에서만 주문하며 실전 계좌에는 주문하지 않습니다.</p>`;
  el.querySelectorAll("tr[data-code]").forEach((r) => r.addEventListener("click", () => open(r.dataset.code)));
  $("#mock-run")?.addEventListener("click", async () => {
    const msg = `모의 계좌에 다음 주문을 보낼까요? (가짜 돈)\n\n매수: ${(P.buys || []).map((b) => `${b.name} ${b.qty}주`).join(", ") || "없음"}\n매도: ${(P.sells || []).map((s) => `${s.name} ${s.qty}주`).join(", ") || "없음"}\n\n시장가 주문 · ${P.market_open_soon}`;
    if (!confirm(msg)) return;
    $("#mock-run").disabled = true; $("#mock-run").textContent = "⏳ 주문 중…";
    const r = await api("/api/mock/run", { method: "POST" }).catch((e) => ({ message: String(e) }));
    alert(r.message); loadMock();
  });
}

// 🎯 가상 계좌: 매수 대상을 규칙 그대로(자금 제한 없음) 샀다면 — core/paper.py
function paperCard(p) {
  if (!p || !p.ready) return `<div class="card c12"><h3>🎯 가상 계좌</h3><p class="mute">${p?.message || "아직 계산되지 않았습니다."}</p></div>`;
  const S = p.stats;
  const pc = (x, d = 1) => x == null ? "-" : `<span class="${signCls(x)}">${pct(x, d)}</span>`;
  const wonS = (x) => x == null ? "-" : `<span class="${signCls(x)}">${x >= 0 ? "+" : "−"}${won(Math.abs(x))}원</span>`;
  const tile = (label, value, sub) => `<div class="pt-tile"><div class="small mute">${label}</div><div class="pt-val">${value}</div>${sub ? `<div class="small mute">${sub}</div>` : ""}</div>`;
  const vsK = S.ret != null && S.kospi_ret != null ? S.ret - S.kospi_ret : null;
  const kNote = p.kospi_last && p.kospi_last < p.last ? `지수 데이터 ~${p.kospi_last.slice(5)}` : "같은 날 같은 금액";
  const posRow = (x) => `<tr data-code="${x.code}"><td><b>${x.name}</b></td><td class="small mute">${String(x.signal).slice(5)} · ${x.rank}위${x.an8 != null ? ` · ${x.an8}/8` : ""}</td>` +
    `<td>${String(x.buy_date).slice(5)} · ${won(x.buy)}</td><td>${won(x.last)}</td><td><b>${pc(x.ret)}</b></td><td>${wonS(x.pnl)}</td><td>${x.days_left}일</td></tr>`;
  const closedRow = (x) => `<tr data-code="${x.code}"><td><b>${x.name}</b></td><td>${String(x.buy_date).slice(5)} · ${won(x.buy)}</td><td>${String(x.sell_date).slice(5)} · ${won(x.sell)}</td>` +
    `<td><b>${pc(x.ret)}</b></td><td>${wonS(x.pnl)}</td><td class="small">${pc(x.k_ret)}</td></tr>`;
  return `<div class="card c12"><h3>🎯 가상 계좌 · 매수 대상을 그대로 샀다면 (${p.start} ~ ${p.last})</h3>
    <div class="pt-tiles">
      ${tile("손익 (실현 + 평가)", `<b>${wonS(S.pnl)}</b>`, `실현 ${wonS(S.realized)} · 평가 ${wonS(S.unrealized)}`)}
      ${tile("수익률 (투입 대비)", `<b>${pc(S.ret)}</b>`, vsK == null ? "" : `KOSPI 대비 ${pc(vsK)}p`)}
      ${tile("같은 돈으로 KOSPI", `<b>${pc(S.kospi_ret)}</b>`, kNote)}
      ${tile("매수 / 보유 / 매도", `<b>${S.n_buys} / ${S.n_open} / ${S.n_closed}</b>`, S.win_rate == null ? "승률은 첫 매도 후" : `승률 ${pct0(S.win_rate)}`)}
      ${tile("지금 투입 중", `<b>${won(S.now_invested)}원</b>`, `최대 ${won(S.max_invested)}원`)}
    </div>
    <h4 style="margin:14px 0 6px">보유 중 (${p.open.length})</h4>
    ${p.open.length ? `<div class="scrollbox" style="max-height:300px"><table class="click"><thead><tr><th>종목</th><th>기록일 · 순위 · 사례</th><th>매수</th><th>현재가</th><th>수익률</th><th>손익</th><th>남은 보유</th></tr></thead><tbody>${p.open.map(posRow).join("")}</tbody></table></div>` : `<p class="mute small">보유 종목 없음</p>`}
    <details style="margin-top:10px"><summary class="small" style="cursor:pointer"><b>매도 완료 ${p.closed.length}건</b>${p.skipped.length ? ` · 매수 못 한 ${p.skipped.length}건` : ""}</summary>
      <div class="scrollbox" style="max-height:260px;margin-top:6px"><table class="click"><thead><tr><th>종목</th><th>매수</th><th>매도</th><th>수익률</th><th>손익</th><th>같은 기간 KOSPI</th></tr></thead><tbody>${p.closed.map(closedRow).join("") || '<tr><td colspan="6" class="mute">아직 없음 (첫 매도는 매수 20거래일 뒤)</td></tr>'}</tbody></table></div>
      ${p.skipped.length ? `<p class="small mute">매수 못 함: ${p.skipped.map((x) => `${String(x.date).slice(5)} ${x.name}(${x.why})`).join(" · ")}</p>` : ""}</details>
    <p class="small mute" style="margin:8px 0 0">규칙: 매수 대상(상위 ${p.rule.top} 중 사례 ${p.rule.an8_min}/8 이상)마다 ${won(p.per)}원 · 다음날 시가 매수 → ${p.hold}거래일 뒤 종가 매도 · 손절·분할 없음 · 보유 중 재선정 시 추가 매수 없음 · 비용 반영. 매일 데이터 갱신 때 자동 계산.</p></div>`;
}

// 매수 대상 기록 → 종목별 요약 1줄(최근 기록 순). 줄을 누르면 그 종목의 기록일별 표가 펼쳐짐. '분석' 버튼은 종목 분석으로.
function pickTable(picks, status, now) {
  if (!picks.length) return `<p class="mute">아직 매수 대상 기록이 없습니다 (사례 기록은 2026-12-02부터, 다음 데이터 갱신 후 표시).</p>`;
  const by = new Map();
  picks.forEach((r) => { if (!by.has(r.code)) by.set(r.code, []); by.get(r.code).push(r); });
  const val = (r) => r.ret20 ?? now(r);
  const pc = (v) => v == null ? '<span class="mute">-</span>' : `<span class="${signCls(v)}">${pct(v)}</span>`;
  const rows = [...by.entries()].map(([code, rs]) => {
    const last = rs[0], vs = rs.map(val).filter((v) => v != null), avg = vs.length ? vs.reduce((a, b) => a + b, 0) / vs.length : null;
    const detail = rs.map((r) => `<tr><td>${r.asof}</td><td>${r.rank ? `${r.rank}위` : "-"}</td><td>${r.an8 != null ? `${r.an8}/8` : "-"}</td>` +
      `<td>${won(r.close)}</td><td>${r.entry ? won(r.entry) : "-"}</td><td>${r.ret20 != null ? "20일 확정" : status(r)}</td><td>${pc(val(r))}</td></tr>`).join("");
    return `<tr class="pk-row" data-pk="${code}"><td class="pk-arrow">▸</td><td><b>${last.name}</b><div class="small mute">${last.group || ""}</div></td>` +
      `<td>${rs.length}회</td><td>${last.asof}</td><td>${last.entry ? won(last.entry) : '<span class="mute">진입 대기</span>'}</td><td>${pc(now(last))}</td>` +
      `<td>${rs.length > 1 ? pc(avg) : '<span class="mute">-</span>'}</td><td><button class="pk-open" data-open="${code}">분석</button></td></tr>` +
      `<tr class="pk-detail" data-pkd="${code}" hidden><td></td><td colspan="7"><table class="pk-sub"><thead><tr><th>기록일</th><th>순위</th><th>사례</th><th>기록일 종가</th><th>진입가 (다음날 시가)</th><th>상태</th><th>수익</th></tr></thead><tbody>${detail}</tbody></table></td></tr>`;
  }).join("");
  return `<div class="scrollbox"><table class="pk"><thead><tr><th></th><th>종목</th><th>추천</th><th>최근 기록일</th><th>최근 진입가</th><th>최근 수익</th><th>평균 수익</th><th></th></tr></thead><tbody>${rows}</tbody></table></div>`;
}
function bindPickTable(root) {
  root.querySelectorAll("tr.pk-row").forEach((tr) => tr.addEventListener("click", (e) => {
    const b = e.target.closest("[data-open]"); if (b) return open(b.dataset.open);
    const d = root.querySelector(`tr[data-pkd="${tr.dataset.pk}"]`); d.hidden = !d.hidden;
    tr.classList.toggle("on", !d.hidden); tr.querySelector(".pk-arrow").textContent = d.hidden ? "▸" : "▾";
  }));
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
    <div class="card c12" id="rt-card"><h3>월간 재학습</h3><div id="rt-body" class="mute small">불러오는 중…</div></div>`;
  loadRetrain();
}

// ---------------------------------------------------------------- 월간 재학습
const RT_STEPS = ["0. 백업", "1. 시세 수집", "2. 학습 데이터 재생성", "3. 청산 그리드 재계산", "4. 운영 모델 재학습", "5. 오늘 등급·자산·사례집"];
let rtTimer = null;
const esc = (t) => String(t).replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));
const dt = (t) => (t || "").replace("T", " ").slice(0, 16);
async function loadRetrain() {
  if (view !== "model") { clearInterval(rtTimer); rtTimer = null; return; }
  let r; try { r = await api("/api/retrain"); } catch (e) { return; }
  const box = $("#rt-body"); if (!box) return;
  const last = r.last, bk = r.backups || [];
  const daysAgo = last?.ok ? Math.floor((Date.now() - new Date(last.finished)) / 864e5) : null;
  let h = `<p class="small">새 시세로 패턴 그룹·등급 모델·유사 사례집을 다시 만듭니다. <b>월 1회</b>(월말 장 마감 후) 권장 · 약 1~1.5시간.<br>
    시작 전에 자동 백업하고, 실패하면 자동으로 이전 모델로 복구합니다. 진행 중에도 앱은 <b>기존 모델</b>로 계속 쓸 수 있고, 끝나면 한 번에 교체됩니다.</p>`;
  if (r.running) {
    const i = Math.max(RT_STEPS.findIndex((x) => r.step && x.startsWith(r.step.slice(0, 2))), 0);
    h += `<div class="rt-steps">${RT_STEPS.map((x, j) => `<span class="${j < i ? "done" : j === i ? "now" : ""}">${j < i ? "✓ " : j === i ? "⏳ " : ""}${x.slice(3)}</span>`).join("")}</div>
      <p class="small">${r.step === "되돌리는 중" ? "이전 모델로 되돌리는 중…" : `${dt(r.started).slice(11)} 시작 · 현재 <b>${esc(r.step || "-")}</b>${r.skip_collect ? " (시세 수집 생략)" : ""}`}</p>
      <pre class="rt-log">${esc((r.tail || []).slice(-12).join("\n"))}</pre>`;
  } else {
    h += `<div class="rt-actions">
        <button class="primary rt-go" id="rt-go"${r.update_running ? " disabled" : ""}>⟳ 재학습 시작</button>
        <label class="rt-skip"><input type="checkbox" id="rt-skip"> 오늘 시세는 이미 받음 (수집 생략)</label>
        <button class="ghost" id="rt-back"${bk.length ? "" : " disabled"}>↩ 이전 모델로 되돌리기</button></div>
      ${r.update_running ? '<p class="small t-avoid">데이터 갱신이 진행 중이라 지금은 시작할 수 없습니다.</p>' : ""}`;
  }
  if (last) {
    const lines = (last.summary || []).filter((x) => /완료|복구|✗|학습 구간|그룹|오류/.test(x)).map((x) => x.replace(/^\[[\d:]+\] /, ""));
    h += `<div class="rt-last"><b>마지막 재학습</b> ${dt(last.finished)} · ${last.ok ? '<span class="t-buy">성공</span>' : '<span class="t-avoid">실패 → 이전 모델 유지</span>'}
      ${daysAgo !== null && daysAgo >= 35 ? ` · <span class="t-avoid">${daysAgo}일 지남 — 재학습 권장</span>` : ""}
      ${lines.length ? `<ul>${lines.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>` : ""}</div>`;
  }
  h += `<p class="small mute">백업 ${bk.length ? bk.map((b) => `${b.slice(0, 4)}-${b.slice(4, 6)}-${b.slice(6, 8)} ${b.slice(9, 11)}:${b.slice(11, 13)}`).join(" · ") : "없음"} (최근 3개 보관) · 전체 기록: logs\\retrain.log</p>`;
  box.innerHTML = h;
  $("#rt-go")?.addEventListener("click", startRetrain);
  $("#rt-back")?.addEventListener("click", () => rollbackRetrain(bk[0]));
  if (r.running && !rtTimer) rtTimer = setInterval(loadRetrain, 5000);
  if (!r.running && rtTimer) { clearInterval(rtTimer); rtTimer = null; loadStatus(); if (view === "model") loadModel(); }
}
async function startRetrain() {
  const skip = $("#rt-skip")?.checked;
  const n = new Date(), wd = n.getDay(), hm = n.getHours() * 60 + n.getMinutes();
  if (!skip && wd >= 1 && wd <= 5 && hm >= 8 * 60 && hm < 15 * 60 + 40 &&
      !confirm("지금은 장중(15:40 이전)입니다.\n오늘 시세가 종가로 확정되지 않아 오늘 등급이 장중 가격 기준이 되고 성과 기록도 저장되지 않습니다.\n16시 이후를 권장합니다. 그래도 진행할까요?")) return;
  if (!confirm(`재학습을 시작할까요?\n\n· 약 1~1.5시간 (${skip ? "시세 수집 생략" : "시세 수집 포함"})\n· 시작 전 자동 백업, 실패 시 자동 복구\n· 진행 중에는 데이터 갱신을 할 수 없습니다\n· 화면(브라우저)을 닫아도 재학습은 끝까지 진행되고, 끝나면 앱이 스스로 종료됩니다\n· 실행기(exe)에서 [아니요]로 종료하면 재학습도 중단됩니다`)) return;
  const r = await api("/api/retrain", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ skip_collect: !!skip }) });
  alert(r.message); loadStatus(); loadRetrain();
}
async function rollbackRetrain(name) {
  if (!confirm(`가장 최근 백업(${name})으로 모델·등급·사례집을 되돌릴까요?\n재학습 결과가 이상할 때 쓰는 기능입니다. (몇 초 소요)`)) return;
  const r = await api("/api/retrain/rollback", { method: "POST" });
  alert(r.message); loadStatus(); loadModel();
}

// 화면을 닫으면 앱 서버도 꺼지도록 살아 있음 신호를 보냄 (서버 app.py 의 _watchdog)
const beat = () => fetch("/api/heartbeat", { method: "POST", keepalive: true }).catch(() => {});
beat();
setInterval(beat, 15000);
document.addEventListener("visibilitychange", () => { if (!document.hidden) beat(); });
window.addEventListener("pagehide", () => navigator.sendBeacon("/api/bye"));

// 첫 화면 기록 (주소에 #화면/종목코드 가 있으면 그 화면으로)
{ const [v0, c0] = location.hash.slice(1).split("/");
  if (v0 && document.getElementById(`view-${v0}`)) { history.replaceState({ v: v0, code: c0 || null }, "", location.hash); if (c0) current = c0; show(v0, true); if (c0 && v0 === "analyze") analyze(c0); }
  else history.replaceState({ v: view, code: null }, "", location.pathname); }
loadStatus();
