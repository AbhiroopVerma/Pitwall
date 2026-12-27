// PITWALL dashboard: plays a race lap by lap and shows the engine's call each lap.
// Our stops are either the real car's or the ones you log ("We boxed" / "We stayed out"), and the
// advice follows them. The rest of the page only sees a race: it does not know where it came from.
// The engine (engine.js, a port of model.py) runs here in the browser and answers from laps
// <= the lap shown; this page draws nothing past that lap. No server is needed.
// The whole-field engine (traffic.js) is slower, so it runs in field-worker.js and fills in.
"use strict";

const ENG = window.Pitwall, FIELD = window.PitwallField, DRIVE = window.PitwallDrive;
let INDEX = null, PARAMS = null;
const RACES = new Map();

const $ = (id) => document.getElementById(id);
const S = {
  races: [], summary: null, lap: null, first: 2, last: 2,
  playing: false, timer: null, details: new Map(), key: "",
  worker: null, field: new Map(), fieldError: "",
  real: null,      // the race as it happened
  log: null,       // our logged stops, or null to follow the real ones: {start, boxes: lap -> compound, stayed}
  simFrom: null,   // first lap of ours that is simulated
  asking: false, waitingFor: null, tyrePicked: false,
};
const QUIET_LAPS = 3; // after "We stayed out", laps before asking again
const saved = { // the browser may refuse storage: then nothing is remembered
  get(k) { try { return localStorage.getItem(k); } catch { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch { /* not remembered */ } },
};
const pct = (x) => (x == null ? "–" : `${Math.round(x * 100)}%`);
const sec = (x, d = 1) => (x == null ? "–" : `${x > 0 ? "+" : x < 0 ? "−" : "±"}${Math.abs(x).toFixed(d)}s`);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const tyreLetter = (c) => (c && c !== "?" ? c[0] : "?");

async function getJSON(path) {
  const r = await fetch(path);
  if (!r.ok) throw new Error(`${path}: ${r.status}`);
  return r.json();
}

async function raceObj(year, circuit) {
  const meta = INDEX.races.find((r) => r.year === +year && r.circuit === circuit);
  if (!meta) throw new Error(`race not found: ${year} ${circuit}`);
  if (!RACES.has(meta.file)) RACES.set(meta.file, getJSON(`data/races/${meta.file}`).then((d) => new ENG.Race(d)));
  return RACES.get(meta.file);
}
const nextFrame = () => new Promise((r) => setTimeout(r, 0));

// ---------------------------------------------------------------- pickers
async function init() {
  INDEX = await getJSON("data/index.json");
  PARAMS = new ENG.Params(INDEX.params, INDEX.gh);
  S.races = INDEX.races;
  const years = [...new Set(S.races.map((r) => r.year))].sort((a, b) => b - a);
  $("year").innerHTML = years.map((y) => `<option>${y}</option>`).join("");
  const h = decodeURIComponent(location.hash.slice(1)).split("/");
  const want = h.length >= 4 ? { year: +h[0], circuit: h[1], us: h[2], them: h[3], lap: +h[4] || null }
    : { year: 2025, circuit: "Las Vegas", us: "PIA", them: "LEC", lap: 18 };
  $("year").value = String(want.year);
  fillCircuits(want.circuit);
  await fillCars(want.us, want.them);
  await loadRace(want.lap);
}

function fillCircuits(pick) {
  const y = +$("year").value;
  const list = S.races.filter((r) => r.year === y);
  $("circuit").innerHTML = list.map((r) => `<option value="${esc(r.circuit)}">${esc(r.circuit)}${r.dry ? "" : " (wet)"}</option>`).join("");
  if (pick && list.some((r) => r.circuit === pick)) $("circuit").value = pick;
}

async function fillCars(us, them) {
  const race = await raceObj($("year").value, $("circuit").value);
  const cars = ENG.startOrder(race);
  const opts = cars.map((c) => `<option>${c}</option>`).join("");
  $("us").innerHTML = opts; $("them").innerHTML = opts;
  $("us").value = cars.includes(us) ? us : cars[0];
  $("them").value = cars.includes(them) && them !== $("us").value ? them : cars.find((c) => c !== $("us").value);
}

$("year").addEventListener("change", async () => { fillCircuits(); await fillCars(); });
$("circuit").addEventListener("change", () => fillCars($("us").value, $("them").value));
$("swap").addEventListener("click", () => { const a = $("us").value; $("us").value = $("them").value; $("them").value = a; });
$("pickers").addEventListener("submit", (e) => { e.preventDefault(); loadRace(); });

async function loadRace(startLap) {
  pause();
  const year = $("year").value, circuit = $("circuit").value, us = $("us").value, them = $("them").value;
  if (us === them) { alert("Pick two different cars."); return; }
  $("loading").hidden = false; $("loadmsg").textContent = "Loading the race";
  try { S.real = await raceObj(year, circuit); await nextFrame(); } finally { $("loading").hidden = true; }
  const meta = INDEX.races.find((r) => r.year === +year && r.circuit === circuit);
  S.summary = { year: +year, circuit, us, them, laps_total: S.real.laps_total, dry: meta.dry };
  $("calllabel").textContent = $("whylabel").textContent = them;
  S.first = 2; S.last = S.real.laps_total - 1;
  $("slider").min = S.first; $("slider").max = S.last;
  $("laptotal").textContent = `/ ${S.summary.laps_total}`;
  $("foot").textContent = `${year} ${circuit} · ${us} (us) vs ${them} · parameters fitted on ${PARAMS.fitted_on}` +
    (meta.dry ? "" : " · wet running in this race: the models cover dry running only") +
    ` · each call uses only laps up to the one shown · the engine runs in your browser`;
  startMode(Math.min(Math.max(startLap || S.first, S.first), S.last));
}

// ---------------------------------------------------------------- whose stops
// Until the lap on screen our car did what it really did; from here on it is up to the log.
function startMode(lap) {
  const canLog = S.summary.dry, want = canLog && saved.get("mode") !== "real";
  S.log = want ? { start: lap, boxes: new Map(), stayed: null } : null;
  document.querySelectorAll("#mode button").forEach((b) => {
    b.classList.toggle("on", (b.dataset.mode === "log") === want);
    b.setAttribute("aria-pressed", String((b.dataset.mode === "log") === want));
    if (b.dataset.mode === "log") { b.disabled = !canLog; b.title = canLog ? "" : "Dry races only: our laps after a stop can't be simulated in the wet"; }
  });
  S.field = new Map();
  buildRace(lap);
  setLap(lap);
}
$("mode").addEventListener("click", (e) => {
  const mode = e.target.dataset.mode;
  if (!mode || !S.summary) return;
  pause(); saved.set("mode", mode); startMode(S.lap);
});

// The race our car has had, given its stops. Calls already made for laps before `lap` still stand.
function buildRace(lap) {
  const sm = S.summary, { us, them } = sm;
  let race = S.real; S.simFrom = null;
  if (S.log) {
    const stops = new Map(DRIVE.realStops(S.real, us).filter((l) => l <= S.log.start).map((l) => [l, S.real.at("compound", l + 1, us)]));
    S.log.boxes.forEach((c, l) => stops.set(l, c));
    ({ race, from: S.simFrom } = DRIVE.drive(S.real, us, stops, PARAMS));
  }
  S.eng = new ENG.Engine(race, us, them, PARAMS);
  sm.rows = [];
  for (let t = S.first; t <= S.last; t++) sm.rows.push(ENG.summaryRow(S.eng, t));
  sm.result = ENG.result(race, us, them);
  S.details = new Map();
  S.field = new Map([...S.field].filter(([l]) => l < lap));
  startField(lap);
}

// Log what our car did at the end of the next lap: `compound` if it boxed, null if it stayed out
function logStop(compound) {
  if (!S.log || S.lap >= S.last) return;
  const lap = S.lap + 1, resume = S.asking || S.playing, L = S.log;
  L.start = Math.min(L.start, S.lap);
  [...L.boxes.keys()].filter((l) => l >= lap).forEach((l) => L.boxes.delete(l));
  L.stayed = compound ? null : S.lap;
  if (compound) L.boxes.set(lap, compound);
  S.tyrePicked = false;
  buildRace(lap);
  setLap(lap);
  if (resume) play();
}
function undoStop() {
  const lap = Math.max(...S.log.boxes.keys());
  pause();
  S.log.boxes.delete(lap); S.log.stayed = null;
  buildRace(lap);
  setLap(lap - 1);
}
$("boxed").addEventListener("click", () => logStop($("tyre").value));
$("stayed").addEventListener("click", () => logStop(null));
$("undo").addEventListener("click", undoStop);
$("tyre").addEventListener("change", () => { S.tyrePicked = true; });

const theCall = (d) => FIELD.capped(d, $("limit").value === "" ? null : +$("limit").value);
const quiet = (lap) => S.log && S.log.stayed != null && lap >= S.log.stayed && lap < S.log.stayed + QUIET_LAPS;
// Is there a box call on this lap that nobody has answered?
function unanswered() {
  const d = S.field.get(S.lap);
  return !!(S.log && d && S.lap < S.last && theCall(d)[0].startsWith("BOX") && !quiet(S.lap) && !S.log.boxes.has(S.lap + 1));
}
function ask() { // stop the clock until we know what our car did
  pause(); S.asking = true;
  $("live").lastElementChild.textContent = "WAITING FOR YOU";
  $("ask").classList.add("waiting");
}

// ---------------------------------------------------------------- playback
function delayFor(lap) {
  const v = $("speed").value;
  if (v !== "race") return +v;
  const row = S.summary.rows.find((r) => r.lap === lap + 1);
  return Math.max(20000, Math.min(180000, ((row && row.lap_time) || 90) * 1000));
}
let tickStart = 0, tickLen = 1, raf = null;
function animateTick() {
  const f = Math.min(1, (performance.now() - tickStart) / tickLen);
  $("tick").firstElementChild.style.width = `${f * 100}%`;
  if (S.playing) raf = requestAnimationFrame(animateTick);
}
function schedule() {
  clearTimeout(S.timer);
  if (!S.playing) return;
  if (S.lap >= S.last) { pause(); return; }
  tickLen = delayFor(S.lap); tickStart = performance.now();
  cancelAnimationFrame(raf); raf = requestAnimationFrame(animateTick);
  S.timer = setTimeout(nextLap, tickLen);
}
function nextLap() {
  // never run past a lap whose call is still being worked out: it might be "box"
  if (S.log && !S.field.has(S.lap) && !S.fieldError) { S.waitingFor = S.lap; return; }
  setLap(S.lap + 1); schedule();
}
function play() {
  if (!S.summary) return;
  if (S.lap >= S.last) setLap(S.first);
  if (unanswered()) { ask(); return; }
  S.playing = true; $("play").classList.add("on"); $("play").textContent = "❚❚";
  $("live").classList.add("on"); $("live").lastElementChild.textContent = "LIVE REPLAY";
  schedule();
}
function pause() {
  S.playing = false; S.asking = false; S.waitingFor = null; $("ask").classList.remove("waiting"); clearTimeout(S.timer); cancelAnimationFrame(raf);
  $("play").classList.remove("on"); $("play").textContent = "▶";
  $("live").classList.remove("on"); $("live").lastElementChild.textContent = "REPLAY PAUSED";
  $("tick").firstElementChild.style.width = "0";
}
$("play").addEventListener("click", () => (S.playing ? pause() : play()));
$("back").addEventListener("click", () => S.summary && setLap(Math.max(S.first, S.lap - 1)));
$("fwd").addEventListener("click", () => S.summary && (unanswered() ? logStop(null) : setLap(Math.min(S.last, S.lap + 1))));
$("slider").addEventListener("input", (e) => setLap(+e.target.value));
$("speed").addEventListener("change", () => S.playing && schedule());
document.addEventListener("keydown", (e) => {
  if (["SELECT", "INPUT"].includes(document.activeElement.tagName) && e.key !== " ") return;
  if (e.key === " ") { e.preventDefault(); S.playing ? pause() : play(); }
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.key === "b" && S.log) $("boxed").click();
  if (e.key === "s" && S.log) $("stayed").click();
  if (e.key === "ArrowRight") $("fwd").click();
  if (e.key === "ArrowLeft") $("back").click();
});

function setLap(lap) {
  if (S.asking && lap !== S.lap) pause();
  if (lap !== S.lap) S.tyrePicked = false;
  S.lap = lap;
  $("slider").value = lap; $("lapnow").textContent = lap;
  history.replaceState(null, "", `#${S.summary.year}/${S.summary.circuit}/${S.summary.us}/${S.summary.them}/${lap}`);
  drawHistory();
  S.worker.postMessage({ lap });
  renderFieldGame();
  getDetail(lap).then((d) => { if (S.lap === lap) renderDetail(d); });
  if (lap + 1 <= S.last) getDetail(lap + 1);
}

function getDetail(lap) {
  if (!S.details.has(lap)) S.details.set(lap, Promise.resolve(ENG.lapDetail(S.eng, lap)));
  return S.details.get(lap);
}

// ---------------------------------------------------------------- one lap
function renderDetail(x) {
  const sm = S.summary, us = sm.us, them = sm.them;
  $("flag").hidden = !(x.decision && x.decision.flag);
  if (!x.ok) {
    if (S.lap >= S.last) {
      const R = sm.result;
      setCall(R.gap < 0 ? "stay" : "plan", "CHEQUERED FLAG",
        `${us} finished ${R.gap < 0 ? "ahead of" : "behind"} ${them} by ${Math.abs(R.gap).toFixed(1)}s.`, "FINISH");
    } else {
      setCall("stay", "No call yet", "Not enough clean laps to measure pace yet.", "–");
    }
    ["pbest", "pwait", "pcycle", "ucbig", "gapbig"].forEach((id) => ($(id).textContent = "–"));
    $("ucsub").textContent = $("gapsub").textContent = "\u00a0"; meter(null, "");
    $("options").innerHTML = ""; $("rivalplot").innerHTML = ""; $("rivalhint").textContent = "\u00a0";
    renderField(x.field, null);
    return;
  }
  const d = x.decision;
  const best = d.options.reduce((a, b) => (b.p_flag > a.p_flag ? b : a));
  const pick = d.options.find((o) => o.label === d.why) || best;
  const wait = d.options.find((o) => o.box_lap == null);
  const boxNow = d.options.find((o) => o.box_lap === d.lap + 1);
  const kind = d.call.startsWith("BOX") ? "box" : d.call.startsWith("PLAN") ? "plan" : "stay";
  setCall(kind, d.call, reason(d, pick), d.phase.replace("_", " "));
  $("pbest").textContent = pct(pick.p_flag);
  $("pwait").textContent = wait ? pct(wait.p_flag) : "–";
  $("pcycle").textContent = pct(pick.p_cycle);

  // gap card
  $("gapbig").textContent = sec(d.gap);
  $("gapbig").style.color = d.gap > 0 ? "#ff9cc5" : "#6ff0dc";
  $("gapsub").textContent = `${d.gap > 0 ? "behind" : "ahead of"} ${them}` + (d.us.just_boxed || d.them.just_boxed ? " (out-lap loss counted)" : "");
  $("kpi").textContent = `${sec(d.pi, 2)}/lap ${d.pi > 0 ? "slower" : "faster"}`;
  $("kbase").textContent = d.base_pi == null ? "–" : `${sec(d.base_pi, 2)}/lap`;
  $("kloss").textContent = `${d.loss.toFixed(1)}s` + (d.flag ? ` (${d.flag} cheaper)` : "");
  $("krejoin").textContent = !boxNow ? "–" : boxNow.traffic_car
    ? `behind ${boxNow.traffic_car}, −${boxNow.traffic.toFixed(1)}s` : "clear air";

  // undercut / defence card
  const cyc = d.phase === "CYCLE";
  if (cyc && d.gap > 0) {
    $("uclabel").textContent = "Undercut: laps they must stay out";
    $("ucbig").textContent = d.nstar == null ? "∞" : `${d.nstar}+`;
    $("ucsub").textContent = d.nstar == null ? "The new-set gain never covers the gap." : `${them} must stay out ${d.nstar}+ laps after we box`;
    meter(d.p_stay_nstar, d.nstar == null ? "" : `Chance they stay out that long: ${pct(d.p_stay_nstar)}`);
  } else if (cyc) {
    $("uclabel").textContent = "Defence: their undercut";
    $("ucbig").textContent = d.their_nstar == null ? "safe" : `${d.their_nstar}+`;
    $("ucsub").textContent = d.their_nstar == null ? `${them} cannot undercut from there.`
      : `${them}'s undercut works if we stay out ${d.their_nstar}+ laps after they box`;
    meter(d.their_nstar == null ? 1 : d.their_nstar > 1 ? 0.8 : 0.15,
      d.their_nstar == null ? "" : d.their_nstar > 1 ? "Covering next lap holds the position" : "Covering next lap does NOT hold it");
  } else {
    const t = { THEY_STOPPED: [`${them} has stopped`, "Every lap we stay out costs us the new-set gain."],
      WE_STOPPED: ["Our stop is done", `${them} still has to stop.`],
      NO_CYCLE: ["No stops left", "Position now changes only on track."] }[d.phase] || ["–", ""];
    $("uclabel").textContent = "Pit cycle"; $("ucbig").textContent = t[0]; $("ucsub").textContent = t[1];
    meter(null, "");
  }
  $("ucbig").style.fontSize = $("ucbig").textContent.length > 6 ? "26px" : "";
  $("kd").textContent = `${d.d_us.toFixed(2)}s/lap`;
  $("kpass").textContent = `${pct(x.circuit.pass_equal)}/lap · 10 laps fresher ${pct(x.circuit.pass_10_fresher)}`;
  $("kfollow").textContent = d.followed ? `${d.followed}` : "0";

  renderCar($("carus"), d.us, "US", x.norms, d.d_us);
  renderCar($("carthem"), d.them, "RIVAL", x.norms, d.d_them);
  renderOptions(d, pick);
  renderRival(x, d);
  renderField(x.field, boxNow && boxNow.traffic_car);
  $("explain").innerHTML = x.explain.map((l) => `<li>${esc(l)}</li>`).join("");
}

function reason(d, pick) {
  if (d.call.startsWith("BOX")) return `Boxing now beats waiting: ${pct(pick.p_flag)} vs ${pct((d.options.find((o) => o.box_lap == null) || {}).p_flag)} to be ahead at the flag.`;
  if (d.call.startsWith("PLAN")) return `Best stop is a few laps away (${pick.label}).`;
  if (d.phase === "NO_CYCLE") return "No stops left for either car: hold position.";
  return `Waiting keeps every option open: ${pick.label}.`;
}

function setCall(kind, word, why, phase) {
  const c = $("callcard");
  c.classList.remove("box", "plan", "stay"); c.classList.add(kind);
  $("callword").textContent = word; $("callwhy").textContent = why; $("phase").textContent = phase;
}

function meter(v, label) {
  $("ucmeter").style.width = v == null ? "0" : `${Math.round(v * 100)}%`;
  $("ucmeterlabel").textContent = label || " ";
}

function renderCar(el, c, role, norms, gain) {
  const L = tyreLetter(c.compound);
  const norm = norms[c.compound] || null;
  const f = norm ? Math.min(1, c.age / norm) : 0;
  el.innerHTML = `
    <div class="head"><div class="code">${esc(c.code)}</div><div class="role">${role}</div></div>
    <div class="tyrerow">
      <div class="tyre ${L}">${L}</div>
      <div class="stint ${L}" style="--tc: var(--${(c.compound || "").toLowerCase()}, #888)">
        <div>${c.compound === "?" ? "New set (compound not yet shown)" : `${esc(c.compound)} · ${c.age} laps`}</div>
        <div class="bar"><div style="width:${f * 100}%"></div></div>
        <small>${norm ? `${c.age} of a normal ${norm}-lap stint here` : "&nbsp;"}</small>
      </div>
    </div>
    <dl class="kv">
      <dt>Pace (fuel-corrected)</dt><dd>${c.pace.toFixed(2)}s</dd>
      <dt>Stops so far</dt><dd>${c.stops.length ? c.stops.map((s) => `lap ${s}`).join(", ") : "none"}</dd>
      <dt>A new set would gain</dt><dd>${gain.toFixed(2)}s/lap</dd>
    </dl>
    ${c.needs_stop ? '<span class="pill warn">needs a stop</span>' : '<span class="pill ok">can reach the flag</span>'}
    ${c.just_boxed ? '<span class="pill">in the pits</span>' : ""}`;
}

function renderOptions(d, pick) {
  const opts = [...d.options].sort((a, b) => b.p_flag - a.p_flag);
  $("options").innerHTML = opts.map((o) => {
    const color = o.box_lap == null ? "var(--stay)" : "var(--box)";
    const extra = [o.traffic_car ? `traffic: ${o.traffic_car}, −${o.traffic.toFixed(1)}s` : "", o.note].filter(Boolean).join(" · ");
    return `<div class="opt ${o === pick ? "pick" : ""}" data-tip="${esc(o.label)}|${pct(o.p_flag)}|${pct(o.p_cycle)}|${esc(extra || "clear")}">
      <div class="name">${o === pick ? "▸ " : ""}${esc(o.label)}${extra ? `<small>${esc(extra)}</small>` : ""}</div>
      <div class="bars"><div class="b" style="--c:${color};width:${o.p_flag * 100}%"></div>
        <div class="b thin" style="--c:${color};width:${o.p_cycle * 100}%"></div></div>
      <div class="v">${pct(o.p_flag)}</div></div>`;
  }).join("");
  document.querySelectorAll(".opt").forEach((el) => {
    const [n, a, b, t] = el.dataset.tip.split("|");
    tipOn(el, () => `<b>${n}</b><div class="row"><span>P(ahead at flag)</span><span>${a}</span></div>
      <div class="row"><span>P(ahead after cycle)</span><span>${b}</span></div><div class="row"><span>Rejoin</span><span>${t}</span></div>`);
  });
}

function renderField(rows, trafficCar) {
  $("field").querySelector("tbody").innerHTML = (rows || []).map((r) => {
    const cls = r.us ? "us" : r.them ? "them" : r.car === trafficCar ? "traffic" : "";
    const intv = r.pos === 1 ? "Leader" : r.laps_down ? `+${r.laps_down} lap${r.laps_down > 1 ? "s" : ""}` : `+${r.interval.toFixed(1)}`;
    const L = tyreLetter(r.compound);
    return `<tr class="${cls}"><td>${r.pos}</td><td><b>${esc(r.car)}</b>${r.us && simulated() ? '<span class="simtag">simulated</span>' : ""}${r.pit ? '<span class="pitflag">PIT</span>' : ""}${r.car === trafficCar ? '<span class="pitflag">traffic if we box</span>' : ""}</td>
      <td>${intv}</td><td><div class="tyrecell"><span class="tyre sm ${L}">${L}</span>${r.age}</div></td><td>${r.stops}</td></tr>`;
  }).join("");
}

// ---------------------------------------------------------------- the whole field
function startField(lap) {
  if (S.worker) S.worker.terminate();
  S.fieldError = "";
  S.worker = new Worker("field-worker.js");
  S.worker.onmessage = (e) => {
    if (e.data.error) S.fieldError = e.data.error;
    else S.field.set(e.data.lap, e.data.d);
    if (e.data.error || e.data.lap === S.lap) renderFieldGame();
    else if (e.data.lap < S.lap) { drawFinish(); drawTimeline(); }
    if (S.waitingFor === S.lap && (S.fieldError || S.field.has(S.lap)) && S.playing) { S.waitingFor = null; nextLap(); }
  };
  S.worker.onerror = (e) => { S.fieldError = e.message || "the worker did not start"; renderFieldGame(); };
  const { year, circuit, laps_total, laps, cars, neutral, line, y, age, compound, pit_in, pit_out } = S.eng.race;
  S.worker.postMessage({ race: { year, circuit, laps_total, laps, cars, neutral, line, y, age, compound, pit_in, pit_out },
    params: INDEX.params, gh: INDEX.gh, us: S.summary.us, lap,
    laps: S.summary.rows.map((r) => r.lap).filter((l) => !S.field.has(l)) });
}
$("limit").addEventListener("change", () => S.summary && renderFieldGame());

function setFieldCall(kind, word, why) {
  const c = $("fcallcard");
  c.classList.remove("box", "plan", "stay", "wait"); c.classList.add(kind);
  $("fcallword").textContent = word; $("fcallwhy").textContent = why;
}

const place = (x) => `P${x.toFixed(1)}`;
function whyField(d, word, why) {
  if (word.startsWith("BOX")) {
    const gain = d.stay_finish - d.finish[0];
    return d.laps.length < 2 ? "Last chance to make the stop." : gain < 0.1 ? "Boxing now is slightly better than waiting."
      : `Boxing now is worth about ${gain.toFixed(1)} places over waiting.`;
  }
  return `${why[0].toUpperCase()}${why.slice(1)}.`;
}

function renderFieldGame() {
  const { us, them } = S.summary, race = S.eng.race, d = S.field.get(S.lap), row = S.summary.rows.find((r) => r.lap === S.lap);
  drawFinish(); drawTimeline(); renderLog();
  ["fbox", "fwait"].forEach((id) => ($(id).textContent = "–"));
  const running = race.has(us, S.lap), pos = running ? race.order(S.lap).indexOf(us) + 1 : null;
  $("fpos").textContent = pos ? `P${pos} now` : "–";
  const [comp, age] = running ? race.tyre(us, S.lap) : ["?", 0];
  $("ftyre").innerHTML = !running ? "" : comp === "?" ? "in the pits" : `<span class="tyre sm ${tyreLetter(comp)}">${tyreLetter(comp)}</span>${age} laps old`;
  $("fstats").hidden = S.lap >= S.last || !d || !d.laps.length; // nothing to choose between
  if (S.lap >= S.last) return renderFlag();
  if (!d) {
    $("fnash").textContent = $("roadsay").textContent = "\u00a0"; $("roadplot").innerHTML = "";
    $("frivals").querySelector("tbody").innerHTML = "";
    if (S.fieldError) setFieldCall("wait", "Not available", S.fieldError);
    else if (!running) setFieldCall("wait", "Not running", `${us}'s race ended on lap ${race.lastLap(us, S.lap)}.`);
    else if (S.field.has(S.lap)) setFieldCall("wait", "No call yet", "Not enough clean laps to measure pace yet.");
    else setFieldCall("wait", "Working it out…", "Playing out every car's stop.");
    return;
  }
  const [word, why] = theCall(d), r = d.rejoin, canBox = d.laps.length > 0, box = word.startsWith("BOX");
  if (box && S.log && S.log.boxes.has(S.lap + 1)) setFieldCall("stay", "BOXING", `Logged: we box at the end of lap ${S.lap + 1}.`);
  else if (box && quiet(S.lap)) setFieldCall("stay", "STAYING OUT", `Logged. Boxing still looks better, so it will ask again on lap ${S.log.stayed + QUIET_LAPS}.`);
  else setFieldCall(box ? "box" : "stay", word, whyField(d, word, why));
  if (canBox) $("fbox").textContent = place(d.finish[0]);
  $("fwait").textContent = d.laps.length === 1 ? "–" : place(d.stay_finish);
  const same = row && row.call && row.call.startsWith("BOX") === box;
  $("fnash").textContent = !canBox ? "" : (same ? `Same answer as against ${them} alone.` : `Against ${them} alone the answer is different: ${row && row.call ? row.call.toLowerCase() : "no call"}.`)
    + ` If every rival planned perfectly: ${d.nash.call.toLowerCase()}.`;
  $("roadsay").textContent = r ? roadWords(d) : "\u00a0";
  drawRoad(d);
  const jump = new Map(r ? r.jumpers : []);
  $("frivals").querySelector("tbody").innerHTML = d.rivals.length ? d.rivals.map(([c, boxes, beat]) => {
    const j = jump.get(c);
    return `<tr class="${c === them ? "them" : ""} ${j > 0.5 ? "high" : ""}"><td><b>${esc(c)}</b></td><td>${boxes ? pct(boxes) : "–"}</td>
      <td>${j == null ? "–" : pct(j)}</td><td>${pct(beat)}</td></tr>`;
  }).join("") : `<tr><td colspan="4">No car is close enough to change ${esc(us)}'s finishing place.</td></tr>`;
  if (S.playing && unanswered()) ask();
}

function roadWords(d) {
  const r = d.rejoin, n = Math.round(r.jumped_by), cars = (k) => `${k} car${k === 1 ? "" : "s"}`;
  const train = d.laps.length < 2 ? "" : d.max_train == null ? " Not worth it even on a clear road." : d.max_train === 0 ? " Only worth it on a clear road."
    : ` Still worth it stuck behind up to ${cars(d.max_train)}${d.max_train === FIELD.MAX_TRAIN ? " or more" : ""}.`;
  return `${n ? `About ${cars(n)} would jump us` : "Nobody should jump us"}, and traffic would cost about ${r.cost.toFixed(1)}s.${train}`;
}

// The buttons, and what is real and what is simulated
function renderLog() {
  const { us } = S.summary, L = S.log, lap = S.lap + 1, race = S.eng.race;
  $("ask").hidden = !L || S.lap >= S.last || !race.has(us, S.lap);
  $("askq").textContent = `End of lap ${lap}: what did our car do?`;
  if (L && !S.tyrePicked) $("tyre").value = L.boxes.get(lap) || DRIVE.pickTyre(race, us, S.lap, PARAMS);
  const last = L && L.boxes.size ? Math.max(...L.boxes.keys()) : null;
  $("undo").hidden = last == null;
  $("undo").textContent = `Undo our lap ${last} stop`;
  const old = simulated() && race.age[us][race.idx.get(S.lap)] > ENG.liveNorm(race, PARAMS, race.at("compound", S.lap, us), S.lap);
  $("fstate").textContent = !L ? `Following ${us}'s real stops.`
    : !simulated() ? "Every lap so far is real." : `Our laps are simulated from lap ${S.simFrom}. The other cars are real and don't react to us.`
      + (old ? " These tyres are past a normal stint here, so our pace is a guess." : "");
}
const simulated = () => S.simFrom != null && S.simFrom <= S.lap;

function renderFlag() {
  const { us } = S.summary, race = S.eng.race, stops = (r) => {
    const l = r.stopLaps(us, r.laps_total);
    return l.length ? `stopping on lap${l.length > 1 ? "s" : ""} ${l.join(", ")}` : "without stopping";
  };
  const p = DRIVE.finishPlace(race, us), q = DRIVE.finishPlace(S.real, us);
  const oneSet = simulated() && race.compoundsUsed(us, race.laps_total).size < 2;
  setFieldCall(p <= q ? "stay" : "plan", `P${p} AT THE FLAG`, !simulated() ? `${us} finished P${p}, ${stops(race)}.`
    : `We finished P${p}, ${stops(race)}. The real ${us} finished P${q}, ${stops(S.real)}.` + (oneSet ? " But we only used one compound, which is against the rules in a dry race." : ""));
  $("roadplot").innerHTML = ""; $("roadsay").textContent = "The race is over."; $("fnash").textContent = "\u00a0";
  $("frivals").querySelector("tbody").innerHTML = "";
}

function drawFinish() {
  const sm = S.summary, laps = [...S.field].filter(([l, d]) => l <= S.lap && d).sort((a, b) => a[0] - b[0]);
  const box = laps.filter(([, d]) => d.laps.length).map(([l, d]) => [l, d.finish[0]]), wait = laps.map(([l, d]) => [l, d.stay_finish]);
  const all = [...box, ...wait].map((p) => p[1]);
  const ticks = niceTicks(1, Math.max(4, ...all)).map((v) => Math.max(1, v)).filter((v, i, a) => a.indexOf(v) === i);
  const stops = [];
  sm.rows.forEach((r) => { if (r.lap + 1 <= S.lap && r.events.includes(`${sm.us} boxed`)) stops.push({ x: r.lap + 1, color: "var(--us)", label: `${sm.us} boxed` }); });
  lineChart($("finishplot"), {
    x: [S.first, sm.laps_total], y: [ticks[ticks.length - 1], 1], yTicks: ticks, yFmt: (v) => `P${v}`, marks: stops, now: S.lap,
    series: [{ name: "Box this lap", color: "var(--box)", pts: box }, { name: "Wait", color: "var(--stay)", pts: wait }],
    extra: (lap) => { const d = S.field.get(lap); return d ? `Call: ${d.call}` : ""; },
  });
}

// The road around the point where we rejoin: our car in the middle, everyone driving right.
function drawRoad(d) {
  const box = $("roadplot"); box.innerHTML = "";
  const W = box.clientWidth || 600, H = box.clientHeight || 210, mid = H / 2 - 6, R = FIELD.REACH_S;
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Cars around the point where we would rejoin" }, box);
  const text = (x, y, s, attrs = {}) => { const t = el("text", { x, y, "text-anchor": "middle", ...attrs }, svg); t.textContent = s; return t; };
  if (!d.rejoin) { text(W / 2, H / 2, "No stop left to make."); return; }
  const X = (s) => W / 2 + s / R * (W / 2 - 34);
  el("rect", { x: 0, y: 14, width: W, height: H - 44, rx: 14, fill: "rgba(255,255,255,0.04)" }, svg);
  el("line", { x1: 8, x2: W - 8, y1: mid, y2: mid, stroke: "var(--axis)", "stroke-dasharray": "10 10" }, svg);
  [-R, -R / 2, R / 2, R].forEach((s) => text(X(s), H - 8, `${Math.abs(s)}s ${s > 0 ? "ahead" : "behind"}`, { class: "zone" }));
  const tyres = new Map(ENG.fieldTable(S.eng.race, S.lap, S.eng.us, S.eng.them).map((r) => [r.car, r]));
  const placed = [], w = 46, h = 26;
  const chip = (car, s) => {
    const x = X(s), us = car === S.summary.us, info = tyres.get(car);
    // cars close together on the road go on separate rows
    const y = us ? mid : [0, -36, 36, -68, 68].map((o) => mid + o).find((c) => !placed.some((p) => Math.abs(p[0] - x) < w + 4 && Math.abs(p[1] - c) < h + 4)) ?? mid;
    placed.push([x, y]);
    const colour = us ? "var(--us)" : info && info.compound !== "?" ? `var(--${{ INTERMEDIATE: "inter" }[info.compound] || String(info.compound).toLowerCase()}, #888)` : "#888";
    const g = el("g", {}, svg);
    if (y !== mid) el("line", { x1: x, x2: x, y1: mid, y2: y, stroke: "var(--grid)" }, g);
    el("rect", { x: x - w / 2, y: y - h / 2, width: w, height: h, rx: 9, class: "chip", style: `stroke:${colour}${us ? ";fill:var(--us)" : ""}` }, g);
    const t = el("text", { x, y: y + 4, "text-anchor": "middle", class: "code", style: us ? "fill:#04211d" : "" }, g); t.textContent = car;
    tipOn(g, () => us ? `<b>${esc(car)}</b>where we rejoin, on new tyres` : `<b>${esc(car)}</b>${Math.abs(s).toFixed(1)}s ${s > 0 ? "ahead of" : "behind"} us when we rejoin` +
      (info ? `<br>${esc(info.compound)}, ${info.age} laps old` : ""));
  };
  chip(S.summary.us, 0);
  d.rejoin.queue.forEach(([c, s]) => chip(c, s));
  d.rejoin.behind.forEach(([c, s]) => chip(c, -s));
}

// ---------------------------------------------------------------- history (laps up to now)
function drawHistory() {
  const sm = S.summary;
  const rows = sm.rows.filter((r) => r.lap <= S.lap);
  const stops = { us: [], them: [] };
  // a row's events happen on the next lap: show them only once that lap has been raced
  sm.rows.forEach((r) => r.lap + 1 <= S.lap && r.events.forEach((e) => {
    if (e === `${sm.us} boxed`) stops.us.push(r.lap + 1);
    if (e === `${sm.them} boxed`) stops.them.push(r.lap + 1);
  }));
  const marks = [...stops.us.filter((l) => l <= S.lap).map((x) => ({ x, color: "var(--us)", label: `${sm.us} boxed` })),
    ...stops.them.filter((l) => l <= S.lap).map((x) => ({ x, color: "var(--them)", label: `${sm.them} boxed` }))];
  const xr = [S.first, sm.laps_total];
  lineChart($("winplot"), {
    x: xr, y: [0, 1], yTicks: [0, .25, .5, .75, 1], yFmt: pct, marks, now: S.lap,
    series: [{ name: "Box this lap", color: "var(--box)", pts: rows.filter((r) => r.box_now != null).map((r) => [r.lap, r.box_now]) },
      { name: "Stay out", color: "var(--stay)", pts: rows.filter((r) => r.wait != null).map((r) => [r.lap, r.wait]) }],
    extra: (lap) => { const r = sm.rows.find((q) => q.lap === lap); return r && r.call ? `Call: ${r.call}` : ""; },
  });
  const gaps = rows.filter((r) => r.raw_gap != null).map((r) => [r.lap, r.raw_gap]);
  const g = gaps.map((p) => p[1]);
  const lo = Math.min(-2, ...g), hi = Math.max(2, ...g);
  const span = niceTicks(lo, hi);
  lineChart($("gapplot"), {
    x: xr, y: [span[0], span[span.length - 1]], yTicks: span, yFmt: (v) => `${v > 0 ? "+" : ""}${v}s`, marks, now: S.lap, zero: true,
    series: [{ name: "Gap", color: "var(--gapline)", pts: gaps }],
  });
  const log = [];
  const really = S.log ? DRIVE.realStops(S.real, sm.us).filter((l) => !stops.us.includes(l)) : [];
  sm.rows.forEach((r) => {
    if (r.lap + 1 > S.lap) return;
    r.events.forEach((e) => log.push(`Lap ${r.lap + 1}: ${e}`));
    if (really.includes(r.lap + 1)) log.push(`Lap ${r.lap + 1}: the real ${sm.us} boxed here, we didn't`);
  });
  if (S.lap >= S.last) {
    const R = sm.result;
    log.push(`<span class="result">Final: ${sm.us} ${R.gap < 0 ? "ahead of" : "behind"} ${sm.them} by ${Math.abs(R.gap).toFixed(1)}s</span>`);
  }
  $("log").innerHTML = log.length ? log.reverse().map((l) => `<li class="${l.includes("result") ? "result" : ""}">${l.startsWith("<") ? l : esc(l)}</li>`).join("")
    : "<li>No stops yet.</li>";
}

function drawTimeline() {
  const sm = S.summary, race = S.eng.race, stops = { us: race.stopLaps(sm.us, S.lap), them: race.stopLaps(sm.them, S.lap) };
  const said = (lap) => { const d = S.field.get(lap); return d ? theCall(d)[0] : null; };
  $("timeline").innerHTML = sm.rows.map((r) => {
    const shown = r.lap <= S.lap;
    const word = shown && said(r.lap), c = !word ? "" : word.startsWith("BOX") ? "c-box" : "c-stay";
    const mu = shown && stops.us.includes(r.lap) ? '<span class="m us"></span>' : "";
    const mt = shown && stops.them.includes(r.lap) ? '<span class="m them"></span>' : "";
    const sc = shown && r.neutral ? "sc" : "";
    return `<div class="cell ${c} ${sc} ${r.lap === S.lap ? "now" : ""}" data-lap="${r.lap}">${mu}${mt}</div>`;
  }).join("");
  $("timeline").querySelectorAll(".cell").forEach((el) => {
    const lap = +el.dataset.lap, r = sm.rows.find((q) => q.lap === lap);
    el.addEventListener("click", () => setLap(lap));
    tipOn(el, () => lap > S.lap ? `<b>Lap ${lap}</b>not raced yet` :
      `<b>Lap ${lap}</b>${esc(said(lap) || "no call")}${r.neutral ? "<br>safety car / VSC" : ""}`);
  });
}

// ---------------------------------------------------------------- charts (plain SVG)
const NS = "http://www.w3.org/2000/svg";
function el(tag, attrs, parent) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e);
  return e;
}
function niceTicks(lo, hi) {
  const step = [1, 2, 5, 10, 20, 50].find((s) => (hi - lo) / s <= 6) || 100;
  const a = Math.floor(lo / step) * step, b = Math.ceil(hi / step) * step;
  const out = []; for (let v = a; v <= b + 1e-9; v += step) out.push(+v.toFixed(6));
  return out;
}

function lineChart(box, o) {
  const W = box.clientWidth || 600, H = box.clientHeight || 240, m = { l: 44, r: 14, t: 10, b: 26 };
  const X = (v) => m.l + (v - o.x[0]) / (o.x[1] - o.x[0]) * (W - m.l - m.r);
  const Y = (v) => m.t + (1 - (v - o.y[0]) / (o.y[1] - o.y[0])) * (H - m.t - m.b);
  box.innerHTML = "";
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" }, box);
  o.yTicks.forEach((v) => {
    el("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), stroke: o.zero && v === 0 ? "var(--axis)" : "var(--grid)", "stroke-width": 1 }, svg);
    const t = el("text", { x: m.l - 8, y: Y(v) + 4, "text-anchor": "end" }, svg); t.textContent = o.yFmt(v);
  });
  const xs = niceTicks(o.x[0], o.x[1]).filter((v) => v >= o.x[0] && v <= o.x[1]);
  xs.forEach((v) => { const t = el("text", { x: X(v), y: H - 6, "text-anchor": "middle" }, svg); t.textContent = v; });
  el("line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, stroke: "var(--axis)" }, svg);
  // not-yet-raced region
  if (o.now < o.x[1]) el("rect", { x: X(o.now), y: m.t, width: X(o.x[1]) - X(o.now), height: H - m.t - m.b, fill: "rgba(255,255,255,0.025)" }, svg);
  (o.marks || []).forEach((k) => el("line", { x1: X(k.x), x2: X(k.x), y1: m.t, y2: H - m.b, stroke: k.color, "stroke-width": 2, "stroke-dasharray": "3 3" }, svg));
  o.series.forEach((s) => {
    if (!s.pts.length) return;
    // split into runs where laps are consecutive, so gaps in a series stay gaps
    let d = "", prev = null;
    s.pts.forEach(([x, y]) => { d += `${prev != null && x === prev + 1 ? "L" : "M"}${X(x).toFixed(1)},${Y(y).toFixed(1)}`; prev = x; });
    el("path", { d, fill: "none", stroke: s.color, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }, svg);
    const [lx, ly] = s.pts[s.pts.length - 1];
    el("circle", { cx: X(lx), cy: Y(ly), r: 4, fill: s.color, stroke: "#11152a", "stroke-width": 2 }, svg);
  });
  el("line", { x1: X(o.now), x2: X(o.now), y1: m.t, y2: H - m.b, stroke: "rgba(255,255,255,0.55)", "stroke-width": 1 }, svg);
  // hover: crosshair + tooltip
  const cross = el("line", { y1: m.t, y2: H - m.b, stroke: "rgba(255,255,255,0.5)", "stroke-width": 1, visibility: "hidden" }, svg);
  const dots = o.series.map((s) => el("circle", { r: 4, fill: s.color, stroke: "#11152a", "stroke-width": 2, visibility: "hidden" }, svg));
  const hit = el("rect", { x: m.l, y: 0, width: W - m.l - m.r, height: H, fill: "transparent" }, svg);
  const tip = $("tooltip");
  hit.addEventListener("mousemove", (e) => {
    const r = svg.getBoundingClientRect();
    const px = (e.clientX - r.left) * (W / r.width);
    const lap = Math.round(o.x[0] + (px - m.l) / (W - m.l - m.r) * (o.x[1] - o.x[0]));
    if (lap > o.now) { cross.setAttribute("visibility", "hidden"); dots.forEach((c) => c.setAttribute("visibility", "hidden")); tip.classList.remove("on"); return; }
    cross.setAttribute("x1", X(lap)); cross.setAttribute("x2", X(lap)); cross.setAttribute("visibility", "visible");
    let html = `<b>Lap ${lap}</b>`;
    o.series.forEach((s, i) => {
      const p = s.pts.find((q) => q[0] === lap);
      if (p) { dots[i].setAttribute("cx", X(p[0])); dots[i].setAttribute("cy", Y(p[1])); dots[i].setAttribute("visibility", "visible"); }
      else dots[i].setAttribute("visibility", "hidden");
      html += `<div class="row"><span><i style="background:${s.color}"></i>${s.name}</span><span>${p ? o.yFmt(+p[1].toFixed(2)) : "–"}</span></div>`;
    });
    (o.marks || []).filter((k) => k.x === lap).forEach((k) => (html += `<div>${k.label}</div>`));
    if (o.extra) { const t = o.extra(lap); if (t) html += `<div>${esc(t)}</div>`; }
    showTip(html, e);
  });
  hit.addEventListener("mouseleave", () => { tip.classList.remove("on"); cross.setAttribute("visibility", "hidden"); dots.forEach((c) => c.setAttribute("visibility", "hidden")); });
}

function renderRival(x, d) {
  const box = $("rivalplot");
  const stay = (x.rival && x.rival.if_we_stay) || [], boxed = (x.rival && x.rival.if_we_box) || [];
  box.innerHTML = "";
  if (!stay.length) { $("rivalhint").textContent = `${S.summary.them} has no stop left to make.`; return; }
  const laps = stay.map((p) => p[0]);
  const ymax = Math.max(0.1, ...stay.map((p) => p[1]), ...boxed.map((p) => p[1]));
  const yt = niceTicks(0, ymax * 100).map((v) => v / 100);
  const W = box.clientWidth || 400, H = box.clientHeight || 210, m = { l: 40, r: 10, t: 10, b: 26 };
  const n = laps.length, bw = (W - m.l - m.r) / n;
  const Y = (v) => m.t + (1 - v / yt[yt.length - 1]) * (H - m.t - m.b);
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}` }, box);
  yt.forEach((v) => {
    el("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), stroke: "var(--grid)" }, svg);
    const t = el("text", { x: m.l - 8, y: Y(v) + 4, "text-anchor": "end" }, svg); t.textContent = pct(v);
  });
  // undercut works if they box at the end of lap >= d.lap + 1 + N*
  const okFrom = d.phase === "CYCLE" && d.gap > 0 && d.nstar != null ? d.lap + 1 + d.nstar : null;
  if (okFrom != null && okFrom <= laps[n - 1]) {
    const i0 = laps.indexOf(okFrom);
    el("rect", { x: m.l + i0 * bw, y: m.t, width: (n - i0) * bw, height: H - m.t - m.b, fill: "rgba(10,172,35,0.08)" }, svg);
    const right = i0 > n / 2; // no room to the right: write it to the left of the shading
    const t = el("text", { x: m.l + i0 * bw + (right ? -6 : 6), y: m.t + 12, "text-anchor": right ? "end" : "start" }, svg);
    t.textContent = right ? "undercut works from here →" : "undercut works from here";
  }
  const tip = $("tooltip");
  laps.forEach((lap, i) => {
    const a = stay[i][1], b = boxed.length ? boxed[i][1] : null;
    const gw = Math.max(2, bw / (b == null ? 1.6 : 2.6));
    const x0 = m.l + i * bw + (bw - gw * (b == null ? 1 : 2) - (b == null ? 0 : 2)) / 2;
    const bar = (x, v, c) => v > 0 && el("path", { d: roundTop(x, Y(v), gw, Y(0) - Y(v)), fill: c }, svg);
    bar(x0, a, "var(--stay)");
    if (b != null) bar(x0 + gw + 2, b, "var(--box)");
    const t = el("text", { x: m.l + i * bw + bw / 2, y: H - 6, "text-anchor": "middle" }, svg); t.textContent = lap;
    const hit = el("rect", { x: m.l + i * bw, y: m.t, width: bw, height: H - m.t - m.b, fill: "transparent" }, svg);
    hit.addEventListener("mousemove", (e) => showTip(`<b>${S.summary.them} boxes at the end of lap ${lap}</b>
      <div class="row"><span><i style="background:var(--stay)"></i>if we stay out</span><span>${pct(a)}</span></div>
      ${b != null ? `<div class="row"><span><i style="background:var(--box)"></i>if we box this lap</span><span>${pct(b)}</span></div>` : ""}`, e));
    hit.addEventListener("mouseleave", () => tip.classList.remove("on"));
  });
  el("line", { x1: m.l, x2: W - m.r, y1: Y(0), y2: Y(0), stroke: "var(--axis)" }, svg);
  const tot = stay.reduce((s, p) => s + p[1], 0);
  const cover = boxed.find((p) => p[0] === d.lap + 2);
  $("rivalhint").textContent = `Chance ${S.summary.them} boxes in the next ${n} laps if we stay out: ${pct(tot)}.` +
    (cover ? ` If we box this lap, chance they cover the lap after: ${pct(cover[1])}.` : "");
}
function roundTop(x, y, w, h) {
  const r = Math.min(4, w / 2, h);
  return `M${x},${y + h}V${y + r}Q${x},${y} ${x + r},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y + h}Z`;
}

function tipOn(node, html) {
  node.addEventListener("mousemove", (e) => showTip(html(), e));
  node.addEventListener("mouseleave", () => $("tooltip").classList.remove("on"));
}
function showTip(html, e) {
  const t = $("tooltip");
  t.innerHTML = html; t.classList.add("on");
  const w = t.offsetWidth, h = t.offsetHeight;
  let x = e.clientX + 14, y = e.clientY + 14;
  if (x + w > innerWidth - 8) x = e.clientX - w - 14;
  if (y + h > innerHeight - 8) y = e.clientY - h - 14;
  t.style.left = `${x}px`; t.style.top = `${y}px`;
}

let rs = null;
function showMore(on) {
  $("more").hidden = !on; $("morebtn").setAttribute("aria-expanded", String(on));
  $("morebtn").textContent = on ? "Hide the numbers" : "Show all the numbers";
  saved.set("more", on ? "1" : "");
}
$("morebtn").addEventListener("click", () => { showMore($("more").hidden); if (S.summary) setLap(S.lap); }); // charts measure themselves
showMore(saved.get("more") === "1");
addEventListener("resize", () => { clearTimeout(rs); rs = setTimeout(() => S.summary && setLap(S.lap), 150); });
init().catch((e) => { $("loading").hidden = true; setFieldCall("wait", "Could not load", String(e)); });
