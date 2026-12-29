// The pit wall page: plays a race lap by lap, shows the engine's call and lets you act on it.
// One loop: a call comes up, the race holds, you box or stay out, and the page says what that did.
// Our stops are either yours or the real car's. The rest of the page only sees a race: it does not
// know where it came from. The engine (engine.js, a port of model.py) runs here in the browser and
// answers from laps <= the lap shown; this page draws nothing past that lap. No server is needed.
// The whole-field engine (traffic.js) is slower, so it runs in field-worker.js and fills in.
"use strict";

const ENG = window.Pitwall, FIELD = window.PitwallField, DRIVE = window.PitwallDrive;
let INDEX = null, PARAMS = null;
const RACES = new Map();

const $ = (id) => document.getElementById(id);
const S = {
  races: [], summary: null, lap: null, first: 2, last: 2,
  playing: false, timer: null, details: new Map(),
  worker: null, field: new Map(), fieldError: "",
  real: null,      // the race as it happened
  // our own calls, or null to follow the real ones. `done` lists them in lap order:
  // {lap, compound (null = stayed out), against (stayed out against the call), askAt, was, hoped, before}
  log: null,       // {start, done}
  kept: null,      // your calls, kept while you watch the real race
  extra: false,    // you asked for a stop Pitwall doesn't plan
  simFrom: null,   // first lap of ours that is simulated
  asking: false, waitingFor: null, tyrePicked: false, loading: 0,
};
const QUIET_LAPS = 3; // after staying out against the call, wait at least this long before asking again
const CLOSE = 0.1;    // expected places: closer than this is too close to call
const NOTE_LAPS = 4;  // how long "what you just did" stays up
const saved = { // the browser may refuse storage: then nothing is remembered
  get(k) { try { return localStorage.getItem(k); } catch { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch { /* not remembered */ } },
};
const NAMES = { ALB: "Albon", ALO: "Alonso", ANT: "Antonelli", BEA: "Bearman", BOR: "Bortoleto", BOT: "Bottas", COL: "Colapinto",
  DEV: "de Vries", DOO: "Doohan", GAS: "Gasly", HAD: "Hadjar", HAM: "Hamilton", HUL: "Hülkenberg", LAW: "Lawson", LEC: "Leclerc",
  LIN: "Lindblad", MAG: "Magnussen", NOR: "Norris", OCO: "Ocon", PER: "Pérez", PIA: "Piastri", RIC: "Ricciardo", RUS: "Russell",
  SAI: "Sainz", SAR: "Sargeant", STR: "Stroll", TSU: "Tsunoda", VER: "Verstappen", ZHO: "Zhou" };
const name = (c) => NAMES[c] || c;
const pct = (x) => (x == null ? "–" : `${Math.round(x * 100)}%`);
const sec = (x, d = 1) => (x == null ? "–" : `${x > 0 ? "+" : x < 0 ? "−" : "±"}${Math.abs(x).toFixed(d)}s`);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const tyreLetter = (c) => (c && c !== "?" ? c[0] : "?");
const tyreName = (c) => ({ SOFT: "softs", MEDIUM: "mediums", HARD: "hards", INTERMEDIATE: "inters", WET: "wets" }[c] || "new tyres");
const tyreVar = (c) => (c && c !== "?" ? `var(--${{ INTERMEDIATE: "inter" }[c] || String(c).toLowerCase()})` : "#7a8685");
const sentence = (s) => (s ? s[0].toUpperCase() + s.slice(1).toLowerCase() : s);
const plural = (n, w) => `${n} ${w}${n === 1 ? "" : "s"}`;

async function getJSON(path) {
  const r = await fetch(path);
  if (!r.ok) throw new Error(`${path}: ${r.status}`);
  return r.json();
}

async function raceObj(year, circuit) {
  const meta = raceMeta(year, circuit);
  if (!meta) throw new Error(`race not found: ${year} ${circuit}`);
  if (!RACES.has(meta.file)) RACES.set(meta.file, getJSON(`data/races/${meta.file}`).then((d) => new ENG.Race(d))
    .catch((e) => { RACES.delete(meta.file); throw e; })); // so the next try asks again
  return RACES.get(meta.file);
}
const raceMeta = (year, circuit) => INDEX.races.find((r) => r.year === +year && r.circuit === circuit);

// ---------------------------------------------------------------- choosing a race
async function init() {
  INDEX = await getJSON("data/index.json");
  PARAMS = new ENG.Params(INDEX.params, INDEX.gh);
  S.races = INDEX.races;
  const years = [...new Set(S.races.map((r) => r.year))].sort((a, b) => b - a);
  $("year").innerHTML = years.map((y) => `<option>${y}</option>`).join("");
  let h = [];
  try { h = decodeURIComponent(location.hash.slice(1)).split("/"); } catch { /* a broken link: use the default race */ }
  const want = h.length >= 4 && raceMeta(h[0], h[1]) ? { year: +h[0], circuit: h[1], us: h[2], them: h[3], lap: +h[4] || null }
    : { year: 2025, circuit: "Imola", us: "HAM", them: "ALB", lap: 25 };
  $("year").value = String(want.year);
  fillCircuits(want.circuit);
  await fillCars(want.us, want.them);
  await loadRace(want.lap);
}

function fillCircuits(pick) {
  const list = S.races.filter((r) => r.year === +$("year").value);
  $("circuit").innerHTML = list.map((r) => `<option value="${esc(r.circuit)}">${esc(r.circuit)}${r.dry ? "" : " (wet)"}</option>`).join("");
  if (pick && list.some((r) => r.circuit === pick)) $("circuit").value = pick;
}

const usPicked = () => document.querySelector("#us input:checked").value;
async function fillCars(us, them) {
  const year = $("year").value, circuit = $("circuit").value, role = document.querySelector('[name="role"]:checked');
  $("go").disabled = true; $("setupnote").textContent = "";
  let race;
  try { race = await raceObj(year, circuit); } catch (e) {
    $("setupnote").textContent = "That race didn't load. Check your connection and pick it again."; throw e;
  }
  if (year !== $("year").value || circuit !== $("circuit").value) return; // another race was picked meanwhile
  $("go").disabled = false;
  const cars = ENG.startOrder(race).filter((c) => race.lastLap(c, race.laps_total) > S.first), dry = raceMeta(year, circuit).dry;
  const mine = cars.includes(us) ? us : cars[0];
  $("us").innerHTML = cars.map((c) => `<label title="${esc(name(c))}"><input type="radio" name="us" value="${c}" ${c === mine ? "checked" : ""}><span>${c}</span></label>`).join("");
  fillRivals(them);
  if (!dry) $("setupnote").textContent = "It rained in this one. Pitwall learned from dry races, so you can watch but not make the calls.";
  document.querySelector('[name="role"][value="log"]').disabled = !dry;
  document.querySelector(`[name="role"][value="${dry && (role ? role.value : saved.get("mode")) !== "real" ? "log" : "real"}"]`).checked = true;
}
function fillRivals(them) {
  const us = usPicked(), cars = [...document.querySelectorAll("#us input")].map((i) => i.value), i = cars.indexOf(us);
  $("them").innerHTML = cars.filter((c) => c !== us).map((c) => `<option value="${c}">${esc(name(c))}</option>`).join("");
  $("them").value = cars.includes(them) && them !== us ? them : cars[i ? i - 1 : 1]; // the car ahead at the start
}

$("year").addEventListener("change", () => { fillCircuits($("circuit").value); fillCars(usPicked(), $("them").value).catch(() => {}); });
$("circuit").addEventListener("change", () => fillCars(usPicked(), $("them").value).catch(() => {}));
$("us").addEventListener("change", () => fillRivals($("them").value));
$("pickers").addEventListener("submit", (e) => {
  e.preventDefault(); $("setup").close();
  if (raceMeta($("year").value, $("circuit").value).dry) saved.set("mode", document.querySelector('[name="role"]:checked').value);
  loadRace().catch(() => setBoard("wait", "–", "That race didn't load", "Check your connection and choose it again."));
});
async function openSetup() {
  if (!INDEX) return;
  pause();
  const role = document.querySelector(`[name="role"][value="${S.log || !S.summary ? "log" : "real"}"]`); role.checked = true;
  if (S.summary) { // show the race on screen, not a half-made change from last time
    $("year").value = S.summary.year; fillCircuits(S.summary.circuit); await fillCars(S.summary.us, S.summary.them);
  }
  $("setup").showModal();
}
$("setupopen").addEventListener("click", openSetup);
$("another").addEventListener("click", openSetup);
$("setupclose").addEventListener("click", () => $("setup").close());

async function loadRace(startLap) {
  pause();
  const load = ++S.loading, year = $("year").value, circuit = $("circuit").value, us = usPicked(), them = $("them").value;
  $("loading").hidden = false; $("loadmsg").textContent = `Loading ${circuit} ${year}`;
  let real;
  try { real = await raceObj(year, circuit); } finally { if (load === S.loading) $("loading").hidden = true; }
  if (load !== S.loading) return; // a newer choice is loading
  S.real = real; S.kept = null;
  const { dry } = raceMeta(year, circuit);
  S.summary = { year: +year, circuit, us, them, laps_total: S.real.laps_total, dry };
  $("calllabel").textContent = $("whylabel").textContent = name(them);
  $("racename").textContent = `${circuit} ${year}${dry ? "" : ", wet"}`;
  $("racecars").textContent = `Running ${name(us)}, racing ${name(them)}`;
  S.first = 2; S.last = S.real.laps_total - 1;
  $("slider").min = S.first; $("slider").max = S.last;
  $("laptotal").textContent = ` of ${S.summary.laps_total}`;
  $("foot").textContent = `Each call uses only laps up to the one shown. Places are as cars crossed the line, before penalties. Settings learned from ${PARAMS.fitted_on}.` +
    (dry ? " When you make the calls, our laps after your stop are simulated. A rival may box a little earlier or later because of us; the other cars keep their real laps. Tyre type sets how long a set should last, not its pace." : " It rained in this race, and the model only knows dry running.");
  startMode(Math.min(Math.max(Math.round(startLap) || S.first, S.first), S.last));
  $("more").hidden = !dry || saved.get("more") !== "1"; $("morebtn").hidden = !dry;
}

// ---------------------------------------------------------------- who makes the calls
// Until the lap on screen our car did what it really did; from here on it is up to you.
function startMode(lap, log = { start: lap, done: [] }) {
  pause();
  const canLog = S.summary.dry, mine = canLog && saved.get("mode") !== "real";
  S.log = mine ? log : null; S.extra = false;
  $("mode").hidden = !canLog;
  $("mode").textContent = mine ? "Watch the real race" : S.kept ? "Back to my race" : "Take over from here";
  S.field = new Map();
  buildRace(lap);
  setLap(lap);
  keepFocus();
}
$("mode").addEventListener("click", () => {
  if (!S.summary) return;
  if (S.log) { S.kept = S.log.done.length ? S.log : null; saved.set("mode", "real"); startMode(S.lap); }
  else { const mine = S.kept; S.kept = null; saved.set("mode", "log"); startMode(S.lap, mine || undefined); }
});
$("again").addEventListener("click", () => startMode(S.log ? S.log.start : S.first));

// The race our car has had, given its stops. Calls already made for laps before `lap` still stand.
function buildRace(lap) {
  const sm = S.summary, { us, them } = sm;
  let race = S.real; S.simFrom = null; S.moved = [];
  if (S.log) {
    const stops = new Map(DRIVE.realStops(S.real, us).filter((l) => l <= S.log.start).map((l) => [l, S.real.at("compound", l + 1, us)]));
    S.log.done.forEach((k) => { if (k.compound) stops.set(k.lap, k.compound); });
    ({ race, from: S.simFrom, moved: S.moved } = DRIVE.drive(S.real, us, stops, PARAMS));
  }
  S.eng = new ENG.Engine(race, us, them, PARAMS);
  sm.rows = [];
  for (let t = S.first; t <= S.last; t++) sm.rows.push(ENG.summaryRow(S.eng, t));
  sm.result = ENG.result(race, us, them);
  S.details = new Map();
  S.field = new Map([...S.field].filter(([l]) => l < lap));
  startField(lap);
}

const position = (lap) => (S.eng.race.has(S.summary.us, lap) ? S.eng.race.order(lap).indexOf(S.summary.us) + 1 : null);

// Does our car stop at the end of this lap in the race as it stands?
const stopsOn = (lap) => DRIVE.realStops(S.eng.race, S.summary.us).includes(lap);

// What our car does at the end of the next lap: `compound` if it boxes, null if it stays out
function decide(compound) {
  const L = S.log, lap = S.lap + 1;
  if (!L || S.lap >= S.last || !position(S.lap)) return;
  if (compound && stopsOn(S.lap)) return; // it is in the pits already: a second press, not a second stop
  const resume = S.asking || S.playing, booked = stopsOn(lap), against = !compound && (booked || unanswered());
  if (compound || against) {
    const d = S.field.get(S.lap), r = d && d.rejoin, before = { start: L.start, done: L.done.slice() };
    if (compound || booked) L.start = Math.min(L.start, S.lap); // our own race from here, not the real one
    // a new stop changes everything after it; staying out only answers for this lap
    L.done = L.done.filter((k) => (compound ? k.lap < lap : k.lap !== lap));
    L.done.push({ lap, compound, against, was: position(S.lap), before, askAt: askAgain(d), hoped: r && compound ? comeOut(r) : "" });
    L.done.sort((a, b) => a.lap - b.lap);
    if (compound || booked) buildRace(lap);
  }
  S.tyrePicked = false; S.extra = false;
  setLap(lap);
  if (compound || against) announce($("notetext").textContent);
  if (resume) play();
  keepFocus();
}
// The decision the page is talking about: the last one up to the lap on screen
const lastDone = () => (S.log ? S.log.done.filter((k) => k.lap <= S.lap).pop() : undefined);
function undo() {
  const k = lastDone();
  if (!k) return;
  pause();
  S.log.start = k.before.start; S.log.done = k.before.done.filter((q) => q.lap < k.lap);
  buildRace(k.lap);
  setLap(k.lap - 1);
  announce(`Undone. Back to lap ${S.lap}.`);
  keepFocus();
}
const tyrePick = () => document.querySelector("#tyre input:checked").value;
$("boxed").addEventListener("click", () => decide(tyrePick()));
$("stayed").addEventListener("click", () => decide(null));
$("qbox").addEventListener("click", () => decide(tyrePick()));
$("qstay").addEventListener("click", () => decide(null));
$("boxagain").addEventListener("click", () => { S.extra = true; renderFieldGame(); $("boxed").focus(); });
$("undo").addEventListener("click", undo);
$("tyre").addEventListener("change", () => { S.tyrePicked = true; tyreNote(); });

const announce = (text) => { $("announce").textContent = text; };
// A press often hides its own button: don't leave the keyboard nowhere
function keepFocus() {
  requestAnimationFrame(() => {
    const on = document.activeElement;
    if ($("setup").open || (on !== document.body && on.getClientRects().length && !on.disabled)) return;
    const to = S.asking ? $(innerWidth <= 620 ? "qbox" : "boxed") : $("play");
    to.focus({ preventScroll: true });
  });
}

const theCall = (d) => FIELD.capped(d, $("limit").value === "" ? null : +$("limit").value);
const askAgain = (d) => Math.max(S.lap + QUIET_LAPS, (d && nextBest(d) - 1) || 0); // on the next good lap, but not straight away
const quiet = (lap) => !!S.log && S.log.done.some((k) => k.against && lap >= k.lap - 1 && lap < k.askAt);
// Is there a box call on this lap that nobody has answered?
function unanswered() {
  const d = S.field.get(S.lap);
  return !!(S.log && S.summary.dry && d && S.lap < S.last && theCall(d)[0].startsWith("BOX") && !quiet(S.lap) && !stopsOn(S.lap + 1));
}
function hold() { // stop the clock until you choose
  pause(); S.asking = true;
  $("live").textContent = "Your call"; $("play").disabled = true; document.body.classList.add("holding");
  $("fcallcard").classList.remove("held"); void $("fcallcard").offsetWidth; $("fcallcard").classList.add("held");
  renderFieldGame();
  announce(`Lap ${S.lap}. ${$("fhead").textContent}. ${$("fcallwhy").textContent} Box or stay out?`);
  if (innerWidth <= 620) scrollTo({ top: 0 });
  keepFocus();
}

// ---------------------------------------------------------------- playback
function delayFor(lap) {
  const v = $("speed").value;
  if (v !== "race") return +v;
  const row = S.summary.rows.find((r) => r.lap === lap + 1);
  return Math.max(20000, Math.min(180000, ((row && row.lap_time) || 90) * 1000));
}
function schedule() {
  clearTimeout(S.timer);
  if (!S.playing) return;
  if (S.lap >= S.last) { pause(); return; }
  S.timer = setTimeout(nextLap, delayFor(S.lap));
}
function nextLap() {
  if (S.lap >= S.last) { pause(); return; } // the slider got here first
  // never run past a lap whose call is still being worked out: it might be "box"
  if (S.log && !S.field.has(S.lap) && !S.fieldError) { S.waitingFor = S.lap; return; }
  setLap(S.lap + 1);
}
function resume() { // the call we were waiting for came in, or never will
  if (S.playing && S.waitingFor === S.lap && (S.fieldError || S.field.has(S.lap))) { S.waitingFor = null; nextLap(); }
}
function play() {
  if (!S.summary) return;
  if (S.lap >= S.last) setLap(S.first);
  if (unanswered()) { hold(); return; }
  S.playing = true; $("play").classList.add("on"); $("play").setAttribute("aria-label", "Pause");
  $("live").textContent = "Race running";
  schedule();
}
function pause() {
  S.playing = false; S.asking = false; S.waitingFor = null; clearTimeout(S.timer);
  $("play").classList.remove("on"); $("play").setAttribute("aria-label", "Play");
  $("fcallcard").classList.remove("held"); document.body.classList.remove("holding"); $("play").disabled = false;
  $("live").textContent = "Paused";
}
$("play").addEventListener("click", () => (S.playing ? pause() : play()));
$("back").addEventListener("click", () => S.summary && setLap(Math.max(S.first, S.lap - 1)));
$("fwd").addEventListener("click", () => S.summary && (unanswered() ? hold() : setLap(Math.min(S.last, S.lap + 1))));
$("slider").addEventListener("input", (e) => S.summary && setLap(+e.target.value));
$("speed").addEventListener("change", () => S.playing && schedule());
document.addEventListener("keydown", (e) => {
  if (e.repeat || e.ctrlKey || e.metaKey || e.altKey || $("setup").open || !S.summary) return;
  const on = document.activeElement, tag = on.tagName;
  if (tag === "SELECT") return;
  const key = e.key.toLowerCase();
  if (key === " " && !(tag === "BUTTON" || on.type === "radio")) { e.preventDefault(); S.playing ? pause() : S.asking || play(); }
  if (key === "b" && S.asking) $("boxed").click(); // only while the race holds: a stray key must not box the car
  if (key === "s" && S.asking) $("stayed").click();
  if (tag === "INPUT") return; // the arrows already move it
  if (key === "arrowright") $("fwd").click();
  if (key === "arrowleft") $("back").click();
});

function setLap(lap) {
  if (S.asking && lap !== S.lap) pause();
  if (lap !== S.lap) { S.tyrePicked = false; S.extra = false; S.waitingFor = null; }
  S.lap = lap;
  $("slider").value = lap; $("slider").setAttribute("aria-valuetext", `Lap ${lap} of ${S.summary.laps_total}`); $("lapnow").textContent = lap >= S.last ? S.summary.laps_total : lap;
  history.replaceState(null, "", `#${S.summary.year}/${S.summary.circuit}/${S.summary.us}/${S.summary.them}/${lap}`);
  document.querySelectorAll(".tabs a").forEach((a) => { if (a.getAttribute("href").startsWith("simulation")) a.href = `simulation.html${location.hash}`; });
  drawHistory();
  S.worker.postMessage({ lap });
  renderFieldGame();
  getDetail(lap).then((d) => { if (S.lap === lap) renderDetail(d); });
  if (lap + 1 <= S.last) getDetail(lap + 1);
  if (S.playing) schedule();
}

function getDetail(lap) {
  if (!S.details.has(lap)) S.details.set(lap, Promise.resolve(ENG.lapDetail(S.eng, lap)));
  return S.details.get(lap);
}

// ---------------------------------------------------------------- one lap
function renderDetail(x) {
  const sm = S.summary, us = sm.us, them = sm.them;
  const race = S.eng.race;
  $("flag").hidden = S.lap >= S.last || !race.neutral[race.idx.get(S.lap)];
  if (!x.ok) {
    const gone = [us, them].find((c) => outOn(race, c) <= S.lap);
    if (gone) {
      setCall("stay", "No contest", `${name(gone)} retired on lap ${outOn(race, gone)}.`, "");
    } else if (S.lap >= S.last) {
      const R = sm.result;
      setCall(R.gap < 0 ? "stay" : "plan", "Chequered flag",
        `${name(us)} finished ${R.gap < 0 ? "ahead of" : "behind"} ${name(them)} by ${Math.abs(R.gap).toFixed(1)}s.`, "finish");
    } else {
      setCall("stay", "No call yet", "Not enough clean laps to measure pace yet.", "–");
    }
    ["pbest", "pwait", "pcycle", "ucbig", "gapbig", "kpi", "kbase", "kloss", "krejoin", "kd", "kpass", "kpass10", "kfollow"].forEach((id) => ($(id).textContent = "–"));
    $("ucsub").textContent = $("gapsub").textContent = "\u00a0"; meter(null, "");
    $("options").innerHTML = ""; $("rivalplot").innerHTML = ""; $("rivalhint").textContent = "\u00a0";
    $("carus").innerHTML = $("carthem").innerHTML = $("explain").innerHTML = "";
    renderField(S.lap >= S.last ? ENG.fieldTable(race, race.laps_total, us, them) : x.field, null);
    return;
  }
  const d = x.decision;
  const best = d.options.reduce((a, b) => (b.p_flag > a.p_flag ? b : a));
  const pick = d.options.find((o) => o.label === d.why) || best;
  const wait = d.options.find((o) => o.box_lap == null);
  const boxNow = d.options.find((o) => o.box_lap === d.lap + 1);
  const kind = d.call.startsWith("BOX") ? "box" : d.call.startsWith("PLAN") ? "plan" : "stay";
  setCall(kind, sentence(d.call), reason(d, pick), { CYCLE: "both still to stop", THEY_STOPPED: "they have stopped", WE_STOPPED: "we have stopped", NO_CYCLE: "no stops left" }[d.phase] || "");
  $("pbest").textContent = pct(pick.p_flag);
  $("pwait").textContent = wait ? pct(wait.p_flag) : "–";
  $("pcycle").textContent = pct(pick.p_cycle);

  // gap card
  $("gapbig").textContent = sec(d.gap);
  $("gapbig").style.color = d.gap > 0 ? "#ff9cc5" : "#5fe3cd";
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
  $("ucbig").style.fontSize = $("ucbig").textContent.length > 6 ? "24px" : "";
  $("kd").textContent = `${d.d_us.toFixed(2)}s/lap`;
  $("kpass").textContent = `${pct(x.circuit.pass_equal)} a lap`;
  $("kpass10").textContent = `${pct(x.circuit.pass_10_fresher)} a lap`;
  $("kfollow").textContent = d.followed ? `${d.followed}` : "0";

  renderCar($("carus"), d.us, "Us", x.norms, d.d_us);
  renderCar($("carthem"), d.them, "Rival", x.norms, d.d_them);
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
        <div>${c.compound === "?" ? "New set (compound not yet shown)" : `${esc(sentence(c.compound))}, ${c.age} laps`}</div>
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
    const extra = [o.traffic_car ? `traffic: ${o.traffic_car}, −${o.traffic.toFixed(1)}s` : "", o.note].filter(Boolean).join(", ");
    return `<div class="opt ${o === pick ? "pick" : ""}" data-tip="${esc(o.label)}|${pct(o.p_flag)}|${pct(o.p_cycle)}|${esc(extra || "clear")}">
      <div class="name">${esc(o.label)}${extra ? `<small>${esc(extra)}</small>` : ""}</div>
      <div class="bars"><div class="b" style="--c:${color};width:${o.p_flag * 100}%"></div>
        <div class="b thin" style="--c:${color};width:${o.p_cycle * 100}%"></div></div>
      <div class="v">${pct(o.p_flag)}</div></div>`;
  }).join("");
  document.querySelectorAll(".opt").forEach((el) => {
    const [n, a, b, t] = el.dataset.tip.split("|");
    tipOn(el, () => `<b>${n}</b><div class="row"><span>Ahead at the flag</span><span>${a}</span></div>
      <div class="row"><span>Ahead after the pit cycle</span><span>${b}</span></div><div class="row"><span>Rejoin</span><span>${t}</span></div>`);
  });
}

function renderField(rows, trafficCar) {
  $("field").querySelector("tbody").innerHTML = (rows || []).map((r) => {
    const cls = r.us ? "us" : r.them ? "them" : r.car === trafficCar ? "traffic" : "";
    const intv = r.pos === 1 ? "Leads" : r.laps_down ? `+${r.laps_down} lap${r.laps_down > 1 ? "s" : ""}` : `+${r.interval.toFixed(1)}`;
    const L = tyreLetter(r.compound);
    return `<tr class="${cls}"><td>${r.pos}</td><td><b>${esc(r.car)}</b>${r.us ? '<span class="sr"> our car</span>' : r.them ? '<span class="sr"> rival</span>' : ""}${r.pit ? '<span class="tag">pit</span>' : ""}</td>
      <td>${intv}</td><td><div class="tyrecell"><span class="tyre sm ${L}">${L}</span>${r.age}</div></td></tr>`;
  }).join("");
}

// ---------------------------------------------------------------- the whole field
function startField(lap) {
  if (S.worker) S.worker.terminate();
  S.fieldError = "";
  const w = S.worker = new Worker("field-worker.js");
  w.onmessage = (e) => {
    if (S.worker !== w) return; // from a race that has since changed
    if (e.data.error) S.fieldError = e.data.error;
    else S.field.set(e.data.lap, e.data.d);
    if (e.data.error || e.data.lap === S.lap) renderFieldGame();
    else if (e.data.lap < S.lap) { drawFinish(); drawStrip(); }
    resume();
  };
  S.worker.onerror = (e) => { S.fieldError = e.message || "the worker did not start"; renderFieldGame(); resume(); };
  const { year, circuit, laps_total, laps, cars, form, neutral, line, y, age, compound, pit_in, pit_out } = S.eng.race;
  S.worker.postMessage({ race: { year, circuit, laps_total, laps, cars, form, neutral, line, y, age, compound, pit_in, pit_out },
    params: INDEX.params, gh: INDEX.gh, us: S.summary.us, lap,
    laps: S.summary.rows.map((r) => r.lap).filter((l) => !S.field.has(l)) });
}
$("limit").addEventListener("change", () => {
  if (!S.summary) return;
  if (S.asking && !unanswered()) pause(); // the new limit answers it
  renderFieldGame();
});

function setBoard(kind, word, head, why) {
  const c = $("fcallcard");
  c.classList.remove("box", "close", "stay", "wait"); c.classList.add(kind);
  $("fcallword").textContent = word; $("fhead").textContent = head; $("fcallwhy").textContent = why;
}

const place = (x) => `P${x.toFixed(1)}`;
const comeOut = (r) => (r.queue.length ? `${r.queue[0][1].toFixed(1)}s behind ${name(r.queue[0][0])}` : "in clear air");
// When the winner takes the flag; a car whose last lap ended before that didn't finish. Returns its last lap, or Infinity.
function outOn(race, car) {
  const T = race.laps_total, last = race.lastLap(car, T), win = race.order(T)[0];
  return !last || race.at("line", last, car) < race.at("line", T, win) ? last || 0 : Infinity;
}
const nextBest = (d) => (d.laps.length > 1 ? d.laps[1 + d.finish.slice(1).indexOf(Math.min(...d.finish.slice(1)))] : null);

function renderFieldGame() {
  const sm = S.summary, { us, them, dry } = sm, race = S.eng.race, d = dry ? S.field.get(S.lap) : null, row = sm.rows.find((r) => r.lap === S.lap);
  drawFinish(); drawStrip();
  const over = S.lap >= S.last, at = over ? race.laps_total : S.lap, pos = position(S.lap), mine = !!S.log;
  const [comp, age] = race.has(us, at) ? race.tyre(us, at) : pos ? race.tyre(us, S.lap) : ["?", 0];
  $("fpos").textContent = over ? `L${race.laps_total}` : pos ? `P${pos}` : "–";
  $("ftyre").innerHTML = !pos ? "–" : comp === "?" ? "Pit" : `<span class="tyre ${tyreLetter(comp)}">${tyreLetter(comp)}</span>${age}`;
  const working = dry && !over && !!pos && !S.field.has(S.lap) && !S.fieldError, inPits = !over && !!pos && stopsOn(S.lap);
  const canBox = !!(d && d.laps.length), booked = mine && !over && !!pos && stopsOn(S.lap + 1);
  const choose = mine && !over && !!pos && !inPits && (working || canBox || S.extra || booked);
  $("ask").hidden = !choose; $("after").hidden = !over; $("road").hidden = over || (!d && !working && !(pos && !dry));
  $("moreask").hidden = !mine || over || !d || canBox || inPits || S.extra || booked;
  $("cardstay").hidden = S.extra; $("boxfacts").hidden = $("boxfacts2").hidden = !canBox && !working;
  renderNote();
  if (over) return renderFlag();
  $("boxedtext").textContent = $("qboxtext").textContent = `Box on lap ${S.lap + 1}`;
  $("stayedtext").textContent = booked ? "Cancel the stop, stay out" : "Stay out";
  if (choose && !S.tyrePicked) {
    const k = S.log.done.find((q) => q.lap === S.lap + 1 && q.compound);
    document.querySelector(`#tyre input[value="${k ? k.compound : DRIVE.pickTyre(race, us, S.lap, PARAMS)}"]`).checked = true;
  }
  tyreNote();
  const k = lastDone(), just = k && k.compound && S.lap > k.lap && S.lap - k.lap < NOTE_LAPS;
  const pits = () => setBoard("stay", "IN PITS", k && k.lap === S.lap ? `${sentence(tyreName(k.compound))} going on` : `${name(us)} is in the pits`, k && k.hoped && k.lap === S.lap ? `We should come out ${k.hoped}.` : "Out again next lap.");
  const back = () => [`Out in P${pos}, ${roadAhead()}`, k.hoped ? `We expected to come out ${k.hoped}.` : "The stop is done."];
  if (!d) {
    ["fbox", "fwait", "boxout", "staynext", "askon"].forEach((id) => ($(id).textContent = "–"));
    $("fnash").textContent = $("roadsay").textContent = "\u00a0"; $("roadplot").innerHTML = "";
    $("frivals").querySelector("tbody").innerHTML = "";
    pick(null, false);
    const out = outOn(race, us);
    if (!pos && out <= S.lap) setBoard("wait", "OUT", `${name(us)} retired on lap ${out}`, "Choose another car, or watch the rest.");
    else if (!pos) setBoard("wait", "–", `${name(us)} is a lap or more down`, "The leaders are finishing the race.");
    else if (!dry) { setBoard("wait", "WET", "It rained in this race", "Pitwall learned from dry races, so it makes no calls here. You can still watch."); drawRoad({}); }
    else if (S.fieldError) setBoard("wait", "–", "The call isn't available", S.fieldError);
    else if (!working) setBoard("wait", "–", "No call yet", "We need a few clean laps to know how fast everyone is.");
    else if (inPits) pits();
    else if (just) setBoard("wait", "…", ...back());
    else setBoard("wait", "…", "Working out the call", "Playing out every car's next stop.");
    return;
  }
  const [word, why] = theCall(d), box = word.startsWith("BOX"), gain = d.stay_finish - d.finish[0], best = nextBest(d);
  const close = best != null && Math.abs(gain) < CLOSE, kept = quiet(S.lap);
  const either = `P${Math.round(d.finish[0])}`;
  if (inPits) pits();
  else if (booked) setBoard("box", "BOX", `We box at the end of lap ${S.lap + 1}`, "Go forward a lap to make the stop, or cancel it.");
  else if (canBox && !box && just && S.lap === k.lap + 1) setBoard("stay", "STAY OUT", ...back());
  else if (!canBox) setBoard("stay", "TO FLAG", ...(just ? back() : ["Pitwall plans no more stops", noStops(d)]));
  else if (box && kept) setBoard("stay", "STAY OUT", "Staying out, as you chose", close ? "It was close, and still is." : `Boxing still looks ${gain.toFixed(1)} places better.`);
  else if (box && close) setBoard("close", "YOUR CALL", "Too close to call", `Box or wait, we finish around ${either}.`);
  else if (box) setBoard("box", "BOX", best == null ? "Last chance to make the stop" : `Boxing now is worth ${gain.toFixed(1)} places`,
    S.asking ? "The race is holding. What do you want to do?" : mine ? "What do you want to do?" : "What Pitwall would have done.");
  else setBoard("stay", "STAY OUT", best && why.startsWith("best lap") ? `Lap ${best} looks best for the stop` : d.age < 3 ? "The tyres are new" : "Too many cars would jump us",
    best && why.startsWith("best lap") ? (gain <= -CLOSE ? `Boxing now would cost about ${(-gain).toFixed(1)} places.` : "There's little in it, so waiting keeps the options open.") : `${why[0].toUpperCase()}${why.slice(1)}.`);
  if (canBox) {
    $("fbox").textContent = place(d.finish[0]);
    $("fwait").textContent = best == null ? "–" : place(d.stay_finish);
    $("boxout").textContent = d.rejoin ? sentence1(comeOut(d.rejoin)) : "–";
    $("staynext").textContent = best == null ? "None left" : `Lap ${best}`;
    // one answer to "when next": the best lap when the call is to wait, the next question when it is to box
    const again = (kept ? Math.max(...S.log.done.filter((q) => q.against && S.lap < q.askAt).map((q) => q.askAt)) : askAgain(d)) + 1;
    $("askon").textContent = `Before lap ${again}`;
    $("askagain").hidden = !mine || !box || again > S.last;
    $("staybest").hidden = mine && box && again <= S.last;
  }
  pick(!canBox || booked || kept || (box && close) ? null : box, booked);
  const same = row && row.call && row.call.startsWith("BOX") === box;
  $("fnash").textContent = !canBox ? "" : (same ? `Same answer as against ${name(them)} alone.` : `Against ${name(them)} alone the answer is different: ${row && row.call ? row.call.toLowerCase() : "no call"}.`)
    + ` If every rival planned perfectly: ${d.nash.call.toLowerCase()}.`;
  $("roadsay").textContent = d.rejoin ? roadWords(d) : "\u00a0";
  drawRoad(d);
  const jump = new Map(d.rejoin ? d.rejoin.jumpers : []);
  $("frivals").querySelector("tbody").innerHTML = d.rivals.length ? d.rivals.map(([c, boxes, beat]) => {
    const j = jump.get(c);
    return `<tr class="${c === them ? "them" : ""} ${j > 0.5 ? "high" : ""}"><td><b>${esc(name(c))}</b></td><td>${boxes ? pct(boxes) : "–"}</td>
      <td>${j == null ? "–" : pct(j)}</td><td>${pct(beat)}</td></tr>`;
  }).join("") : `<tr><td colspan="4">No car is close enough to change where ${esc(name(us))} finishes.</td></tr>`;
  if (S.playing && unanswered()) hold();
}

const sentence1 = (s) => s[0].toUpperCase() + s.slice(1);
function roadAhead() {
  const race = S.eng.race, us = S.summary.us, order = race.order(S.lap), i = order.indexOf(us);
  return i ? `${(race.at("line", S.lap, us) - race.at("line", S.lap, order[i - 1])).toFixed(1)}s behind ${name(order[i - 1])}` : "leading";
}
function noStops(d) {
  const { year, circuit, us } = S.summary;
  if (year === 2025 && circuit === "Monte Carlo" && S.eng.race.compoundsUsed(us, S.lap) && DRIVE.realStops(S.eng.race, us).filter((l) => l <= S.lap).length < 2)
    return "But this race had its own rule: every car had to stop twice. Pitwall doesn't know that rule, so make another stop.";
  const owe = d.rivals.filter(([, boxes]) => boxes > 0).map(([c]) => name(c));
  return owe.length ? `${owe.slice(0, 2).join(" and ")}${owe.length > 2 ? ` and ${owe.length - 2} more` : ""} still ${owe.length > 1 ? "have" : "has"} to stop.` : "Places now change only on track.";
}
// Dry races need two types of tyre: say so before the stop, not after the flag
function tyreNote() {
  const used = S.eng.race.compoundsUsed(S.summary.us, S.lap), on = document.querySelector("#tyre input:checked");
  $("tyrenote").hidden = !on || used.size !== 1 || !used.has(on.value);
  if (on) $("tyrenote").textContent = `Only ${tyreName(on.value)} so far: we'd need yet another stop for a second type.`;
}

// Mark the choice Pitwall would make: true = box, false = stay out, null = neither yet
function pick(box, booked) {
  $("cardbox").classList.toggle("pick", box === true); $("cardbox").classList.toggle("booked", booked);
  $("cardstay").classList.toggle("pick", box === false);
  $("ask").classList.toggle("boxfirst", box !== false);
  // staying out needs a press only when it goes against the call: otherwise the race just carries on
  const press = unanswered() || booked;
  $("boxed").disabled = booked;
  if (booked) $("boxedtext").textContent = `Stop booked for lap ${S.lap + 1}`;
  $("stayed").hidden = !press; $("staythen").hidden = press;
}

function roadWords(d) {
  const r = d.rejoin, n = Math.round(r.jumped_by);
  return `${n ? `About ${plural(n, "car")} would jump us` : "Nobody should jump us"}, and traffic would cost about ${r.cost.toFixed(1)}s.`;
}

// What just happened, and how to take it back
function renderNote() {
  const { us, dry } = S.summary, L = S.log, race = S.eng.race, k = lastDone(), over = S.lap >= S.last, pos = position(S.lap);
  const fresh = k && S.lap - k.lap < NOTE_LAPS && !over, out = outOn(S.real, us);
  let text = "";
  if (!L) text = !dry || over ? "" : `Watching ${name(us)}'s real race.`;
  else if (fresh && k.compound) text = `You boxed on lap ${k.lap} for ${tyreName(k.compound)}, from P${k.was}.`;
  else if (fresh) text = `You stayed out on lap ${k.lap}. ${pos === k.was ? `Still P${pos}.` : `We were P${k.was}, now P${pos}.`}`;
  else if (over || S.asking) text = "";
  else if (simulated() && out <= S.lap) text = `The real ${name(us)} retired on lap ${out}. From there on, our race is only simulated.`;
  else if (simulated() && race.age[us][race.idx.get(S.lap)] > ENG.liveNorm(race, PARAMS, race.at("compound", S.lap, us), S.lap))
    text = "These tyres are older than anyone normally runs here, so our pace is a guess.";
  else if (!L.done.length && pos && !stopsOn(S.lap + 1)) text = `${S.playing ? "The" : "Press play. The"} race holds when Pitwall wants a stop, and you choose.`;
  $("notetext").textContent = text;
  $("undo").hidden = !k || (!fresh && !over);
  if (k) $("undo").textContent = over ? `Undo our last call, lap ${k.lap}` : "Undo";
}
const simulated = () => S.simFrom != null && S.simFrom <= S.lap;

function renderFlag() {
  const { us } = S.summary, race = S.eng.race, T = race.laps_total, stops = (r) => {
    const l = DRIVE.realStops(r, us);
    return l.length ? `stopping on lap${l.length > 1 ? "s" : ""} ${l.join(" and ")}` : "without stopping";
  };
  $("fnash").textContent = "\u00a0"; $("frivals").querySelector("tbody").innerHTML = "";
  const out = outOn(race, us), realOut = outOn(S.real, us);
  if (out < T) { setBoard("wait", "OUT", `${name(us)} didn't finish`, `Retired on lap ${out}.`); return; }
  const p = DRIVE.finishPlace(race, us), q = DRIVE.finishPlace(S.real, us), sim = simulated();
  const oneSet = sim && S.summary.dry && race.compoundsUsed(us, T).size < 2;
  const mine = `We crossed the line P${p}, ${stops(race)}.`, theirs = realOut < T ? ` The real ${name(us)} retired on lap ${realOut}.` : ` The real ${name(us)} was P${q}, ${stops(S.real)}.`;
  setBoard("stay", `P${p}`, oneSet ? "Not a legal result" : !sim ? `${name(us)} finished P${p}` : realOut < T ? "Nothing to compare with"
    : p < q ? `You beat the real race by ${plural(q - p, "place")}` : p === q ? "Same place as the real race" : `The real race went ${plural(p - q, "place")} better`,
  (oneSet ? "A dry race needs two types of tyre, and we used one. " : "") + mine + (sim ? theirs : ""));
  announce(`Race over. ${$("fhead").textContent}. ${mine}`);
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

// The road around the point where we rejoin, seen from above: everyone drives to the right.
const CAR = "M-21-3h6v-2.5h13l3 1.5 18 1.7v4.6l-18 1.7-3 1.5h-13v-2.5h-6zM-24-8h4v16h-4zM18-8.5h4v17h-4zM-16-9h9v3.5h-9zM-16 5.5h9v3.5h-9zM6-9h8v3h-8zM6 6h8v3h-8z";
function drawRoad(d) {
  const race = S.eng.race, lap = S.lap, mine = race.at("line", lap, S.summary.us), now = !d.rejoin;
  const near = race.order(lap).filter((c) => c !== S.summary.us).map((c) => [c, mine - race.at("line", lap, c)]).filter((q) => Math.abs(q[1]) <= FIELD.REACH_S);
  const ahead = now ? near.filter((q) => q[1] > 0) : d.rejoin.queue, behind = now ? near.filter((q) => q[1] <= 0).map(([c, s]) => [c, -s]) : d.rejoin.behind;
  $("roadhead").textContent = now ? "The road around us now" : "If we box now, we come out here";
  $("limitrow").hidden = now;
  if (now) $("roadsay").textContent = ahead.length || behind.length ? `${ahead.length ? `${name(ahead[ahead.length - 1][0])} is ${ahead[ahead.length - 1][1].toFixed(1)}s ahead` : "Nobody close ahead"}, ${behind.length ? `${name(behind[0][0])} is ${behind[0][1].toFixed(1)}s behind` : "nobody close behind"}.` : "Nobody within 8 seconds.";
  const box = $("roadplot"); box.innerHTML = "";
  const W = box.clientWidth || 600, H = box.clientHeight || 132, R = FIELD.REACH_S, top = 26, h = 74, mid = top + h / 2;
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${now ? "Around us now" : "If we box now"}: ${[...ahead.map(([c, s]) => `${name(c)} ${s.toFixed(1)}s ahead`), ...behind.map(([c, s]) => `${name(c)} ${s.toFixed(1)}s behind`)].join(", ") || "nobody within 8 seconds"}` }, box);
  const text = (x, y, s, attrs = {}, parent = svg) => { const t = el("text", { x, y, "text-anchor": "middle", ...attrs }, parent); t.textContent = s; return t; };
  el("rect", { x: 0, y: top, width: W, height: h, fill: "#24292b" }, svg);
  [top, top + h - 4].forEach((y) => { // kerbs
    el("rect", { x: 0, y, width: W, height: 4, fill: "#e9eeec" }, svg);
    el("line", { x1: 0, x2: W, y1: y + 2, y2: y + 2, stroke: "#c5322f", "stroke-width": 4, "stroke-dasharray": "14 14" }, svg);
  });
  const X = (s) => W / 2 + s / R * (W / 2 - 40);
  [-6, -4, -2, 2, 4, 6].forEach((s) => {
    el("line", { x1: X(s), x2: X(s), y1: top + 4, y2: top + h - 4, stroke: "rgba(233,245,243,.12)" }, svg);
    if (W > 560 || Math.abs(s) === 4) text(X(s), H - 8, `${Math.abs(s)}s ${s > 0 ? "ahead" : "behind"}`);
  });
  text(W / 2, H - 8, "us", { class: "code" });
  const tyres = new Map(ENG.fieldTable(S.eng.race, S.lap, S.eng.us, S.eng.them).map((r) => [r.car, r]));
  const placed = [];
  const car = (c, s) => {
    const x = X(s), us = c === S.summary.us, info = tyres.get(c);
    // cars too close to draw nose to tail go side by side; the name sits above or below its car
    const row = us ? 0 : [0, -20, 20].find((o) => !placed.some((p) => Math.abs(p[0] - x) < 52 && Math.abs(p[1] - o) < 18)) ?? 0;
    placed.push([x, row]);
    const g = el("g", {}, svg);
    el("path", { d: CAR, transform: `translate(${x} ${mid + row}) scale(1.15)`, fill: us ? "var(--us)" : c === S.summary.them ? "var(--them)" : "#dfe6e4", stroke: "#0b0f10", "stroke-width": 0.8 }, g);
    const up = row <= 0, labels = placed.filter((p) => p[2] === up).map((p) => p[0]);
    const y = up && labels.some((q) => Math.abs(q - x) < 48) ? top - 20 : up ? top - 7 : top + h + 13;
    placed[placed.length - 1].push(up);
    const t = el("text", { x, y, "text-anchor": "middle", class: "code" }, g); t.textContent = c;
    if (info && !us) el("circle", { cx: x + 20, cy: y - 5, r: 4, fill: tyreVar(info.compound) }, g);
    tipOn(g, () => us ? `<b>${esc(name(c))}</b>${now ? "our car" : "where we rejoin, on new tyres"}` : `<b>${esc(name(c))}</b>${Math.abs(s).toFixed(1)}s ${s > 0 ? "ahead of" : "behind"} us${now ? "" : " when we rejoin"}` +
      (info ? `<br>on ${tyreName(info.compound)}, ${plural(info.age, "lap")} old` : ""));
  };
  car(S.summary.us, 0);
  ahead.forEach(([c, s]) => car(c, s));
  behind.forEach(([c, s]) => car(c, -s));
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
    r.events.forEach((e) => log.push(`Lap ${r.lap + 1}: ${e === "SC/VSC" ? "safety car" : e}`));
    if (really.includes(r.lap + 1)) log.push(`Lap ${r.lap + 1}: the real ${sm.us} boxed here, we didn't`);
    S.moved.forEach((m) => { // rivals whose stop changed because of ours, once that lap has been raced
      if (m.to === r.lap + 1) log.push(`Lap ${m.to}: ${m.car} boxed. Our stop changed theirs: it was really lap ${m.from}`);
      else if (m.from === r.lap + 1 && m.to > m.from) log.push(`Lap ${m.from}: the real ${m.car} boxed here. In our race it stays out`);
    });
  });
  if (S.lap >= S.last) {
    const R = sm.result;
    log.push(`<span class="result">Final: ${sm.us} ${R.gap < 0 ? "ahead of" : "behind"} ${sm.them} by ${Math.abs(R.gap).toFixed(1)}s</span>`);
  }
  $("log").innerHTML = log.length ? log.reverse().map((l) => `<li class="${l.includes("result") ? "result" : ""}">${l.startsWith("<") ? l : esc(l)}</li>`).join("")
    : "<li>No stops yet.</li>";
}

// The race so far, on the same scale as the lap slider over it: what Pitwall called each lap, then each
// car's sets of tyres with its stops. When our race differs from the real one, the real one gets a row too.
function drawStrip() {
  const sm = S.summary, race = S.eng.race, box = $("timeline"), differs = simulated();
  const top = sm.dry ? 1 : 0; // no calls in the wet
  const rows = [...(top ? [["Calls"]] : []), [name(sm.us), race, sm.us], ...(differs ? [["Real life", S.real, sm.us]] : []), [name(sm.them), race, sm.them]];
  const rh = innerWidth < 620 ? 12 : 18, H = rows.length * rh;
  $("stripnames").innerHTML = rows.map(([n]) => `<span>${esc(n)}</span>`).join("");
  $("strip").style.height = `${H}px`;
  const W = box.clientWidth || 600, X = (lap) => 2 + (lap - S.first) / (S.last - S.first) * (W - 4), step = X(3) - X(2);
  box.innerHTML = "";
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, preserveAspectRatio: "none" }, box);
  rows.forEach((_, i) => el("rect", { x: 0, y: i * rh + 2, width: W, height: rh - 4, fill: "rgba(233,245,243,.08)" }, svg));
  sm.rows.filter((r) => r.lap <= S.lap && r.neutral).forEach((r) =>
    el("rect", { x: Math.max(0, X(r.lap) - step), y: 0, width: Math.min(step, X(r.lap)), height: H, fill: "var(--caution)", opacity: .4 }, svg));
  if (sm.dry) sm.rows.filter((r) => r.lap <= S.lap).forEach((r) => {
    const d = S.field.get(r.lap);
    if (!d) return;
    const go = theCall(d)[0].startsWith("BOX");
    el("rect", { x: Math.max(0, X(r.lap) - step), y: go ? 1 : rh / 2 - 1, width: Math.max(1, step - 1), height: go ? rh - 2 : 2, fill: go ? "var(--box)" : "var(--ink-3)" }, svg);
  });
  rows.slice(top).forEach(([, r, c], i) => {
    const y = (i + top) * rh + 3, end = Math.min(S.lap, r.lastLap(c, S.lap) || 0);
    let from = S.first - 1;
    [...r.stopLaps(c, end).filter((l) => l < end), end].forEach((to) => {
      const x0 = Math.max(0, X(from)), x1 = X(to), comp = r.at("compound", Math.max(from + 1, 1), c);
      if (x1 - x0 < 1) { from = to; return; }
      el("rect", { x: x0 + (from >= S.first ? 1.5 : 0), y, width: Math.max(1, x1 - x0 - 1.5), height: rh - 6, fill: tyreVar(comp) }, svg);
      if (rh > 12 && from >= S.first && x1 - x0 > 30) { const t = el("text", { x: x0 + 5, y: y + 10 }, svg); t.textContent = from; }
      from = to;
    });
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
    el("circle", { cx: X(lx), cy: Y(ly), r: 4, fill: s.color, stroke: "#0b1012", "stroke-width": 2 }, svg);
  });
  el("line", { x1: X(o.now), x2: X(o.now), y1: m.t, y2: H - m.b, stroke: "rgba(255,255,255,0.55)", "stroke-width": 1 }, svg);
  // hover: crosshair + tooltip
  const cross = el("line", { y1: m.t, y2: H - m.b, stroke: "rgba(255,255,255,0.5)", "stroke-width": 1, visibility: "hidden" }, svg);
  const dots = o.series.map((s) => el("circle", { r: 4, fill: s.color, stroke: "#0b1012", "stroke-width": 2, visibility: "hidden" }, svg));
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
    t.textContent = right ? "undercut works from here on" : "undercut works from here";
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
  $("morebtn").textContent = on ? "Hide the working" : "Show the working";
  saved.set("more", on ? "1" : "");
}
$("morebtn").addEventListener("click", () => { showMore($("more").hidden); if (S.summary) setLap(S.lap); }); // charts measure themselves
showMore(saved.get("more") === "1");
addEventListener("resize", () => { clearTimeout(rs); rs = setTimeout(() => S.summary && setLap(S.lap), 150); });
init().catch((e) => { $("loading").hidden = true; setBoard("wait", "–", "The race didn't load", `Reload the page to try again. (${e.message || e})`); });

