// The Track tab: draws the race that simcore.js works out, second by second.
// The map, the pit-lane close-up and the timeline are canvases drawn every frame. The running order
// and the lists are ordinary HTML, refreshed five times a second.
// "Box this lap" hands our stops to drive.js, which writes the race our car would have had. The real
// car then stays on the map as an outline.
"use strict";

const ENG = window.Pitwall, DRIVE = window.PitwallDrive, SIM = window.PitwallSim;
const $ = (id) => document.getElementById(id);
const css = getComputedStyle(document.documentElement);
const C = Object.fromEntries(["ink", "ink-2", "ink-3", "base", "box", "us", "them", "caution", "soft", "medium", "hard", "inter", "wet"].map((k) => [k, css.getPropertyValue("--" + k).trim()]));
const FONT = getComputedStyle(document.body).fontFamily;
const NAMES = { ALB: "Albon", ALO: "Alonso", ANT: "Antonelli", BEA: "Bearman", BOR: "Bortoleto", BOT: "Bottas", COL: "Colapinto",
  DEV: "de Vries", DOO: "Doohan", GAS: "Gasly", HAD: "Hadjar", HAM: "Hamilton", HUL: "Hülkenberg", LAW: "Lawson", LEC: "Leclerc",
  LIN: "Lindblad", MAG: "Magnussen", NOR: "Norris", OCO: "Ocon", PER: "Pérez", PIA: "Piastri", RIC: "Ricciardo", RUS: "Russell",
  SAI: "Sainz", SAR: "Sargeant", STR: "Stroll", TSU: "Tsunoda", VER: "Verstappen", ZHO: "Zhou" };
const name = (c) => NAMES[c] || c;
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const tyreVar = (c) => ({ SOFT: C.soft, MEDIUM: C.medium, HARD: C.hard, INTERMEDIATE: C.inter, WET: C.wet }[c] || "#7a8685");
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const lerp = (a, b, k) => a + (b - a) * k;

let INDEX, PARAMS;
const S = {
  meta: null, race: null, sim: null, real: null, R: null,   // R is the race on screen: real, or with our own stops
  us: null, them: null, t: 0, playing: false, speed: 5, boxes: null, boxFrom: null,
  cam: "whole", order: [], ghost: null, last: 0, slowTick: 0, lap: 0,
};

async function getJSON(path) {
  const r = await fetch(path);
  if (!r.ok) throw new Error(`${path}: ${r.status}`);
  return r.json();
}

// ---------------------------------------------------------------- choosing a race
async function init() {
  INDEX = await getJSON("data/index.json");
  PARAMS = new ENG.Params(INDEX.params, INDEX.gh);
  $("year").innerHTML = [...new Set(INDEX.races.map((r) => r.year))].sort((a, b) => b - a).map((y) => `<option>${y}</option>`).join("");
  await fromHash();
  $("year").addEventListener("change", () => { fillCircuits(); pick(); });
  $("circuit").addEventListener("change", pick);
  $("us").addEventListener("change", () => setUs($("us").value));
  window.addEventListener("hashchange", fromHash);
  requestAnimationFrame(frame);
}
function readHash() {
  let h = [];
  try { h = decodeURIComponent(location.hash.slice(1)).split("/"); } catch { /* a broken link: use the default */ }
  const meta = INDEX.races.find((r) => r.year === +h[0] && r.circuit === h[1]);
  return meta ? { meta, us: h[2], them: h[3], lap: +h[4] || null } : { meta: INDEX.races.find((r) => r.year === 2025 && r.circuit === "Las Vegas") || INDEX.races[0], us: "PIA", them: "LEC", lap: null };
}
async function fromHash() {
  const w = readHash();
  $("year").value = w.meta.year; fillCircuits(w.meta.circuit);
  await load(w.meta, w.us, w.them, w.lap);
}
function fillCircuits(pickName) {
  const list = INDEX.races.filter((r) => r.year === +$("year").value), old = pickName || $("circuit").value;
  $("circuit").innerHTML = list.map((r) => `<option value="${esc(r.circuit)}">${esc(r.circuit)}${r.dry ? "" : " (wet)"}</option>`).join("");
  if (list.some((r) => r.circuit === old)) $("circuit").value = old;
}
const pick = () => load(INDEX.races.find((r) => r.year === +$("year").value && r.circuit === $("circuit").value), S.us, S.them, null);

let loading = 0;
async function load(meta, us, them, lap) {
  const mine = ++loading;
  $("loading").hidden = false; $("loading").textContent = "Loading the race";
  try {
    const [data, sim] = await Promise.all([getJSON(`data/races/${meta.file}`), getJSON(`data/sim/${meta.file}`)]);
    if (mine !== loading) return;
    S.meta = meta; S.race = new ENG.Race(SIM.trim(data)); S.sim = sim; S.real = S.R = new SIM.Replay(S.race, sim);
    S.sim.track = S.real.track;
    S.boxes = null; S.lap = 0; S.tyrePicked = false; labels.clear();
    const cars = S.real.order(S.real.t1).map((r) => r.car);
    S.us = cars.includes(us) ? us : cars[0]; S.them = cars.includes(them) && them !== S.us ? them : cars.find((c) => c !== S.us);
    $("us").innerHTML = [...cars].sort((a, b) => name(a).localeCompare(name(b))).map((c) => `<option value="${c}">${esc(name(c))}</option>`).join("");
    $("us").value = S.us;
    $("laptotal").textContent = S.real.total;
    buildTower(); buildScene(); pickTyre();
    const at = !lap ? S.real.t0 - 2 : lap >= S.real.total ? S.real.t1 : S.real.paths[S.us].timeAt(lap) ?? S.real.lapStart(lap + 1);
    seek(isFinite(at) ? at : S.real.t0 - 2);
    $("loading").hidden = true;
    if (!matchMedia("(prefers-reduced-motion: reduce)").matches) play(true);
  } catch (e) {
    if (mine === loading) { $("loading").textContent = "This race didn't load. Check your connection and reload the page."; console.error(e); }
  }
}
function setUs(car) {
  if (car === S.us || !S.real.paths[car]) return;
  if (car === S.them) S.them = S.us;
  S.us = car; $("us").value = car; S.boxes = null; S.R = S.real;
  pickTyre(); drawLine(); refresh(); setHash();
}
function setHash() {
  const lap = clamp(S.lap - 1, 1, S.real.total), at = `#${S.meta.year}/${S.meta.circuit}/${S.us}/${S.them}/${lap}`;
  history.replaceState(null, "", at);
  document.querySelectorAll(".tabs a, .logo").forEach((a) => { a.href = a.getAttribute("href").split("#")[0] + at; });
}

// ---------------------------------------------------------------- the clock
function play(on) {
  if (on && S.t >= S.R.t1 + 5) seek(S.R.t0 - 2);
  S.playing = on; $("play").textContent = on ? "❚❚" : "▶"; $("play").setAttribute("aria-label", on ? "Pause" : "Play");
}
function setSpeed(x) {
  S.speed = x;
  document.querySelectorAll("#speed button").forEach((b) => { b.classList.toggle("on", +b.dataset.x === x); b.setAttribute("aria-pressed", +b.dataset.x === x); });
}
function seek(t) { S.t = clamp(t, S.R.t0 - 2, S.R.t1 + 8); snap = true; refresh(); }
function rate() {
  if (S.R.neutral(S.t) === "RED") return Math.max(S.speed, 120);       // nothing moves: skip ahead
  if ($("slow").checked && S.R.stops.some((v) => v.car === S.us && v.kind === "stop" && S.t > v.enter - 4 && S.t < v.exit + 5)) return Math.min(S.speed, 1);
  return S.speed;
}
let snap = true;
function frame(now) {
  const dt = Math.min(0.1, (now - S.last) / 1000); S.last = now;
  if (S.R && $("loading").hidden) {
    if (S.playing) {
      S.t += dt * rate();
      if (S.t > S.R.t1 + 8) { S.t = S.R.t1 + 8; play(false); }
    }
    if (now - S.slowTick > 200) refresh(now);
    drawMap(dt); drawPits(); drawLine(); snap = false;
  }
  requestAnimationFrame(frame);
}
$("play").addEventListener("click", () => play(!S.playing));
document.querySelectorAll("#speed button").forEach((b) => b.addEventListener("click", () => setSpeed(+b.dataset.x)));
$("seek").addEventListener("input", (e) => seek(S.R.t0 + (S.R.t1 - S.R.t0) * e.target.value / 1000));
$("next").addEventListener("click", () => {
  const v = S.R.stops.find((q) => q.kind === "stop" && q.enter - 6 > S.t + 1);
  if (v) { seek(v.enter - 6); play(true); }
});
document.addEventListener("keydown", (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey || e.target.tagName === "SELECT" || e.target.type === "radio") return;
  const onButton = e.target.tagName === "BUTTON" || e.target.type === "checkbox";
  if (e.key === " " && !onButton) { e.preventDefault(); play(!S.playing); }
  if (e.target.type === "range") return;
  if (e.key === "ArrowRight") seek(S.t + 10);
  if (e.key === "ArrowLeft") seek(S.t - 10);
  if (e.key === "n") $("next").click();
});

// ---------------------------------------------------------------- our own stops
const realBoxes = () => new Map(DRIVE.realStops(S.race, S.us).map((l) => [l, S.race.at("compound", l + 1, S.us)]));
const plan = () => new Map(S.boxes || realBoxes());
const nextStop = () => [...plan().keys()].sort((a, b) => a - b).find((l) => l >= boxLap());
// the lap we could still box at the end of
function boxLap() {
  const p = S.R.paths[S.us].progress(S.t), lap = Math.max(1, Math.floor(p) + 1);
  return p - Math.floor(p) > S.R.track.pit.enter - 0.02 || S.R.paths[S.us].visit(S.t) ? lap + 1 : lap;
}
function drive(boxes) {
  const keep = { car: S.us, t: S.t, path: S.R.paths[S.us] };
  S.boxes = boxes;
  const out = DRIVE.drive(S.race, S.us, boxes, PARAMS);
  S.R = out.race === S.race && S.R === S.real ? S.real : new SIM.Replay(out.race, S.sim, S.race, keep);
  S.tyrePicked = false; pickTyre(); refresh(); play(true);
}
$("boxbtn").addEventListener("click", () => { // the next stop, brought forward to this lap
  const b = plan(), next = nextStop();
  if (next != null) b.delete(next);
  b.set(boxLap(), document.querySelector("#tyre input:checked").value);
  drive(b);
});
$("staybtn").addEventListener("click", () => { const b = plan(); b.delete(nextStop()); drive(b); });
$("tyre").addEventListener("change", () => { S.tyrePicked = true; });
$("reset").addEventListener("click", () => { S.boxes = null; S.R = S.real; pickTyre(); refresh(); });
function pickTyre() {
  if (S.tyrePicked) return;
  const lap = clamp(Math.floor(S.R.paths[S.us].progress(S.t || S.R.t0)), 1, S.R.total - 1);
  let c = "HARD";
  try { c = DRIVE.pickTyre(S.R.race, S.us, lap, PARAMS); } catch { /* keep hard */ }
  const i = document.querySelector(`#tyre input[value="${c}"]`); if (i) i.checked = true;
}

// ---------------------------------------------------------------- lists beside the map
function team(car) { const c = S.sim.cars[car]; return c && c[1] ? "#" + String(c[1]).replace("#", "") : "#9aa5a4"; }
function buildTower() {
  const cars = [...S.real.codes, ...S.real.untimed];
  $("tower").style.setProperty("--n", cars.length);
  $("tower").innerHTML = cars.map((c) => `<button type="button" class="row" data-car="${esc(c)}" style="--team:${team(c)}" title="${esc(name(c))}: make this our car"><span class="p"></span><span class="c"></span><span class="n">${esc(c)}</span><span class="g"></span><span class="t"><i></i><em></em></span></button>`).join("");
  $("tower").querySelectorAll(".row").forEach((r) => {
    r.tabIndex = -1; r.addEventListener("click", () => setUs(r.dataset.car));
    r.addEventListener("keydown", (e) => { // up and down move through the order
      const step = { ArrowDown: 1, ArrowUp: -1 }[e.key]; if (!step) return;
      e.preventDefault(); const at = +r.style.getPropertyValue("--i") + step, to = [...$("tower").children].find((q) => +q.style.getPropertyValue("--i") === at);
      if (to) to.focus();
    });
  });
}
const set = (el, text) => { if (el.textContent !== text) el.textContent = text; };
function refresh(now = performance.now()) {
  if (!S.R) return;
  S.slowTick = now;
  const t = S.t, R = S.R, order = S.order = R.order(t), lap = R.lap(t);
  if (lap !== S.lap) { S.lap = lap; setHash(); pickTyre(); }
  set($("lapnow"), String(lap));
  const n = R.neutral(t), flag = $("flag");
  flag.hidden = !n && t < R.flag;
  set(flag, t >= R.flag ? "Finish" : { SC: "Safety car", VSC: "Virtual SC", RED: "Red flag" }[n] || ""); flag.classList.toggle("red", n === "RED" && t < R.flag);
  const rows = new Map([...$("tower").children].map((r) => [r.dataset.car, r]));
  const all = [...order, ...R.untimed.map((car, i) => ({ car, status: "out", pos: order.length + i + 1 }))];
  for (const r of all) {
    const el = rows.get(r.car), [p, , , g, ty] = el.children;
    el.style.setProperty("--i", r.pos - 1); el.tabIndex = r.pos === 1 ? 0 : -1;
    el.className = `row${r.car === S.us ? " us" : ""}${r.visit ? " pit" : ""}${r.status === "out" ? " out" : ""}`;
    set(p, String(r.pos));
    set(g, r.status === "out" ? "Out" : r.visit ? "In pits" : r.pos === 1 ? "Leader" : r.status === "grid" ? "" : Math.floor(order[r.pos - 2].p - r.p) > 0 ? `+${Math.floor(order[r.pos - 2].p - r.p)} lap${order[r.pos - 2].p - r.p >= 2 ? "s" : ""}` : `+${r.interval.toFixed(1)}`);
    const [c, a] = r.status === "out" ? [null, null] : R.tyre(r.car, t);
    ty.firstElementChild.style.setProperty("--tc", tyreVar(c)); set(ty.lastElementChild, a == null ? "" : String(Math.round(a)));
  }
  $("seek").value = Math.round((t - R.t0) / (R.t1 - R.t0) * 1000);
  $("seek").setAttribute("aria-valuetext", `Lap ${lap}`);
  boxNow(); stopList();
}

const NEAR_S = 2; // closer than this on the road is traffic
function lapped(car, p) { // is that car on another lap than progress p?
  const d = S.R.paths[car].progress(S.t) - p;
  return d < -0.5 ? " (a lap down)" : d > 0.5 ? " (lapping us)" : "";
}
function boxNow() {
  const R = S.R, me = S.order.find((r) => r.car === S.us), n = R.neutral(S.t), caution = n === "SC" || n === "VSC";
  const loss = caution ? PARAMS.loss(S.meta.circuit) * ENG.NEUTRAL_RATIO[n] : R.stopCost(S.t), stopping = me && me.visit && me.visit.kind === "stop" ? me.visit : null;
  const can = me && me.status === "racing" && !me.visit && boxLap() < R.total && n !== "RED";
  const g = S.ghost = can ? R.rejoin(S.us, S.t, loss) : null;
  if (g) g.loss = loss;
  const near = g || stopping;
  const gap = (who, el, q, word) => { set($(who), q ? `${name(q[0])} ${word}` : word === "ahead" ? "Nobody ahead" : "Nobody behind"); set($(el), q ? `${Math.abs(q[1]).toFixed(1)}s` : "–"); $(el).classList.toggle("tight", !!q && Math.abs(q[1]) < NEAR_S); };
  $("gaps").style.visibility = near ? "" : "hidden";
  if (near) { gap("aheadname", "aheadgap", near.ahead, "ahead"); gap("behindname", "behindgap", near.behind, "behind"); }
  set($("boxhead"), stopping ? `${name(S.us)} is in the pits` : `If ${name(S.us)} boxes now`);
  const traffic = near && near.ahead && near.ahead[1] < NEAR_S ? near.ahead[0] : null;
  set($("boxout"), stopping ? `Coming out P${stopping.to}, ${traffic ? `behind ${name(traffic)}` : "in clear air"}`
    : g ? `About P${g.place}, ${traffic ? `likely behind ${name(traffic)}${lapped(traffic, g.p)}` : "likely in clear air"}`
      : me && me.visit ? "In the pits now" : me && me.status === "finished" ? `Finished P${me.pos}` : !me || me.status === "out" ? "Out of the race"
        : n === "RED" ? "Race stopped" : S.t < R.t0 + loss ? "Too early to say" : "No time left for a stop");
  const redLater = R.sim.neutral.some(([, b, k]) => k === "RED" && b > S.t);
  $("try").hidden = !can || !S.meta.dry || redLater || S.lap < 2 || me.p < 1;
  const next = can ? nextStop() : null;
  $("staybtn").hidden = next == null; set($("staybtn"), `Skip the lap ${next} stop`);
  if (can) set($("boxbtn"), boxLap() === Math.floor(me.p) + 1 ? "Box this lap" : "Box next lap");
  $("reset").hidden = !S.boxes; $("realkey").hidden = !S.boxes; $("ghostkey").hidden = !g;
  set($("trynote"), S.boxes ? vsReal(me) : lost() ? `The data for this race has no stops or tyres for laps ${lost()}.` : !S.meta.dry ? "Trying your own stops works in dry races only."
    : can && redLater ? "This race was stopped by a red flag later on, so other plans can only be tried after it." : g && caution ? "Under a safety car this is a rougher guess." : "");
}
const lost = () => { const l = (S.sim.lost || []).map((q) => q[1]).filter((n) => !S.race.laps.includes(n)); return l.length ? `${Math.min(...l)} to ${Math.max(...l)}` : ""; };
const listed = (l) => (l.length < 2 ? l.join("") : `${l.slice(0, -1).join(", ")} and ${l[l.length - 1]}`);
function vsReal(me) {
  const laps = [...S.boxes.keys()].sort((a, b) => a - b), stops = laps.length ? `Our stops: lap${laps.length > 1 ? "s" : ""} ${listed(laps)}.` : "No stops planned.";
  if (!me || S.R === S.real) return stops;
  const path = S.real.paths[S.us], real = path.timeAt(me.p);
  if (real == null) return `${stops} The real ${name(S.us)} hadn't got this far yet.`;
  const d = (me.status === "finished" ? me.end : S.t) - real, done = (R) => R.paths[S.us].visits.filter((v) => v.kind === "stop" && v.enter <= S.t).length, k = done(S.R) - done(S.real);
  const owed = k === 0 || me.status === "finished" ? "" : k > 0 ? ` The real car has made ${k} fewer stop${k > 1 ? "s" : ""} so far.` : ` But the real car has already made ${-k} more stop${k < -1 ? "s" : ""}.`;
  return `${stops} Simulated: ${Math.abs(d) < 0.05 ? "level with" : `${Math.abs(d).toFixed(1)}s ${d < 0 ? "ahead of" : "behind"}`} the real ${name(S.us)}.${owed}`;
}

let stopKey = "";
function stopList() {
  const seen = S.R.stops.filter((v) => v.enter <= S.t && v.kind !== "through").reverse();
  const live = seen.filter((v) => v.exit > S.t);
  const key = `${S.R === S.real}|${S.us}|${seen.length}|${live.length}|${S.meta.file}|${S.boxes ? [...S.boxes.keys()] : ""}`;
  if (key !== stopKey) {
    stopKey = key;
    // where nearly every stop would come out slow, the estimate is off, not the crews: leave it out
    const guesses = S.real.stops.filter((v) => v.kind === "stop" && !v.stillKnown).map((v) => v.still), fuzzy = guesses.length > 3 && SIM.median(guesses) > 4;
    $("stops").innerHTML = seen.length ? seen.map((v) => {
      const on = v.exit > S.t, up = v.from - v.to, ahead = v.ahead && v.ahead[1] < NEAR_S ? `${v.ahead[1].toFixed(1)}s behind ${esc(name(v.ahead[0]))}` : "in clear air";
      const dot = (c) => `<i style="--tc:${tyreVar(c)}"></i>`;
      return `<button type="button" class="stop${on ? " live" : ""}${v.car === S.us ? " us" : ""}" style="--team:${team(v.car)}" data-id="${S.R.stops.indexOf(v)}" title="Watch this stop">
        <span class="c"></span><span class="who"><b>${esc(name(v.car))}</b>${dot(v.off[0])}${on ? "" : dot(v.on[0])}<small>lap ${v.lap}${v.simulated ? ", simulated" : ""}</small></span>
        <span class="s">${on ? "" : v.kind === "long" ? "long stop" : !v.stillKnown && fuzzy ? "" : `${v.stillKnown ? "" : "about "}${v.still.toFixed(1)}s`}</span>
        <span class="d">${on ? `In from P${v.from}` : v.kind === "long" ? `P${v.from} to P${v.to}` : `P${v.from} to P${v.to}, out ${ahead}${v.still > 8 ? ". Includes a penalty or repair" : ""}`}</span><span class="l">${on ? "" : `${v.lane.toFixed(1)}s in the lane`}</span></button>`;
    }).join("") : '<p class="none">Nobody has stopped yet.</p>';
    $("stops").querySelectorAll(".stop").forEach((b) => b.addEventListener("click", () => { seek(S.R.stops[+b.dataset.id].enter - 4); play(true); }));
  }
  live.forEach((v) => { // running clocks
    const b = $("stops").querySelector(`[data-id="${S.R.stops.indexOf(v)}"]`);
    if (b) { set(b.querySelector(".s"), S.t < v.halt ? "coming in" : `${Math.min(v.still, S.t - v.halt).toFixed(1)}s`); set(b.querySelector(".l"), `${(S.t - v.enter).toFixed(0)}s in the lane`); }
  });
}

// ---------------------------------------------------------------- drawing: cars
const DPR = () => Math.min(2, window.devicePixelRatio || 1);
function fit(canvas) { // canvas sized to its box; returns a context in CSS pixels
  const k = DPR(), w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * k) || canvas.height !== Math.round(h * k)) { canvas.width = Math.round(w * k); canvas.height = Math.round(h * k); }
  const g = canvas.getContext("2d"); g.setTransform(k, 0, 0, k, 0, 0); g.clearRect(0, 0, w, h);
  return [g, w, h];
}
// A car from above, nose to the right, 56 long: tyres, floor, body, wings, halo
const BODY = new Path2D("M28 -1.6 L14 -3 L8 -3.6 L4 -7 L-10 -7.4 L-17 -4.4 L-25 -3.4 L-25 3.4 L-17 4.4 L-10 7.4 L4 7 L8 3.6 L14 3 L28 1.6Z");
const FLOOR = new Path2D("M6 -8.6 L-15 -8.6 L-19 -6 L-19 6 L-15 8.6 L6 8.6 L10 4 L10 -4Z");
const WINGS = new Path2D("M23 -10 L27.5 -9 L28.5 0 L27.5 9 L23 10Z M-28 -8.5 H-22 V8.5 H-28Z");
const TYRES = new Path2D("M12 -11 h8.5 v4.4 h-8.5z M12 6.6 h8.5 v4.4 h-8.5z M-21.5 -11.4 h9.5 v5.2 h-9.5z M-21.5 6.2 h9.5 v5.2 h-9.5z");
function drawCar(g, x, y, angle, len, colour, o = {}) {
  g.save(); g.translate(x, y); g.rotate(angle); const k = len / 56; g.scale(k, k);
  if (o.outline) {
    g.strokeStyle = o.outline; g.lineWidth = 1.8 / k; if (o.dash) g.setLineDash([4 / k, 3 / k]);
    g.beginPath(); g.roundRect(-31, -13, 62, 26, 7); g.stroke();
    if (o.fill) { g.fillStyle = o.fill; g.fill(); }
    g.restore(); return;
  }
  if (o.halo) { g.fillStyle = o.halo; g.beginPath(); g.ellipse(0, 0, 41, 25, 0, 0, 7); g.fill(); }
  g.fillStyle = "rgba(0,0,0,.45)"; g.translate(1.5, 2.5); g.fill(FLOOR); g.fill(TYRES); g.translate(-1.5, -2.5);
  g.fillStyle = "#0a0c0d"; g.fill(TYRES); g.fillStyle = "#20272a"; g.fill(FLOOR);
  g.fillStyle = colour; g.fill(WINGS); g.fill(BODY);
  g.strokeStyle = "rgba(0,0,0,.55)"; g.lineWidth = 0.8; g.stroke(BODY);
  g.fillStyle = "rgba(255,255,255,.28)"; g.fillRect(-20, -1, 40, 2);
  g.fillStyle = "#0a0c0d"; g.beginPath(); g.ellipse(1, 0, 4.6, 2.8, 0, 0, 7); g.fill();
  if (o.tyre) { g.strokeStyle = o.tyre; g.lineWidth = 1.5; g.stroke(TYRES); }
  g.restore();
}
function tag(g, x, y, car, o = {}) { // the driver's code on a dark plate with the team's colour
  g.font = `600 ${o.size || 12}px ${FONT}`; g.textAlign = "left"; g.textBaseline = "middle";
  const w = g.measureText(car).width + 14, h = (o.size || 12) + 6;
  g.fillStyle = o.bg || "rgba(8,12,13,.86)"; g.beginPath(); g.roundRect(x - w / 2, y - h / 2, w, h, 2); g.fill();
  g.fillStyle = o.bar || team(car); g.fillRect(x - w / 2, y - h / 2, 3, h);
  g.fillStyle = o.ink || C.ink; g.fillText(car, x - w / 2 + 8, y + 1);
}

// ---------------------------------------------------------------- drawing: the map
let scene = null;
function buildScene() {
  const T = S.real.track, n = T.n;
  // turn the circuit so that it fills a wide box best
  let best = null;
  const { clientWidth: W, clientHeight: H } = $("map");
  for (let a = 0; a < 180; a += 4) {
    const c = Math.cos(a * Math.PI / 180), s = Math.sin(a * Math.PI / 180);
    let x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9;
    for (let i = 0; i < n; i += 3) { const x = T.x[i] * c - T.y[i] * s, y = -(T.x[i] * s + T.y[i] * c); x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
    const k = Math.min((W - 130) / (x1 - x0), (H - (W < 520 ? 176 : 130)) / (y1 - y0));
    if (!best || k > best.k) best = { k, c, s, cx: (x0 + x1) / 2, cy: (y0 + y1) / 2 };
  }
  scene = { ...best, W, H, at: null };
  scene.point = (p, off = 0) => { // metres on the turned map, y down; off: metres to the left of the road
    const q = T.point(p);
    return turn({ ...q, x: q.x - q.ty * off, y: q.y + q.tx * off });
  };
  scene.pit = (p, far) => { // the same in the pit lane, facing the way it goes
    const a = T.pitPoint(p - 0.0008, far), b = T.pitPoint(p + 0.0008, far), L = Math.hypot(b.x - a.x, b.y - a.y) || 1;
    return turn({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, tx: (b.x - a.x) / L, ty: (b.y - a.y) / L });
  };
  const turn = (q) => {
    const { x, y } = q;
    return { x: x * best.c - y * best.s, y: -(x * best.s + y * best.c), tx: q.tx * best.c - q.ty * best.s, ty: -(q.tx * best.s + q.ty * best.c) };
  };
  const line = (from, to) => {
    const path = new Path2D(), steps = Math.ceil((to - from) * n);
    for (let i = 0; i <= steps; i++) { const p = from + (to - from) * i / steps, q = scene.point(p); i ? path.lineTo(q.x, q.y) : path.moveTo(q.x, q.y); }
    return path;
  };
  scene.road = line(0, 1); scene.road.closePath();
  scene.kerbs = new Path2D();
  for (let i = 0; i < n; i++) if (T.v[i] < 50) { const a = scene.point(i / n), b = scene.point((i + 1) / n); scene.kerbs.moveTo(a.x, a.y); scene.kerbs.lineTo(b.x, b.y); }
  const [r0, r1] = T.pitRamps();
  scene.lane = (far) => { const path = new Path2D(); for (let i = 0; i <= 90; i++) { const q = scene.pit(1 + r0 + (r1 - r0) * i / 90, far); i ? path.lineTo(q.x, q.y) : path.moveTo(q.x, q.y); } return path; };
  scene.lanes = new Map();
}
// the pit visit a car is on, from just before the entry line to just after the exit line
const pitting = (car, t) => S.R.paths[car].visits.find((v) => t > v.enter - 2.5 && t < v.exit + 4) || null;
const labels = new Map(); // where each name sits beside its car
function drawMap(dt) {
  const canvas = $("map"), [g, W, H] = fit(canvas);
  if (!scene || Math.abs(scene.W - W) > 2 || Math.abs(scene.H - H) > 2) buildScene();
  const R = S.R, T = R.track, t = S.t, follow = S.cam === "follow", me = R.paths[S.us].progress(t), hero = scene.point(me);
  const look = scene.look || (scene.look = { x: hero.tx, y: hero.ty }), turnIn = snap ? 1 : 1 - Math.exp(-dt * 2); // look up the road, turning slowly
  look.x = lerp(look.x, hero.tx, turnIn); look.y = lerp(look.y, hero.ty, turnIn);
  const zoom = Math.max(0.62, scene.k * 2.6);
  const want = follow ? { x: hero.x + look.x * W * 0.2 / zoom, y: hero.y + look.y * H * 0.2 / zoom, k: zoom } : { x: scene.cx, y: scene.cy, k: scene.k };
  const lift = W < 520 ? 38 : 16, v = scene.at || (scene.at = { ...want }), e = snap ? 1 : 1 - Math.exp(-dt * 5);
  v.k = lerp(v.k, want.k, e); const e2 = follow && Math.abs(v.k / want.k - 1) < 0.02 ? 1 - (1 - e) ** 3 : e;
  v.x = lerp(v.x, want.x, e2); v.y = lerp(v.y, want.y, e2);
  const k = v.k, X = (q) => W / 2 + (q.x - v.x) * k, Y = (q) => H / 2 - lift + (q.y - v.y) * k;
  const road = clamp(16 * k, 11, 30), len = clamp(34 * k * 1.6, 25, 52);
  const pitOff = (road * 0.5 + clamp(road * 0.75, 11, 22)) / k;
  g.lineJoin = g.lineCap = "round";
  g.save(); g.translate(W / 2 - v.x * k, H / 2 - lift - v.y * k); g.scale(k, k);
  const stroke = (path, colour, w, dash) => { g.strokeStyle = colour; g.lineWidth = w / k; g.setLineDash(dash ? dash.map((d) => d / k) : []); g.stroke(path); };
  const lk = Math.round(pitOff * 10); if (!scene.lanes.has(lk)) { if (scene.lanes.size > 40) scene.lanes.clear(); scene.lanes.set(lk, scene.lane(pitOff)); }
  const lane = scene.lanes.get(lk);
  g.save(); g.translate(0, 7 / k); stroke(scene.road, "rgba(0,0,0,.35)", road + 10); g.restore();
  stroke(lane, R.paths[S.us].visit(t) ? C.box : "#98a4a3", road * 0.55 + 3); stroke(lane, "#33393b", road * 0.55);
  stroke(scene.road, "#cfd8d6", road + 3);
  g.lineCap = "butt"; stroke(scene.kerbs, "#f1f4f3", road + 6); stroke(scene.kerbs, "#c5322f", road + 6, [6, 6]); g.lineCap = "round"; g.setLineDash([]);
  stroke(scene.road, "#24292b", road);
  g.restore();
  const sl = scene.point(0); // the start line
  g.save(); g.translate(X(sl), Y(sl)); g.rotate(Math.atan2(sl.ty, sl.tx));
  for (let i = 0; i < 6; i++) { g.fillStyle = i % 2 ? "#0b1012" : "#fff"; g.fillRect(-3, -road / 2 + i * road / 6, 3, road / 6); g.fillStyle = i % 2 ? "#fff" : "#0b1012"; g.fillRect(0, -road / 2 + i * road / 6, 3, road / 6); }
  g.restore();
  // arrow for the direction of travel, just after the line, outside the pit lane
  const ar = scene.point(0.012, -T.pitSide * (road / 2 + 12) / k), a = Math.atan2(ar.ty, ar.tx);
  g.save(); g.translate(X(ar), Y(ar)); g.rotate(a); g.strokeStyle = C["ink-2"]; g.lineWidth = 2; g.beginPath(); g.moveTo(-9, 0); g.lineTo(9, 0); g.moveTo(4, -4.5); g.lineTo(9, 0); g.lineTo(4, 4.5); g.stroke(); g.restore();

  const cars = R.codes.filter((c) => !["out"].includes(R.status(c, t))).map((car) => {
    const p = R.paths[car].progress(t), visit = R.paths[car].visit(t);
    if (R.status(car, t) === "finished" && t > R.paths[car].end + 5) return null;
    return { car, p, visit };
  }).filter(Boolean);
  // trains: road between cars less than a second apart
  const racing = cars.filter((c) => !c.visit && R.status(c.car, t) === "racing").map((c) => ({ ...c, f: T.toClock(c.p - Math.floor(c.p)) })).sort((x, y) => x.f - y.f);
  if (t > R.t0 + 20 && !R.neutral(t)) {
    const near = new Path2D(); let last = null;
    racing.forEach((c, i) => {
      const n = racing[(i + 1) % racing.length], gap = (n.f - c.f + T.lapS) % T.lapS;
      if (n === c || gap > 1) return;
      const span = n.p - c.p - Math.floor(n.p - c.p);
      for (let j = 0; j <= 6; j++) { const q = scene.point(c.p + span * j / 6); j || last === c.car ? near.lineTo(X(q), Y(q)) : near.moveTo(X(q), Y(q)); }
      last = n.car;
    });
    g.lineCap = "round"; g.strokeStyle = C.caution; g.lineWidth = road + 9; g.stroke(near); g.strokeStyle = "#3a3520"; g.lineWidth = road - 1; g.stroke(near);
  }
  // where a stop now would put us
  let ghostTag = null;
  if (S.ghost) {
    const now = R.rejoin(S.us, t, S.ghost.loss);
    if (now) {
      const q = scene.point(now.p), x = X(q), y = Y(q);
      drawCar(g, x, y, Math.atan2(q.ty, q.tx), len, null, { outline: C.box, dash: true, fill: "rgba(255,107,26,.28)" });
      ghostTag = { x, y, nx: q.ty, ny: -q.tx };
    }
  }
  if (S.boxes && S.R !== S.real && S.real.status(S.us, t) === "racing") { // the car as it really raced
    const q = scene.point(S.real.paths[S.us].progress(t)); drawCar(g, X(q), Y(q), Math.atan2(q.ty, q.tx), len, null, { outline: C["ink-2"] });
  }
  const pos = new Map(S.order.map((r) => [r.car, r.pos]));
  cars.sort((x, y) => (x.car === S.us) - (y.car === S.us) || (pos.get(y.car) || 0) - (pos.get(x.car) || 0));
  for (const c of cars) {
    const q = pitting(c.car, t) ? scene.pit(c.p, pitOff) : scene.point(c.p);
    c.x = X(q); c.y = Y(q); c.nx = q.ty; c.ny = -q.tx; c.angle = Math.atan2(q.ty, q.tx);
    if (S.playing && !c.visit && R.status(c.car, t) === "racing") { // a short streak, longer when faster
      const b = scene.point(R.paths[c.car].progress(t - 0.7)), grad = g.createLinearGradient(X(b), Y(b), c.x, c.y);
      grad.addColorStop(0, "transparent"); grad.addColorStop(1, team(c.car)); g.strokeStyle = grad; g.lineWidth = 3; g.globalAlpha = 0.7;
      g.beginPath(); for (let j = 0; j <= 4; j++) { const s = scene.point(R.paths[c.car].progress(t - 0.7 + 0.175 * j)); j ? g.lineTo(X(s), Y(s)) : g.moveTo(X(s), Y(s)); } g.stroke(); g.globalAlpha = 1;
    }
    drawCar(g, c.x, c.y, c.angle, c.car === S.us ? len * 1.12 : len, team(c.car), { halo: c.car === S.us ? "rgba(20,201,176,.45)" : null });
  }
  // names: ours first, then where we'd rejoin, cars in the pits, and the rest by place.
  // A name keeps its side of the road while it can, and slides rather than jumps
  const placed = [], now = performance.now();
  const order = [...cars].sort((x, y) => (y.car === S.us) - (x.car === S.us) || !!y.visit - !!x.visit || (pos.get(x.car) || 99) - (pos.get(y.car) || 99));
  if (ghostTag) order.splice(1, 0, { ...ghostTag, car: "ghost", text: `P${S.ghost.place} if we box`, half: 46 });
  for (const c of order) {
    const L = labels.get(c.car) || { side: -T.pitSide, blocked: 0, alpha: 0 }, half = c.half || 21; labels.set(c.car, L);
    const spot = (s, m) => {
      const d = (road / 2 + 8 + Math.abs(c.nx) * half + Math.abs(c.ny) * 10) * m, x = c.x + c.nx * s * d, y = c.y + c.ny * s * d;
      if (x < half || x > W - half || y < 12 || y > H - 12) return null;
      if (placed.some((q) => Math.abs(q[0] - x) < q[2] + half && Math.abs(q[1] - y) < 19)) return null;
      if (cars.some((q) => q.car !== c.car && Math.abs(q.x - x) < half + 5 && Math.abs(q.y - y) < 15)) return null;
      return [x, y];
    };
    let at = spot(L.side, 1) || spot(L.side, 1.7);
    if (at) L.blocked = 0;
    else {
      L.blocked = L.blocked || now;
      if (snap || now - L.blocked > 400) { at = spot(-L.side, 1) || spot(-L.side, 1.7); if (at) { L.side = -L.side; L.blocked = 0; } }
    }
    const fresh = snap || L.dx == null || L.alpha <= 0;
    if (at) { const e3 = fresh ? 1 : 1 - Math.exp(-dt * 10); L.dx = lerp(L.dx || 0, at[0] - c.x, e3); L.dy = lerp(L.dy || 0, at[1] - c.y, e3); placed.push([at[0], at[1], half]); }
    L.alpha = snap ? +!!at : clamp(L.alpha + (at ? dt : -dt) / 0.15, 0, 1);
    if (L.alpha <= 0 || L.dx == null) continue;
    const x = c.x + L.dx, y = c.y + L.dy; g.globalAlpha = L.alpha;
    if (c.text || Math.hypot(L.dx, L.dy) > road / 2 + 44) { g.strokeStyle = c.text ? C.box : "rgba(233,245,243,.4)"; g.lineWidth = 1; g.beginPath(); g.moveTo(c.x + c.nx * L.side * road * 0.5, c.y + c.ny * L.side * road * 0.5); g.lineTo(x, y); g.stroke(); }
    tag(g, x, y, c.text || c.car, c.text ? { bg: "rgba(8,12,13,.92)", bar: C.box, ink: C.box } : c.car === S.us ? { bg: C.us, ink: "#04211d", bar: team(c.car), size: 13 } : {});
    g.globalAlpha = 1;
  }
  scene.cars = cars;
}
document.querySelectorAll(".cam button").forEach((b) => b.addEventListener("click", () => {
  S.cam = b.dataset.cam;
  document.querySelectorAll(".cam button").forEach((x) => { x.classList.toggle("on", x === b); x.setAttribute("aria-pressed", x === b); });
}));
const nearest = (e) => {
  const r = $("map").getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
  return (scene && scene.cars || []).map((c) => [Math.hypot(c.x - x, c.y - y), c]).filter((q) => q[0] < 24).sort((a, b) => a[0] - b[0]).map((q) => q[1])[0];
};
$("map").addEventListener("click", (e) => { const c = nearest(e); if (c) setUs(c.car); });
$("map").addEventListener("pointermove", (e) => {
  const c = nearest(e), tip = $("tip"); $("map").style.cursor = c ? "pointer" : "";
  tip.classList.toggle("on", !!c); if (!c) return;
  const r = S.order.find((q) => q.car === c.car), [ty, age] = S.R.tyre(c.car, S.t);
  tip.innerHTML = `<b>${esc(name(c.car))}, P${r ? r.pos : "–"}</b>${esc((S.sim.cars[c.car] || [""])[0] || "")}<br>${ty ? `${esc(ty.toLowerCase())}, ${Math.round(age)} laps old` : ""}<br>Click to make this our car`;
  tip.style.left = `${Math.min(innerWidth - 220, e.clientX + 14)}px`; tip.style.top = `${e.clientY + 14}px`;
});
$("map").addEventListener("pointerleave", () => $("tip").classList.remove("on"));

// ---------------------------------------------------------------- drawing: the pit-lane close-up
function drawPits() {
  const [g, W, H] = fit($("pits")), R = S.R, T = R.track, t = S.t, L = T.length, { enter, exit } = T.pit;
  const a = (1 - enter) * L, b = exit * L, before = Math.max(110, (a + b) * 0.2), after = Math.max(150, (a + b) * 0.3), lo = -a - before, hi = b + after;
  const X = (m) => (m - lo) / (hi - lo) * W, metres = (p) => { let f = p - Math.floor(p); if (f * L > hi) f -= 1; return f * L; };
  const roadY = 70, roadH = 34, laneY = 128, laneH = 22, boxY = laneY + laneH / 2, len = W > 700 ? 46 : 34;
  const ease = (m) => { const u = clamp((m + a + before * 0.55) / (before * 0.55), 0, 1), d = clamp((b + after * 0.42 - m) / (after * 0.42), 0, 1), k = Math.min(u, d); return k * k * (3 - 2 * k); };
  const laneAt = (m) => lerp(roadY + 6, laneY, ease(m));
  // road and lane
  g.fillStyle = "#24292b"; g.fillRect(0, roadY - roadH / 2, W, roadH);
  const lanePath = () => { g.beginPath(); for (let i = 0; i <= 60; i++) { const m = lerp(-a - before * 0.55, b + after * 0.42, i / 60); i ? g.lineTo(X(m), laneAt(m)) : g.moveTo(X(m), laneAt(m)); } };
  g.lineJoin = "round"; g.lineCap = "butt"; g.strokeStyle = R.paths[S.us].visit(t) ? C.box : "#98a4a3"; g.lineWidth = laneH + 3; lanePath(); g.stroke(); g.strokeStyle = "#33393b"; g.lineWidth = laneH; lanePath(); g.stroke();
  g.fillStyle = "#24292b"; g.fillRect(0, roadY - roadH / 2 + 2, W, roadH - 2);
  g.fillStyle = "#cfd8d6"; g.fillRect(0, roadY - roadH / 2 - 2, W, 2); g.fillRect(X(-a), roadY + roadH / 2, X(b) - X(-a), 2);
  // garages, one per team
  g.textBaseline = "middle"; g.textAlign = "center"; const gw = [];
  R.boxes.forEach((u, tm) => gw.push([X(-a + u * (a + b)), tm])); const step = gw.length > 1 ? Math.abs(gw[1][0] - gw[0][0]) : 60;
  for (const [x, tm] of gw) {
    const [, col] = Object.values(S.sim.cars).find((c) => c[0] === tm); const w = step - 5;
    g.fillStyle = "rgba(8,12,13,.75)"; g.fillRect(x - w / 2, boxY + 26, w, H - boxY - 26); g.fillStyle = "#" + col; g.fillRect(x - w / 2, boxY + 26, w, 4);
    const label = shortTeam(tm); g.font = `500 ${step < 34 ? 10 : 12}px ${FONT}`; g.fillStyle = C["ink-2"];
    if (step < 24 ? tm === (S.sim.cars[S.us] || [])[0] : g.measureText(label).width < w - 2) g.fillText(label, x, Math.min(H - 9, boxY + 41));
  }
  // start line and signs
  for (let i = 0; i < 8; i++) for (let j = 0; j < 2; j++) { g.fillStyle = (i + j) % 2 ? "#fff" : "#0b1012"; g.fillRect(X(0) - 4 + j * 4, roadY - roadH / 2 + i * roadH / 8, 4, roadH / 8); }
  g.font = `500 13px ${FONT}`; g.fillStyle = C["ink-2"]; g.textAlign = "left"; g.fillText("Pit entry", X(-a) + 4, laneY + laneH / 2 + 13); g.textAlign = "right"; g.fillText("Pit exit", X(b) - 4, laneY + laneH / 2 + 13);
  g.textAlign = "left"; g.fillStyle = C.ink; g.font = `600 15px ${FONT}`; g.fillText("Pit straight", 14, 18);
  g.textAlign = "right"; g.fillStyle = C["ink-2"]; g.font = `500 13px ${FONT}`;
  const busy = S.order.filter((r) => r.visit && r.visit.kind !== "through").length; g.fillText(busy ? `${busy} in the pits` : `Usual time in the lane here: ${R.usualLane.toFixed(1)}s`, W - 14, 18);
  // cars: road first, then the lane
  const tags = [];
  const list = S.R.codes.filter((c) => ["grid", "racing"].includes(R.status(c, t))).map((car) => ({ car, p: R.paths[car].progress(t), v: R.paths[car].visit(t) }));
  if (S.ghost) { const q = R.rejoin(S.us, t, S.ghost.loss), m = q && metres(q.p); if (q && m > lo - 40 && m < hi + 40) { drawCar(g, X(m), roadY, 0, len, null, { outline: C.box, dash: true, fill: "rgba(255,107,26,.28)" }); } }
  const waiting = new Map();
  for (const c of list.sort((x, y) => !!x.v - !!y.v || (x.car === S.us) - (y.car === S.us))) {
    let m = metres(c.p); if (c.v && c.v.lap - 1 + enter <= c.p) m = (c.p - c.v.lap) * L;
    if (m < lo - 60 || m > hi + 60) continue;
    const x = X(m); let y = pitting(c.car, t) ? laneAt(m) : roadY, still = false;
    if (c.v && c.v.kind !== "through") { // swing into the box and out again
      const near = Math.min(clamp((t - c.v.halt + 1.2) / 1.2, 0, 1), clamp((c.v.go + 1.2 - t) / 1.2, 0, 1)); y += near * near * (3 - 2 * near) * 20; still = t >= c.v.halt && t <= c.v.go;
    }
    const [comp] = R.tyre(c.car, t);
    drawCar(g, x, y, 0, len, team(c.car), { halo: c.car === S.us ? "rgba(20,201,176,.5)" : null, tyre: tyreVar(comp) });
    const opt = c.car === S.us ? { bg: C.us, ink: "#04211d", bar: team(c.car) } : {};
    if (still) { // the stop clock
      const team2 = (S.sim.cars[c.car] || [])[0], q = waiting.get(team2) || 0; waiting.set(team2, q + 1);
      const s = Math.min(c.v.still, t - c.v.halt), text = c.v.kind === "long" ? c.car : `${c.car}  ${s.toFixed(1)}`;
      g.font = `700 17px ${FONT}`; const w = g.measureText(text).width + 18, ty = laneY - 22 - q * 26;
      g.fillStyle = C.box; g.beginPath(); g.roundRect(clamp(x - w / 2, 4, W - w - 4), ty - 13, w, 26, 3); g.fill(); g.fillStyle = "#1c0a00"; g.textAlign = "center"; g.textBaseline = "middle"; g.fillText(text, clamp(x, w / 2 + 4, W - w / 2 - 4), ty + 1);
    } else tags.push([x, y, c, opt]);
  }
  const put = [];
  for (const [x, y, c, opt] of tags.reverse()) {
    const text = c.v && c.car === S.us && c.v.kind === "stop" ? `${c.car}  ${(t - c.v.enter).toFixed(1)}s in lane` : c.car, half = text === c.car ? 20 : 58;
    const ty = (c.v ? [y + 21, y - 21] : [y - 27]).find((v) => !put.some((q) => Math.abs(q[0] - x) < q[2] + half && Math.abs(q[1] - v) < 14));
    if (ty == null) continue;
    put.push([x, ty, half]); tag(g, clamp(x, half + 2, W - half - 2), ty, text, opt);
  }
}
const shortTeam = (t) => ({ "Red Bull Racing": "RBR", "Aston Martin": "AMR", "Haas F1 Team": "HAA", "Alfa Romeo": "ALF", "AlphaTauri": "ALT", "RB": "RB", "Kick Sauber": "SAU", "Racing Bulls": "RB", McLaren: "MCL", Ferrari: "FER", Mercedes: "MER", Williams: "WIL", Alpine: "ALP", Audi: "AUD", Cadillac: "CAD" }[t] || t.slice(0, 3).toUpperCase());

// ---------------------------------------------------------------- drawing: the timeline
function drawLine() {
  const [g, W, H] = fit($("line")), R = S.R, X = (t) => (t - R.t0) / (R.t1 - R.t0) * W, mid = 25;
  g.fillStyle = "rgba(233,245,243,.16)"; g.fillRect(0, mid - 3, W, 6);
  R.sim.neutral.forEach(([a, b, k]) => { g.fillStyle = k === "RED" ? "#e0302a" : C.caution; g.fillRect(X(a), mid - 3, Math.max(2, X(b) - X(a)), 6); });
  R.stops.forEach((v) => { if (v.kind !== "stop") return; const us = v.car === S.us; g.fillStyle = us ? C.us : "rgba(233,245,243,.5)"; g.fillRect(X(v.enter) - (us ? 1.5 : 0.5), us ? 8 : 14, us ? 3 : 1, us ? 28 : 22); });
  if (!R.lapMarks) { R.lapMarks = []; for (let l = 10; l < R.total; l += 10) R.lapMarks.push([l, R.lapStart(l)]); }
  g.fillStyle = C["ink-2"]; g.font = `500 12px ${FONT}`; g.textAlign = "center"; g.textBaseline = "alphabetic"; R.lapMarks.forEach(([l, t]) => g.fillText(l, X(t), 9));
  const x = clamp(X(S.t), 2, W - 2); g.fillStyle = C.ink; g.beginPath(); g.roundRect(x - 2.5, 10, 5, 30, 2); g.fill();
}

setSpeed(5);
window.addEventListener("resize", () => { scene = null; });
init().catch((e) => { $("loading").textContent = "The page didn't load. Check your connection and reload."; console.error(e); });
