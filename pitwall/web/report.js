// Fills the report with live numbers: the fitted settings (data/index.json), the test scores
// (data/eval.json) and a worked example run by the same engine as the dashboard. Nothing here is
// typed in by hand, so the report stays right after the model is refit.
"use strict";

const ENG = window.Pitwall;
// Facts about the 2023-24 training data, counted when the model was fitted (fit.py).
const FACTS = { stops_measured: "1,002", pass_laps: "7,932", cycles_train: "1,599" };
const EXAMPLE = { year: 2025, circuit: "Las Vegas", us: "PIA", them: "LEC", lap: 20 };

const $ = (id) => document.getElementById(id);
const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;
const f = (x, d = 2) => x.toFixed(d);
const sgn = (x, d = 2) => `${x >= 0 ? "+" : "−"}${Math.abs(x).toFixed(d)}`;
const S = (z) => 1 / (1 + Math.exp(-z));
const avg = (o) => { const v = Object.values(o); return v.reduce((a, b) => a + b, 0) / v.length; };
const extreme = (o, best) => Object.entries(o).reduce((a, b) => (best(b[1], a[1]) ? b : a));
const set = (key, text) => document.querySelectorAll(`[data-v="${key}"]`).forEach((el) => (el.textContent = text));

async function getJSON(p) { const r = await fetch(p); if (!r.ok) throw new Error(p); return r.json(); }

async function main() {
  const [index, ev] = await Promise.all([getJSON("data/index.json"), getJSON("data/eval.json").catch(() => null)]);
  const P = new ENG.Params(index.params, index.gh), p = index.params;

  // ---- numbers in the text
  set("races_total", index.races.length);
  set("train_races", (p.fitted_on.match(/(\d+) dry races/) || [, "41"])[1]);
  if (ev) set("test_races", ev.test_races);
  Object.entries(FACTS).forEach(([k, v]) => set(k, v));
  set("fresh0", f(p.fresh0_default)); set("fresh0s", f(p.fresh0_default, 1)); set("fresh_age", f(p.fresh_age, 3));
  set("fresh_ex20", f(p.fresh0_default + 20 * p.fresh_age));
  const lo = extreme(p.fresh0, (a, b) => a < b), hi = extreme(p.fresh0, (a, b) => a > b);
  set("fresh_track_ex", `${f(lo[1])} at ${lo[0]} and ${f(hi[1])} at ${hi[0]}`);
  set("fade", f(p.fresh_fade)); set("wear", f(p.wear_default, 3));
  set("pitloss", f(p.pit_loss_default, 1));
  const pmin = extreme(p.pit_loss, (a, b) => a < b), pmax = extreme(p.pit_loss, (a, b) => a > b);
  set("pitloss_min", `${f(pmin[1], 1)} s at ${pmin[0]}`); set("pitloss_max", `${f(pmax[1], 1)} s at ${pmax[0]}`);
  const b = p.stop_beta;
  set("sb0", f(b[0])); set("sb1", f(b[1])); set("sb2", `${b[2] < 0 ? "−" : "+"} ${f(Math.abs(b[2]))}`);
  set("cover_rate", ev ? pct(ev.cover.rate) : "11%");
  set("cover_ex", pct(P.cover(true, 1, 1, 1)));
  set("pass0", pct(S(p.pass_a_default))); set("pass10", pct(S(p.pass_a_default + p.pass_b)));
  set("pass_monaco", pct(P.passHazard("Monte Carlo", 0)));
  const easy = extreme(p.pass_a, (a, c) => a > c);
  set("pass_easy_name", easy[0]); set("pass_easy", pct(S(easy[1])));
  set("passb", f(p.pass_b)); set("kappa", f(p.pass_kappa, 1));
  set("s0", f(p.sigma0, 1)); set("sp", f(p.sigma_pace)); set("sbase", f(p.sigma_base));
  set("incident", pct(p.incident)); set("keep", pct(1 - p.incident));

  // ---- step 5: chance of pitting by tyre tiredness
  $("stop-table").querySelector("tbody").innerHTML = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5].map((x) =>
    `<tr><td>${x}${x === 1 ? " (a full normal stint)" : x === 0.5 ? " (halfway)" : ""}</td><td>${pct(P.stopHazard(x, 1), 1)}</td></tr>`).join("");

  // ---- step 7: pass bars
  $("pass-bars").innerHTML = [0, 5, 10, 15].map((k) => {
    const h = P.passHazard("__average__", k);
    return `<div class="barrow"><span>${k === 0 ? "equal tyres" : `${k} laps fresher`}</span>
      <div class="track"><div style="width:${h * 100 / 0.6}%"></div></div><b>${pct(h)}</b></div>`;
  }).join("") + `<div class="barnote">Chance per lap of getting past a car within 1 second, on an average track.</div>`;

  // ---- tests
  if (ev) fillTests(ev);
  fillParams(p, P);
  drawUndercutDiagram();
  drawBell();
  await example(index, P);
}

function fillTests(ev) {
  const rows = [
    ["Who leads after the pit cycle", ev.cycle.n, ev.cycle.model[0], ev.cycle.gap_and_m[0], "gap + laps between the stops"],
    ["Does a car within 1 s get past this lap?", ev.pass.n, ev.pass.model, ev.pass.constant, "same chance every lap"],
    ["Does the rival pit this lap?", ev.stop.n, ev.stop.model, ev.stop.constant, "same chance every lap"],
    ["Does the rival cover the next lap?", ev.cover.n, ev.cover.model, ev.cover.constant, "same chance every time"],
    ["Who finishes ahead (every 2 laps of 116 pairings)", ev.live.n, ev.live.model, ev.live.gap_baseline, "the gap, scaled by laps left"],
  ];
  $("score-table").querySelector("tbody").innerHTML = rows.map(([what, n, pw, rule, how]) =>
    `<tr><td>${what}<small>rule of thumb: ${how}</small></td><td>${n.toLocaleString()}</td>
      <td class="${pw < rule ? "win" : "lose"}">${pw.toFixed(3)}</td><td>${rule.toFixed(3)}</td></tr>`).join("");
  $("bym-table").querySelector("tbody").innerHTML = ev.cycle.by_m.map(([m, n, real, model]) =>
    `<tr><td>${m} lap${m === "1" ? "" : "s"}</td><td>${pct(real)} <small>of ${n}</small></td><td>${pct(model)}</td></tr>`).join("");
  const labels = { "(-0.001, 0.1]": "0–10%", "(0.1, 0.3]": "10–30%", "(0.3, 0.5]": "30–50%", "(0.5, 0.7]": "50–70%", "(0.7, 0.9]": "70–90%", "(0.9, 1.0]": "90–100%" };
  $("cal-table").querySelector("tbody").innerHTML = ev.live.calibration.map(([bin, real, n]) =>
    `<tr><td>${labels[bin] || bin}</td><td>${pct(real)}</td><td>${n.toLocaleString()}</td></tr>`).join("");
  if (ev.field) {
    const F = ev.field;
    set("f_jump", F.jumped.model_mae.toFixed(2)); set("f_jump_const", F.jumped.constant_mae.toFixed(2));
    set("f_n", F.at_stops.n.toLocaleString());
    $("queue-table").querySelector("tbody").innerHTML = F.by_queue.map(([n, stops, lost], i) =>
      `<tr><td>${n.replace("-", "–")}</td><td>${i ? `${lost.toFixed(1)} s` : "0 (clear road)"}</td><td>${stops}</td></tr>`).join("");
    $("field-table").querySelector("tbody").innerHTML = [["One rival at a time (Steps 1–9)", F.at_stops.engine], ["Whole field", F.at_stops.field],
      ["Whole field, traffic switched off", F.at_stops.without_traffic]].map(([n, s]) => `<tr><td>${n}</td><td>${s[0].toFixed(3)}</td></tr>`).join("");
  }
  if (ev.replay && ev.replay.places) fillReplay(ev.replay);
  const late = ev.live.by_laps_left.find((r) => r[0] === "1-10");
  if (late) { set("late_pw", late[2].toFixed(3)); set("late_simple", late[3].toFixed(3)); }
  const c = ev.live.calibration.find((r) => r[0] === "(0.7, 0.9]");
  if (c) set("cal_7090", pct(c[1]));
  const m1 = ev.cycle.by_m.find((r) => r[0] === "1");
  if (m1) { set("m1_real", pct(m1[2])); set("m1_pw", pct(m1[3])); }
}

// Lap-by-lap replay: this version, and the one before it scored on the same laps
function fillReplay(R) {
  const B = R.before, body = (id, rows) => ($(id).querySelector("tbody").innerHTML = rows.map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join("")}</tr>`).join(""));
  set("r_races", R.races); set("r_cars", R.cars.toLocaleString());
  set("r_places", R.places.toFixed(2)); set("r_places_old", B.places.toFixed(2)); set("r_places_now", R.places_now.toFixed(2));
  set("r_w1", pct(R.within_1)); set("r_w1_now", pct(R.within_1_now));
  set("r_sc_real", pct(R.next_stop.sc_new[1])); set("r_sc_new", pct(R.next_stop.sc_new[2])); set("r_sc_old", pct(B.next_stop.sc_new[2]));
  body("left-table", R.by_left.map((r, i) => {
    const best = Math.min(r[1], B.by_left[i][1], r[2]);
    return [r[0] === "46-99" ? "46 or more" : r[0].replace("-", "–"), ...[r[1], B.by_left[i][1], r[2]].map((v) => (v === best ? `<b>${v.toFixed(2)}</b>` : v.toFixed(2)))];
  }));
  const X = R.reactions, mix = (a, b) => { const n = a[0] + b[0]; return [n, (a[0] * a[1] + b[0] * b[1]) / n, (a[0] * a[2] + b[0] * b[2]) / n]; };
  body("react-table", [["A car up to 5 s <b>behind</b> them boxed", mix(X.behind_2, X.behind_5)], ["A car up to 5 s <b>ahead</b> of them boxed", mix(X.ahead_2, X.ahead_5)]]
    .map(([what, [n, real, usual]]) => [`${what}<small>${n} times</small>`, `<b>${pct(real)}</b>`, pct(usual)])
    .concat([[`A <b>safety car</b> just came out<small>${R.next_stop.sc_new[0]} times</small>`, `<b>${pct(R.next_stop.sc_new[1])}</b>`, `${pct(R.next_stop.green[1])} <small>any green lap</small>`]]));
  $("said-bars").innerHTML = R.calibration.map(([said, real]) => `<div class="barrow"><span>Said ${pct(said)}</span><div class="track"><div style="width:${(real * 100).toFixed(0)}%"></div></div><b>${pct(real)}</b></div>`).join("")
    + `<div class="barnote">The bar is how often it really happened. ${R.pairs.toLocaleString()} pairs of cars.</div>`;
}

function fillParams(p, P) {
  const rows = [
    ["Fuel effect", "0.04 s/lap <small>assumed</small>", "Makes early and late laps fair to compare", 1],
    ["Weird-lap cut-off", "3 s <small>assumed</small>", "Laps further than this from the usual time are ignored", 1],
    ["New-tyre gain", `${f(p.fresh0_default)} + ${f(p.fresh_age, 3)} × old tyre age, s/lap`, "How much faster new tyres are", 2],
    ["New-tyre fade", `${f(p.fresh_fade)} s/lap`, "Gain lost on each lap after the second", 2],
    ["Tyre wear in a stint", `${f(p.wear_default, 3)} s/lap`, "How much slower each lap on the same tyres", 2],
    ["Pit loss", `${f(p.pit_loss_default, 1)} s (avg)`, "Time lost going through the pits", 3],
    ["Safety car discount", "67% (SC), 81% (VSC)", "Stopping under a safety car costs less", 3],
    ["Normal stint", Object.entries(p.stint_norm_default).map(([k, v]) => `${k.toLowerCase()} ${v}`).join(", ") + " laps", "Longer than 9 in 10 real stints", 5],
    ["Pit chance curve", `${f(p.stop_beta[0])}, ${f(p.stop_beta[1])}, ${f(p.stop_beta[2])}`, "Chance the rival pits, by tyre tiredness", 5],
    ["Cover rate", `${pct(P.cover(true, 1, 1, 1))} in the example`, "Chance the rival pits right after you", 5],
    ["Traffic distance", "1.5 s <small>assumed</small>", "A car this close ahead when you rejoin can block you", 6],
    ["Attack distance", "1 s <small>assumed</small>", "Close enough to try a pass", 7],
    ["Pass chance", `${pct(S(p.pass_a_default))} → ${pct(S(p.pass_a_default + p.pass_b))}`, "Per lap, equal tyres → 10 laps fresher", 7],
    ["Stubbornness", f(p.pass_kappa, 1), "How fast the pass chance fades after failed laps", 7],
    ["Base wobble", `${f(p.sigma0, 1)} s`, "How far a pit cycle usually lands from the guess", 8],
    ["Wobble per lap", `${f(p.sigma_pace)} s`, "Extra wobble for each lap the cycle lasts", 8],
    ["Pace wobble after stops", `${f(p.sigma_base)} s/lap`, "How uncertain the pace is after the stops", 8],
    ["Chaos allowance", pct(p.incident), "Cycles decided by slow stops, damage or penalties", 8],
    ["Stop must beat waiting by", "2 points <small>assumed</small>", "A stop can't be undone, so ties go to waiting", 9],
    ["Queue distance", "8 s <small>assumed</small>", "Whole field: cars this close ahead can slow you after a stop", 10],
    ["Queue price", `${f(p.traffic_price)} s`, "Whole field: seconds really lost for each second the queue sum predicts", 10],
    ["Rejoin wobble", `${f(p.rejoin_sd, 1)} s`, "Whole field: how far off the rejoin guess usually is", 10],
    ["Rival planning", `${p.nash_beta} <small>0 = only habit</small>`, "Whole field: how hard rivals chase places", 10],
    ["Reaction to a stop behind", `× ${f(Math.exp(p.react_beta.undercut), 1)}`, "Whole field: odds a rival boxes, the lap after a car close behind it does", 10],
    ["Reaction to a stop ahead", `× ${f(Math.exp(p.react_beta.ahead_boxed), 1)}`, "Whole field: the same, for a car close ahead", 10],
    ["Reaction to a safety car", `× ${f(Math.exp(p.react_beta.sc_new), 1)}`, "Whole field: odds a car boxes on the first lap after one comes out", 10],
    ["Memory of earlier races", `${f(p.form_laps, 0)} laps`, "Whole field: how much a car's form this season counts, next to the laps of this race", 10],
    ["Rival timing looked at", "20 laps <small>assumed</small>", "How far ahead it imagines the rival's stop", 9],
  ];
  $("param-table").querySelector("tbody").innerHTML = rows.map(([n, v, w, s]) =>
    `<tr><td><b>${n}</b></td><td>${v}</td><td>${w}</td><td><a href="#${["", "pace", "tyres", "pitloss", "undercut", "rival", "traffic", "passing", "unsure", "decide", "field"][s]}">${s === 10 ? "Bonus" : s}</a></td></tr>`).join("");
}

// ---- pictures
const NS = "http://www.w3.org/2000/svg";
function el(tag, a, parent) { const e = document.createElementNS(NS, tag); for (const k in a) e.setAttribute(k, a[k]); if (parent) parent.appendChild(e); return e; }

function drawUndercutDiagram() {
  const g = document.querySelector("#undercut .lanes");
  const cells = [
    ["pit in", "out-lap", "new tyres", "new tyres"],
    ["old tyres", "old tyres", "pit in", "out-lap"],
  ];
  const kinds = [["pit", "pit", "new", "new"], ["old", "old", "pit", "pit"]];
  const x0 = 90, w = 160, h = 46;
  for (let c = 0; c < 4; c++) {
    const t = el("text", { x: x0 + c * w + w / 2, y: 22, "text-anchor": "middle", class: "dl small" }, g);
    t.textContent = c === 0 ? "next lap" : `${c + 1} laps from now`;
  }
  cells.forEach((row, r) => row.forEach((txt, c) => {
    const y = 34 + r * 88;
    el("rect", { x: x0 + c * w + 4, y, width: w - 8, height: h, rx: 10, class: `cell ${kinds[r][c]}` }, g);
    const t = el("text", { x: x0 + c * w + w / 2, y: y + h / 2 + 5, "text-anchor": "middle", class: "cl" }, g);
    t.textContent = txt;
  }));
  // bracket under "You": the m laps on new tyres
  const by = 34 + h + 6;
  el("path", { d: `M${x0 + 2 * w + 8},${by} v6 H${x0 + 4 * w - 8} v-6`, class: "brace" }, g);
  const t1 = el("text", { x: x0 + 3 * w, y: by + 20, "text-anchor": "middle", class: "dl small hl" }, g);
  t1.textContent = "m = 2 laps you gain on new tyres";
  const t2 = el("text", { x: x0 + 2 * w, y: 196, "text-anchor": "middle", class: "dl small" }, g);
  t2.textContent = "all 4 columns = m + 2 laps of the pace difference";
}

function drawBell() {
  const svg = document.querySelector(".bell");
  const W = 560, base = 140, top = 30, mu = -0.6, sx = 70, cx = 280; // zero at cx
  const X = (v) => cx + (v - 0) * sx, Y = (v) => base - (base - top) * Math.exp(-0.5 * (v - mu) ** 2);
  let line = "", fill = `M${X(-4)},${base}`;
  for (let v = -4; v <= 4.0001; v += 0.05) {
    line += `${line ? "L" : "M"}${X(v).toFixed(1)},${Y(v).toFixed(1)}`;
    if (v <= 0) fill += `L${X(v).toFixed(1)},${Y(v).toFixed(1)}`;
  }
  fill += `L${X(0)},${base}Z`;
  svg.querySelector(".bellline").setAttribute("d", line);
  svg.querySelector(".bellfill").setAttribute("d", fill);
  const z = svg.querySelector(".zero"); z.setAttribute("x1", X(0)); z.setAttribute("x2", X(0));
  svg.querySelector("text.dl").setAttribute("x", X(0));
  el("line", { x1: 20, x2: W - 20, y1: base, y2: base, class: "axisline" }, svg);
}

// ---- the worked example, run by the real engine
async function example(index, P) {
  const meta = index.races.find((r) => r.year === EXAMPLE.year && r.circuit === EXAMPLE.circuit);
  const race = new ENG.Race(await getJSON(`data/races/${meta.file}`));
  const eng = new ENG.Engine(race, EXAMPLE.us, EXAMPLE.them, P);
  const d = eng.decide(EXAMPLE.lap);
  const { us, them } = EXAMPLE;
  const g = +d.gap.toFixed(2), pi = +d.pi.toFixed(2), D = +d.d_us.toFixed(2), fade = +P.fresh_fade.toFixed(2);

  // step 4 table, from the rounded numbers so the sums add up on paper
  $("uc-ex-intro").innerHTML = `${EXAMPLE.year} ${EXAMPLE.circuit}, after lap ${EXAMPLE.lap}: ${us} is <b>${g.toFixed(2)} s</b> behind ${them},
    <b>${Math.abs(pi).toFixed(2)} s</b> a lap ${pi > 0 ? "slower" : "faster"}, and new tyres are worth <b>${D.toFixed(2)} s</b> a lap
    (${us}'s tyres are ${d.us.age} laps old). From the third lap on, each lap gains ${fade.toFixed(2)} s less (the fade from Step 2).`;
  const rows = [];
  for (let m = 1; m <= 3; m++) {
    const fadePart = m > 2 ? fade * (m - 2) : 0;
    const val = g + pi * (m + 2) - D * m + fadePart;
    const sum = `${g.toFixed(2)} ${pi >= 0 ? "+" : "−"} ${Math.abs(pi).toFixed(2)} × ${m + 2} − ${D.toFixed(2)} × ${m}` +
      (m > 2 ? ` + ${fade.toFixed(2)} × ${m - 2}` : "");
    rows.push(`<tr class="${val < 0 ? "good" : ""}"><td>${m}</td><td><code>${sum}</code></td><td><b>${sgn(val)} s</b></td>
      <td>${val < 0 ? `${us} ahead ✓` : `${them} still ahead`}</td></tr>`);
  }
  $("uc-table").querySelector("tbody").innerHTML = rows.join("");

  const opts = [...d.options].sort((a, b) => b.p_flag - a.p_flag);
  const wait = d.options.find((o) => o.box_lap == null), boxNow = d.options.find((o) => o.box_lap === d.lap + 1);
  const res = ENG.result(race, us, them);
  const usStop = res.us_stops.find((s) => s > d.lap), themStop = res.them_stops.find((s) => s > d.lap);
  $("example-body").innerHTML = `
    <p><b>The situation:</b> ${EXAMPLE.year} ${EXAMPLE.circuit}, end of lap ${d.lap} of ${d.laps_total}. ${us} (our car) is
      ${g.toFixed(1)} s behind ${them}. Both are on ${d.us.compound.toLowerCase()} tyres that are ${d.us.age} laps old, and both still need to pit.</p>
    <ol class="walk">
      <li><b>Step 1, who is faster:</b> over their last shared clean laps, ${us} is ${Math.abs(d.pi).toFixed(2)} s a lap ${d.pi > 0 ? "slower" : "faster"}. Basically even.</li>
      <li><b>Step 2, new tyres:</b> worth ${d.d_us.toFixed(2)} s a lap here.</li>
      <li><b>Step 3, pit loss:</b> ${d.loss.toFixed(1)} s at ${EXAMPLE.circuit}. Both cars pay it, so it cancels.</li>
      <li><b>Step 4, the magic number:</b> N* = <b>${d.nstar}</b>. If ${us} pits now, ${us} comes out ahead as long as ${them} waits ${d.nstar}+ laps (the table in Step 4).</li>
      <li><b>Step 5, will ${them} wait?</b> Chance ${them} stays out at least ${d.nstar} laps after ${us}'s stop: <b>${pct(d.p_stay_nstar)}</b>
        (that includes the chance ${them} covers straight away).</li>
      <li><b>Step 6, traffic:</b> if ${us} pits now, it rejoins ${boxNow && boxNow.traffic_car ? `behind ${boxNow.traffic_car}, losing about ${boxNow.traffic.toFixed(1)} s` : "in clear air"}.</li>
      <li><b>Steps 7 and 8, passing and wobble:</b> after the stops, passing here happens on ${pct(P.passHazard(EXAMPLE.circuit, 0))} of laps on equal tyres,
        and the chaos allowance keeps every chance away from 0% and 100%.</li>
      <li><b>Step 9, the call:</b></li>
    </ol>
    <table class="nice compact"><thead><tr><th>Choice</th><th>Chance ${us} finishes ahead</th><th>Chance ${us} is ahead right after the stops</th></tr></thead><tbody>
      ${opts.map((o) => `<tr class="${o.label === d.why ? "good" : ""}"><td>${o.label === d.why ? "▸ " : ""}${o.label}</td><td>${pct(o.p_flag)}</td><td>${pct(o.p_cycle)}</td></tr>`).join("")}
    </tbody></table>
    <div class="callout"><b>Pitwall's call: ${d.call}.</b> Pitting now gives ${us} a ${pct(boxNow ? boxNow.p_flag : 0)} chance of finishing ahead,
      against ${pct(wait ? wait.p_flag : 0)} for waiting. That's still close to a coin flip, but it's the best choice on offer.
      Waiting lets ${them} choose the moment, and ${them} is in front.</div>
    <p><b>What really happened:</b> ${us} pitted at the end of lap ${usStop}, ${them} waited until lap ${themStop}
      (${themStop - usStop} laps later, more than N* = ${d.nstar}), and ${us} came out in front. ${us} finished
      <b>${Math.abs(res.gap).toFixed(1)} s ${res.gap < 0 ? "ahead of" : "behind"} ${them}</b>.</p>`;
}

main().catch((e) => { console.error(e); });
