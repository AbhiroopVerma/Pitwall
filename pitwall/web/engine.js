// PITWALL engine in JavaScript: a line-by-line port of race.py + model.py, so the dashboard
// runs entirely in the browser. Python stays the source of truth (fit.py, evaluate.py);
// test_pitwall.py checks this file agrees with model.py on real races.
// Works in the browser (window.Pitwall) and in Node (module.exports).
(function (root) {
  "use strict";

  const DRY = ["SOFT", "MEDIUM", "HARD"];
  const FUEL_S_PER_LAP = 0.04;
  const OUTLIER_S = 3.0;
  const NEUTRAL_RATIO = { SC: 0.67, VSC: 0.81 };
  const FOLLOW_S = 1.0, TRAFFIC_S = 1.5, LAP_NOISE_S = 0.3, HORIZON = 20, STOP_MARGIN = 0.02;

  // ---------------------------------------------------------------- numeric helpers
  const fin = (x) => typeof x === "number" && Number.isFinite(x);
  function median(arr) {
    const v = arr.filter(fin).sort((a, b) => a - b);
    if (!v.length) return NaN;
    const m = v.length >> 1;
    return v.length % 2 ? v[m] : (v[m - 1] + v[m]) / 2;
  }
  function percentile(arr, q) { // numpy default (linear)
    const v = [...arr].sort((a, b) => a - b);
    const pos = (v.length - 1) * (q / 100), lo = Math.floor(pos), hi = Math.ceil(pos);
    // numpy interpolates from the nearer end; callers truncate, so 33.999... vs 34 matters
    const f = pos - lo, d = v[hi] - v[lo];
    return f >= 0.5 ? v[hi] - d * (1 - f) : v[lo] + d * f;
  }
  function roundHalfEven(x) {
    const r = Math.round(x);
    return Math.abs(x % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
  }
  function erf(x) { // Numerical Recipes erfc Chebyshev fit, fractional error < 1.2e-7
    const s = Math.sign(x); x = Math.abs(x);
    const t = 1 / (1 + 0.5 * x);
    const y = 1 - t * Math.exp(-x * x - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 +
      t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
    return s * y;
  }
  const phi = (x) => 0.5 * (1 + erf(x / Math.SQRT2));
  const sigmoid = (z) => 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z))));

  // ---------------------------------------------------------------- race (race.py)
  class Race {
    constructor(d) {
      Object.assign(this, d);
      this.idx = new Map(d.laps.map((l, i) => [l, i]));
      this._clean = new Map();
      this._norm = new Map();
      this._fieldRows = null;
    }
    at(table, lap, car) { const i = this.idx.get(lap); return i === undefined ? undefined : this[table][car][i]; }
    has(car, lap) { return this.idx.has(lap) && fin(this.at("line", lap, car)); }
    lastLap(car, t) {
      let best = 0;
      this.laps.forEach((l, i) => { if (l <= t && this.line[car][i] != null && l > best) best = l; });
      return best;
    }
    // clean laps as [[lap, y], ...] in lap order
    clean(car, t) {
      const key = car + "|" + t;
      if (this._clean.has(key)) return this._clean.get(key);
      let s = [];
      this.laps.forEach((l, i) => {
        if (l > t || l <= 1) return;
        const y = this.y[car][i];
        if (this.pit_in[car][i] || this.pit_out[car][i] || this.neutral[i] || !fin(y)) return;
        s.push([l, y]);
      });
      if (s.length >= 3) { const m = median(s.map((p) => p[1])); s = s.filter((p) => Math.abs(p[1] - m) <= OUTLIER_S); }
      this._clean.set(key, s);
      return s;
    }
    stintClean(car, t) {
      const s = this.clean(car, t), stops = this.stopLaps(car, t);
      return stops.length ? s.filter((p) => p[0] > stops[stops.length - 1] + 1) : s;
    }
    pace(car, t, n = 5) {
      let s = this.stintClean(car, t);
      if (s.length < 2) s = this.clean(car, t);
      s = s.slice(-n);
      return s.length >= 2 ? median(s.map((p) => p[1])) : null;
    }
    stopLaps(car, t) {
      const out = [];
      this.laps.forEach((l, i) => { if (l <= t && this.pit_in[car][i]) out.push(l); });
      return out;
    }
    tyre(car, t) {
      if (this.at("pit_in", t, car)) return ["?", 1];
      const c = this.at("compound", t, car), a = this.at("age", t, car);
      return [c == null ? "nan" : c, Math.trunc(a) + 1];
    }
    compoundsUsed(car, t) {
      const s = new Set();
      this.laps.forEach((l, i) => { const c = this.compound[car][i]; if (l <= t && DRY.includes(c)) s.add(c); });
      return s;
    }
    gap(us, them, t) { return this.at("line", t, us) - this.at("line", t, them); }
    order(t) {
      const i = this.idx.get(t); if (i === undefined) return [];
      return this.cars.filter((c) => fin(this.line[c][i])).sort((a, b) => this.line[a][i] - this.line[b][i]);
    }
    running(t) { return this.cars.filter((c) => this.has(c, t)); }
  }

  // ---------------------------------------------------------------- params (model.Params)
  class Params {
    constructor(d, gh) { Object.assign(this, d); this.gh = gh; }
    loss(circuit, flag) {
      const base = circuit in this.pit_loss ? this.pit_loss[circuit] : this.pit_loss_default;
      return base * (NEUTRAL_RATIO[flag || ""] || 1.0);
    }
    inLapShare(c) { return c in this.in_share ? this.in_share[c] : this.in_share_default; }
    norm(circuit, compound) {
      const c = this.stint_norm[circuit] || {};
      const v = compound in c ? c[compound] : (compound in this.stint_norm_default ? this.stint_norm_default[compound] : 30);
      return Math.trunc(v);
    }
    maxNorm(circuit) { return Math.max(...DRY.map((c) => this.norm(circuit, c))); }
    fresh(circuit, oldAge) { return (circuit in this.fresh0 ? this.fresh0[circuit] : this.fresh0_default) + this.fresh_age * oldAge; }
    wearAt(c) { return c in this.wear ? this.wear[c] : this.wear_default; }
    passHazard(circuit, fresherBy, followed = 0) {
      const a = circuit in this.pass_a ? this.pass_a[circuit] : this.pass_a_default;
      const h = sigmoid(a + this.pass_b * Math.max(-15, Math.min(15, fresherBy)) / 10);
      return h * this.pass_kappa / (this.pass_kappa + followed);
    }
    stopHazard(age, norm, offset = 0) {
      const b = this.stop_beta, x = age / norm;
      return sigmoid(b[0] + b[1] * x + b[2] * x * x + offset);
    }
    cover(defending, gap, age, norm) {
      const b = this.cover_beta;
      return sigmoid(b[0] + b[1] * (defending ? 1 : 0) + b[2] * Math.abs(gap) / 4 + b[3] * age / norm);
    }
  }

  // ---------------------------------------------------------------- pit cycle
  const gain = (d, n, fade) => d * n - fade * Math.max(0, n - 2);

  function cycleGap(g, t, sUs, sThem, pi, dUs, dThem, lossUs, lossThem, trUs = 0, trThem = 0, fade = 0) {
    const stops = [sUs, sThem].filter((s) => s != null);
    const E = stops.length ? Math.max(...stops) + 1 : t;
    const nUs = sUs != null ? Math.max(0, E - sUs - 1) : 0;
    const nThem = sThem != null ? Math.max(0, E - sThem - 1) : 0;
    const G = g + pi * (E - t) - gain(dUs, nUs, fade) + gain(dThem, nThem, fade)
      + (sUs != null ? lossUs : 0) - (sThem != null ? lossThem : 0) + trUs - trThem;
    return [G, E];
  }
  const cycleSd = (p, laps) => Math.hypot(p.sigma0, p.sigma_pace * Math.max(laps, 1));

  function intersect(a, b) { // pairs of clean laps on the same lap
    const m = new Map(b.map((p) => [p[0], p[1]]));
    return a.filter((p) => m.has(p[0])).map((p) => [p[0], p[1], m.get(p[0])]);
  }

  function paceGap(race, us, them, t, p, a, b) {
    const both = intersect(race.stintClean(us, t), race.stintClean(them, t));
    if (both.length >= 2) {
      const w = p.wearAt(race.circuit);
      const diff = both.map(([l, ya, yb]) => (ya - yb) - w * (race.at("age", l, us) - race.at("age", l, them)) + w * (a.age - b.age));
      return median(diff.slice(-5));
    }
    return a.pace - b.pace;
  }

  function basePaceGap(race, us, them, t, p) {
    const both = intersect(race.clean(us, t), race.clean(them, t));
    if (both.length < 3) return null;
    const sa = race.stopLaps(us, t), sb = race.stopLaps(them, t);
    const before = (stops, l) => stops.filter((s) => s < l).length; // searchsorted, side=left
    const same = both.filter(([l]) => before(sa, l) === before(sb, l));
    if (same.length < 3) return null;
    const w = p.wearAt(race.circuit);
    return median(same.map(([l, ya, yb]) => (ya - yb) - w * (race.at("age", l, us) - race.at("age", l, them))));
  }

  function followingLaps(race, us, them, t) {
    let n = 0, lap = t - 1;
    const aheadUs = race.gap(us, them, t) < 0;
    while (lap >= 2 && race.has(us, lap) && race.has(them, lap)) {
      const g = race.gap(us, them, lap);
      if (!(0 < Math.abs(g) && Math.abs(g) < FOLLOW_S) || (g < 0) !== aheadUs) break;
      if (race.at("pit_in", lap, us) || race.at("pit_in", lap, them)) break;
      n += 1; lap -= 1;
    }
    return n;
  }

  function undercutLaps(g, pi, dUs, fade = 0, maxM = 40) {
    for (let m = 1; m <= maxM; m++) if (g + pi * (m + 2) - gain(dUs, m, fade) < 0) return m;
    return null;
  }

  function overtake(margin, closing, laps, hazard, kappa = 1e9, followed = 0) {
    if (laps <= 0) return 0;
    let reach;
    if (margin <= FOLLOW_S) reach = 0;
    else if (closing <= 0) return 0;
    else reach = Math.ceil((margin - FOLLOW_S) / closing);
    const n = laps - reach;
    if (n <= 0) return 0;
    let stay = 1, k = reach === 0 ? followed : 0;
    for (let i = 0; i < n; i++) { stay *= 1 - hazard * kappa / (kappa + k); k += 1; }
    return 1 - stay;
  }

  function pAheadAtFlag(G, sd, lapsAfter, paceAfter, fresherUs, circuit, p, followed = 0) {
    const z = G / sd, lead = phi(-z);
    const pdf = Math.exp(-0.5 * z * z) / Math.sqrt(2 * Math.PI);
    const leadBy = lead > 1e-9 ? -G + sd * pdf / Math.max(lead, 1e-9) : 0;
    const trailBy = lead < 1 - 1e-9 ? G + sd * pdf / Math.max(1 - lead, 1e-9) : 0;
    const hThem = p.passHazard(circuit, -fresherUs), hUs = p.passHazard(circuit, fresherUs);
    let loseIt = 0, takeIt = 0;
    for (const [x, wt] of p.gh) {
      const pa = paceAfter + p.sigma_base * x;
      loseIt += wt * overtake(leadBy, pa, lapsAfter, hThem, p.pass_kappa, G < 0 ? followed : 0);
      takeIt += wt * overtake(trailBy, -pa, lapsAfter, hUs, p.pass_kappa, G > 0 ? followed : 0);
    }
    const flag = lead * (1 - loseIt) + (1 - lead) * takeIt, e = p.incident;
    return [(1 - e) * flag + e * 0.5, (1 - e) * lead + e * 0.5];
  }

  // ---------------------------------------------------------------- state at lap t
  function liveNorm(race, p, compound, t) {
    const key = compound + "|" + t;
    if (race._norm.has(key)) return race._norm.get(key);
    let prior = DRY.includes(compound) ? p.norm(race.circuit, compound) : p.maxNorm(race.circuit);
    if (DRY.includes(compound)) {
      const longest = [];
      for (const car of race.cars) {
        let mx = -Infinity;
        race.laps.forEach((l, i) => {
          if (l <= t && race.compound[car][i] === compound && fin(race.age[car][i])) mx = Math.max(mx, race.age[car][i]);
        });
        if (mx > -Infinity) longest.push(mx);
      }
      if (longest.length >= 5) prior = Math.max(prior, Math.trunc(percentile(longest, 70)));
    }
    race._norm.set(key, prior);
    return prior;
  }

  function carState(race, car, t, p) {
    let pace = race.pace(car, t);
    if (pace == null || !race.has(car, t)) return null;
    const [compound, age] = race.tyre(car, t);
    const stops = race.stopLaps(car, t);
    if (stops.length && race.stintClean(car, t).length < 2) {
      const last = stops[stops.length - 1];
      const old = race.clean(car, last);
      if (old.length >= 2) pace = median(old.slice(-5).map((q) => q[1])) - p.fresh(race.circuit, race.at("age", last, car));
    }
    const left = race.laps_total - t;
    const used = race.compoundsUsed(car, t);
    const must = used.size < 2 && !stops.length && used.size > 0;
    const longWay = compound === "?" ? left > Math.max(...DRY.map((c) => liveNorm(race, p, c, t)))
      : age - 1 + left > liveNorm(race, p, compound, t);
    return { code: car, compound, age, pace, stops, needs_stop: must || longWay, just_boxed: !!race.at("pit_in", t, car), in_cycle_done: false };
  }

  function fieldOffset(race, p, t, prior = 3.0) {
    if (!race._fieldRows) {
      const obs = new Map(), exp = new Map();
      for (const l of race.laps) {
        if (l < 2 || l >= race.laps_total - 1 || race.neutral[race.idx.get(l)]) continue;
        let o = 0, e = 0;
        for (const car of race.cars) {
          if (!race.has(car, l - 1) || !race.has(car, l)) continue;
          const st = carState(race, car, l - 1, p);
          if (st == null || !DRY.includes(st.compound) || !st.needs_stop) continue;
          e += p.stopHazard(st.age, liveNorm(race, p, st.compound, l - 1));
          o += race.at("pit_in", l, car) ? 1 : 0;
        }
        obs.set(l, o); exp.set(l, e);
      }
      race._fieldRows = [obs, exp];
    }
    const [obs, exp] = race._fieldRows;
    let o = 0, e = 0;
    for (const [l, v] of obs) if (l <= t) o += v;
    for (const [l, v] of exp) if (l <= t) e += v;
    return Math.log((o + prior) / (e + prior));
  }

  function fieldAt(race, t) {
    const fuel = FUEL_S_PER_LAP * (race.laps_total - t);
    const out = new Map();
    for (const other of race.running(t)) {
      const po = race.pace(other, t), last = race.lastLap(other, t);
      if (po != null && last >= t - 1) out.set(other, [last, race.at("line", last, other), po, po + fuel, race.tyre(other, t)[1]]);
    }
    return out;
  }

  function trafficCost(race, car, t, box, loss, newPace, laps, p, ignore = [], field = null) {
    field = field || fieldAt(race, t);
    if (!field.has(car) || laps <= 0) return [0, null, null];
    const tOwn = race.at("line", t, car) + (box + 1 - t) * field.get(car)[3] + loss;
    let worst = [0, null, null];
    for (const [other, [last, lineLast, po, lapS, theirAge]] of field) {
      if (other === car || ignore.includes(other)) continue;
      const n = roundHalfEven((tOwn - lineLast) / lapS);
      let aheadBy = tOwn - (lineLast + n * lapS);
      if (aheadBy < 0) aheadBy += lapS;
      if (!(aheadBy >= 0 && aheadBy <= TRAFFIC_S)) continue;
      const slower = po - newPace;
      if (slower <= 0) continue;
      const h = p.passHazard(race.circuit, theirAge + (box + 1 - t));
      let lost = 0, stuck = 1;
      for (let i = 0; i < laps; i++) { lost += stuck * slower; stuck *= 1 - h; }
      if (lost > worst[0]) worst = [lost, other, aheadBy];
    }
    return worst;
  }

  // ---------------------------------------------------------------- engine (model.Engine)
  const opt = (label, box_lap, p_flag, p_cycle, traffic = 0, traffic_car = null, traffic_gap = null, note = "") =>
    ({ label, box_lap, p_flag, p_cycle, traffic, traffic_car, traffic_gap, note });

  class Engine {
    constructor(race, us, them, params, window = 5) {
      this.race = race; this.us = us; this.them = them; this.p = params; this.window = window;
      this._field = null;
    }
    flag(t) { return this.race.neutral[this.race.idx.get(t)] ? "SC" : null; }

    rivalStops(t, them, gap, ourBox, until) {
      const p = this.p, race = this.race;
      const norm = liveNorm(race, p, them.compound, t), offset = fieldOffset(race, p, t);
      const out = []; let alive = 1;
      for (let q = t + 1; q <= Math.min(until, race.laps_total - 1); q++) {
        const age = them.age + (q - t - 1);
        let h = p.stopHazard(age, norm, offset);
        if (ourBox != null && q === ourBox + 1 && Math.abs(gap) < p.loss(race.circuit)) h = Math.max(h, p.cover(gap < 0, gap, age, norm));
        out.push([q, alive * h]); alive *= 1 - h;
      }
      out.push([null, alive]);
      return out;
    }

    outcome(d, sUs, sThem, trUs, trThem) {
      const race = this.race, p = this.p, t = d.lap;
      const lossUs = p.loss(race.circuit, sUs === t + 1 ? d.flag : null);
      const lossThem = p.loss(race.circuit, sThem === t + 1 ? d.flag : null);
      const [G, E] = cycleGap(d.gap, t, sUs, sThem, d.pi, d.d_us, d.d_them, lossUs, lossThem, trUs, trThem, p.fresh_fade);
      let sd;
      if (sUs == null && sThem == null) sd = LAP_NOISE_S;
      else sd = cycleSd(p, E - Math.min(...[sUs, sThem].filter((x) => x != null)) + 1);
      const ageUs = sUs != null ? E - sUs : d.us.age + (E - t - 1);
      const ageThem = sThem != null ? E - sThem : d.them.age + (E - t - 1);
      const w = p.wearAt(race.circuit);
      let paceBase = d.base_pi;
      if (paceBase == null) {
        paceBase = d.pi - w * (d.us.age - d.them.age);
        if (d.phase === "THEY_STOPPED") paceBase -= d.d_us;
        else if (d.phase === "WE_STOPPED") paceBase += d.d_them;
      }
      const followed = sUs == null && sThem == null ? d.followed : 0;
      return pAheadAtFlag(G, sd, race.laps_total - E, paceBase + w * (ageUs - ageThem), ageThem - ageUs, race.circuit, p, followed);
    }

    traffic(d, car, box, rival) {
      const race = this.race, p = this.p, t = d.lap;
      const laps = Math.max(2, Math.min(6, race.laps_total - box - 1));
      const newPace = car.pace - p.fresh(race.circuit, car.age + (box - t - 1));
      const loss = p.loss(race.circuit, box === t + 1 ? d.flag : null);
      if (!this._field || this._field[0] !== t) this._field = [t, fieldAt(race, t)];
      return trafficCost(race, car.code, t, box, loss, newPace, laps, p, [rival], this._field[1]);
    }

    decide(t) {
      const race = this.race, p = this.p;
      const us = carState(race, this.us, t, p), them = carState(race, this.them, t, p);
      if (us == null || them == null || t >= race.laps_total - 1) return null;
      const flag = this.flag(t), loss = p.loss(race.circuit);
      let gap = race.gap(this.us, this.them, t);
      gap += (1 - p.inLapShare(race.circuit)) * loss * ((us.just_boxed ? 1 : 0) - (them.just_boxed ? 1 : 0));
      const d = {
        lap: t, laps_total: race.laps_total, us, them, gap, pi: paceGap(race, this.us, this.them, t, p, us, them),
        loss, flag, d_us: p.fresh(race.circuit, us.age), d_them: p.fresh(race.circuit, them.age),
        base_pi: null, followed: 0, nstar: null, p_stay_nstar: null, their_nstar: null, phase: "", options: [], call: "", why: "",
      };
      d.base_pi = basePaceGap(race, this.us, this.them, t, p);
      d.followed = followingLaps(race, this.us, this.them, t);
      const last = race.laps_total - 1;
      const boxes = [];
      for (let s = t + 1; s <= Math.min(t + this.window, last); s++) if (us.needs_stop && us.age + (s - t - 1) >= 3) boxes.push(s);
      d.phase = us.needs_stop && them.needs_stop ? "CYCLE" : us.needs_stop ? "THEY_STOPPED" : them.needs_stop ? "WE_STOPPED" : "NO_CYCLE";
      d.nstar = us.needs_stop ? undercutLaps(gap, d.pi, d.d_us, p.fresh_fade) : null;
      d.their_nstar = them.needs_stop ? undercutLaps(-gap, -d.pi, d.d_them, p.fresh_fade) : null;

      const cache = new Map();
      const tr = (car, box, rival) => {
        const key = car.code + "|" + box;
        if (!cache.has(key)) cache.set(key, this.traffic(d, car, box, rival));
        return cache.get(key);
      };
      const value = (sUs, sThem) => {
        const tUs = sUs != null ? tr(us, sUs, them.code) : [0, null, null];
        const tTh = sThem != null ? tr(them, sThem, us.code) : [0, null, null];
        return this.outcome(d, sUs, sThem, tUs[0], tTh[0]);
      };
      const respond = (q) => {
        if (!us.needs_stop) return value(null, q);
        let best = [-1, 0];
        for (let s = q + 1; s <= Math.min(q + 15, last); s++) { const v = value(s, q); if (v[0] > best[0]) best = v; }
        return best;
      };
      const until = t + HORIZON;
      if (d.phase === "NO_CYCLE") {
        const [pf, pc] = value(null, null);
        d.options = [opt("run to the flag", null, pf, pc)];
      } else if (d.phase === "WE_STOPPED") {
        let pf = 0, pc = 0;
        for (const [q, pr] of this.rivalStops(t, them, gap, null, until)) {
          const v = value(null, q != null ? q : Math.min(until + 1, last));
          pf += pr * v[0]; pc += pr * v[1];
        }
        d.options = [opt("run to the flag", null, pf, pc)];
      } else {
        for (const s of boxes) {
          let pf = 0, pc = 0;
          if (d.phase === "THEY_STOPPED") [pf, pc] = value(s, null);
          else {
            for (const [q, pr] of this.rivalStops(t, them, gap, s, until)) {
              const v = q != null && q < s ? respond(q) : q == null ? value(s, Math.min(until + 1, last)) : value(s, q);
              pf += pr * v[0]; pc += pr * v[1];
            }
          }
          const [cost, car, rgap] = tr(us, s, them.code);
          const label = s === t + 1 ? "box this lap" : `box end of lap ${s}`;
          const note = race.laps_total - s > Math.max(...DRY.map((c) => liveNorm(race, p, c, t))) ? "needs another stop later" : "";
          d.options.push(opt(label, s, pf, pc, cost, car, rgap, note));
        }
        if (d.phase === "CYCLE") {
          let pf = 0, pc = 0;
          for (const [q, pr] of this.rivalStops(t, them, gap, null, t + this.window)) {
            const v = q != null ? respond(q) : !them.needs_stop ? value(Math.min(t + this.window + 1, last), null)
              : this.late(d, t + this.window + 1, them, gap, until, value);
            pf += pr * v[0]; pc += pr * v[1];
          }
          d.options.push(opt("stay out, respond to their stop", null, pf, pc));
        } else if (!boxes.length) {
          const [pf, pc] = value(null, null);
          d.options.push(opt("stay out", null, pf, pc));
        }
      }
      if (d.nstar != null && d.phase === "CYCLE") {
        const dist = this.rivalStops(t, them, gap, t + 1, t + 1 + HORIZON);
        d.p_stay_nstar = dist.filter(([q]) => q == null || q >= t + 1 + d.nstar).reduce((a, [, pr]) => a + pr, 0);
      }
      this.call(d);
      return d;
    }

    late(d, s, them, gap, until, value) {
      const last = this.race.laps_total - 1;
      s = Math.min(s, last);
      const dist = this.rivalStops(d.lap, them, gap, s, until).filter(([q]) => q == null || q >= s);
      const total = dist.reduce((a, [, pr]) => a + pr, 0) || 1;
      let pf = 0, pc = 0;
      for (const [q, pr] of dist) {
        const v = value(s, q != null ? q : Math.min(until + 1, last));
        pf += pr / total * v[0]; pc += pr / total * v[1];
      }
      return [pf, pc];
    }

    call(d) {
      if (!d.options.length) { d.call = "NO CALL"; d.why = "no legal option"; return; }
      let best = d.options.reduce((a, b) => (b.p_flag > a.p_flag ? b : a));
      const wait = d.options.find((o) => o.box_lap == null);
      if (best.box_lap != null && wait && best.p_flag - wait.p_flag < STOP_MARGIN) best = wait;
      d.call = best.box_lap === d.lap + 1 ? "BOX THIS LAP" : best.box_lap != null ? `PLAN: BOX END OF LAP ${best.box_lap}` : "STAY OUT";
      d.why = best.label;
    }
  }

  function explain(d) {
    const f2 = (x) => `${x >= 0 ? "+" : "-"}${Math.abs(x).toFixed(2)}`;
    const lines = [`${Math.abs(d.gap).toFixed(1)}s ${d.gap > 0 ? "behind" : "ahead of"} ${d.them.code}, pace ${f2(d.pi)}s/lap ` +
      `(${d.pi > 0 ? "slower" : "faster"}), pit loss ${d.loss.toFixed(1)}s` + (d.flag ? `, ${d.flag} out` : "")];
    if (d.phase === "CYCLE" && d.gap > 0) {
      lines.push(d.nstar == null ? "Undercut cannot work: the fresh-tyre gain never covers the gap."
        : `Undercut: box this lap and we lead if ${d.them.code} stays out ${d.nstar}+ laps after us ` +
          `(new set worth ${d.d_us.toFixed(2)}s/lap). Chance they do: ${Math.round(d.p_stay_nstar * 100)}%.`);
    }
    if (d.phase === "CYCLE" && d.gap < 0 && d.their_nstar != null) {
      lines.push(`Defence: ${d.them.code}'s undercut works if we stay out ${d.their_nstar}+ laps after they box. ` +
        `Covering next lap ${d.their_nstar > 1 ? "holds" : "does NOT hold"} it.`);
    }
    if (d.phase === "THEY_STOPPED") lines.push(`${d.them.code} has done their stop; every lap we stay out costs about ${d.d_us.toFixed(2)}s against a new set.`);
    if (d.phase === "WE_STOPPED") lines.push(`Our stop is done. ${d.them.code} still has to stop.`);
    return lines;
  }

  // ---------------------------------------------------------------- what the page shows
  function events(race, us, them, lap) {
    const ev = [];
    for (const car of [us, them]) if (race.idx.has(lap) && race.at("pit_in", lap, car)) ev.push(`${car} boxed`);
    if (race.idx.has(lap) && race.neutral[race.idx.get(lap)]) ev.push("SC/VSC");
    return ev;
  }

  function summaryRow(eng, t) {
    const race = eng.race, us = eng.us, them = eng.them;
    const d = eng.decide(t);
    const lapTime = race.has(us, t) && race.has(us, t - 1) ? race.at("line", t, us) - race.at("line", t - 1, us) : null;
    const row = { lap: t, events: events(race, us, them, t + 1), lap_time: lapTime, neutral: !!race.neutral[race.idx.get(t)] };
    if (d && d.options.length) {
      const best = d.options.reduce((a, b) => (b.p_flag > a.p_flag ? b : a));
      const wait = d.options.find((o) => o.box_lap == null), boxNow = d.options.find((o) => o.box_lap === t + 1);
      Object.assign(row, { gap: d.gap, raw_gap: race.gap(us, them, t), pi: d.pi, phase: d.phase, call: d.call, best: best.p_flag,
        wait: wait ? wait.p_flag : null, box_now: boxNow ? boxNow.p_flag : null, nstar: d.nstar, stay: d.p_stay_nstar,
        their_nstar: d.their_nstar, us_tyre: [d.us.compound, d.us.age], them_tyre: [d.them.compound, d.them.age] });
    }
    return row;
  }

  function result(race, us, them) {
    const T = race.laps_total, last = Math.min(race.lastLap(us, T), race.lastLap(them, T));
    return { lap: last, gap: race.gap(us, them, last), us_stops: race.stopLaps(us, T), them_stops: race.stopLaps(them, T) };
  }

  function fieldTable(race, t, us, them) {
    const order = race.order(t);
    if (!order.length) return [];
    const lead = race.at("line", t, order[0]), leadPace = race.pace(order[0], t);
    return order.map((car, i) => {
      const [comp, age] = race.tyre(car, t);
      const gap = race.at("line", t, car) - lead;
      const lapS = (leadPace || 90) + FUEL_S_PER_LAP * (race.laps_total - t);
      return { pos: i + 1, car, gap, laps_down: gap > lapS ? Math.floor(gap / lapS) : 0,
        interval: i ? race.at("line", t, car) - race.at("line", t, order[i - 1]) : null,
        compound: comp, age, stops: race.stopLaps(car, t).length, pace: race.pace(car, t),
        us: car === us, them: car === them, pit: !!race.at("pit_in", t, car) };
    });
  }

  function lapDetail(eng, lap) {
    const race = eng.race, p = eng.p, us = eng.us, them = eng.them;
    const d = eng.decide(lap);
    const field = fieldTable(race, lap, us, them), ev = events(race, us, them, lap + 1);
    if (!d) return { lap, ok: false, field, events: ev };
    const rival = {};
    if (d.them.needs_stop) {
      const until = lap + 14;
      rival.if_we_stay = eng.rivalStops(lap, d.them, d.gap, null, until).filter(([q]) => q != null);
      if (d.us.needs_stop) rival.if_we_box = eng.rivalStops(lap, d.them, d.gap, lap + 1, until).filter(([q]) => q != null);
    }
    const norms = {};
    DRY.forEach((c) => (norms[c] = liveNorm(race, p, c, lap)));
    return { lap, ok: true, decision: d, explain: explain(d), rival, field, events: ev, norms,
      circuit: { pit_loss: p.loss(race.circuit), in_share: p.inLapShare(race.circuit), wear: p.wearAt(race.circuit),
        pass_equal: p.passHazard(race.circuit, 0), pass_10_fresher: p.passHazard(race.circuit, 10),
        fresh_fade: p.fresh_fade, incident: p.incident } };
  }

  function startOrder(race) {
    const first = Math.min(...race.laps.filter((l) => l >= 1));
    const o = race.order(first);
    return o.concat(race.cars.filter((c) => !o.includes(c)));
  }

  const api = { DRY, Race, Params, Engine, explain, summaryRow, result, lapDetail, fieldTable, startOrder,
    liveNorm, cycleGap, undercutLaps, pAheadAtFlag, erf,
    // shared with traffic.js
    median, phi, sigmoid, gain, paceGap, basePaceGap, followingLaps, carState, fieldOffset, fieldAt,
    FOLLOW_S, LAP_NOISE_S, STOP_MARGIN,
    // shared with drive.js
    FUEL_S_PER_LAP, NEUTRAL_RATIO };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.Pitwall = api;
})(typeof window !== "undefined" ? window : globalThis);
