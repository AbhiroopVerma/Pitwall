// The race as continuous movement: where every car is on the track at any second.
// The page's data has moments, not positions: when each car crossed the line, ended sectors 1 and 3,
// and how long it spent in the pit lane. Those moments are exact here. Between two of them a car is
// moved along at the circuit's usual speed for each stretch, scaled to arrive on time.
// Progress is counted in laps: 12.25 is a quarter of the way round lap 13.
// Works in the browser (window.PitwallSim) and in Node (module.exports).
(function (root) {
  "use strict";
  const GRID_M = 8;            // distance between grid slots
  const LAUNCH_S = 6;          // seconds from standing still to racing speed
  const STOP_LOSS_S = 2.5;     // braking into the box and pulling away
  const TOO_FAST = 1.7;        // times that need a car to go this much faster than usual are mistakes
  const LONG_LANE_S = 60;      // longer than this in the lane: red flag or repairs, not a racing stop
  const THROUGH_S = 1.2;       // less spare time than this: it drove through without stopping

  const median = (a) => {
    const s = a.filter((v) => v != null && isFinite(v)).sort((x, y) => x - y), m = s.length >> 1;
    return s.length ? (s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2) : null;
  };
  const clamp01 = (v) => Math.max(0, Math.min(1, v));
  // last index i with key(i) <= v, or -1
  function floorIndex(n, key, v) {
    let lo = -1, hi = n;
    while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (key(mid) <= v) lo = mid; else hi = mid; }
    return lo;
  }

  // Some race files end with a lap nobody finished: leave it out
  function trim(data) {
    let n = data.laps.length;
    while (n > 1 && data.cars.every((c) => data.line[c][n - 1] == null)) n--;
    if (n === data.laps.length) return data;
    const cut = (table) => Object.fromEntries(Object.entries(table).map(([c, v]) => [c, v.slice(0, n)]));
    const out = { ...data, laps: data.laps.slice(0, n), laps_total: data.laps[n - 1], neutral: data.neutral.slice(0, n) };
    for (const k of ["line", "y", "age", "compound", "pit_in", "pit_out"]) out[k] = cut(data[k]);
    return out;
  }

  class Track {
    constructor(t) {
      Object.assign(this, t);
      const n = this.n = t.x.length, step = t.length / n;
      this.clock = new Float64Array(n + 1);          // usual seconds from the line to point i
      for (let i = 0; i < n; i++) this.clock[i + 1] = this.clock[i] + step / ((t.v[i] + t.v[(i + 1) % n]) / 2);
      this.lapS = this.clock[n];
      this.pitSide = t.pit.side;                     // +1: pit lane on the left of the track
    }
    point(p) {
      const f = (p - Math.floor(p)) * this.n, i = Math.floor(f) % this.n, j = (i + 1) % this.n, k = f - Math.floor(f);
      const h = (this.n + i - 1) % this.n, m = (j + 1) % this.n;
      const dx = (this.x[j] - this.x[h]) * (1 - k) + (this.x[m] - this.x[i]) * k, dy = (this.y[j] - this.y[h]) * (1 - k) + (this.y[m] - this.y[i]) * k;
      const L = Math.hypot(dx, dy) || 1;
      return { x: this.x[i] + (this.x[j] - this.x[i]) * k, y: this.y[i] + (this.y[j] - this.y[i]) * k, tx: dx / L, ty: dy / L };
    }
    // The pit lane beside progress p (12.98 is just before the end of lap 13), as cars drove it, joined to
    // the track at both ends. far: draw it at least this many metres from the track's centre.
    pitPoint(p, far = 0) {
      const { enter, exit, x, y } = this.pit, last = x.length - 1, lap = Math.round(p), q = p - lap; // q: laps from the line
      const u = clamp01((q + 1 - enter) / (1 - enter + exit)), i = Math.min(last - 1, Math.floor(u * last)), k = u * last - i;
      const at = this.point(p), edge = u <= 0 ? enter - 1 : u >= 1 ? exit : q, side = this.point(edge);
      let dx = x[i] + (x[i + 1] - x[i]) * k - side.x, dy = y[i] + (y[i + 1] - y[i]) * k - side.y;
      const off = dx * -side.ty + dy * side.tx, push = this.pitSide * Math.max(0, far - Math.abs(off));
      const ramp = (60 + Math.abs(off)) / this.length, e = clamp01(1 - Math.abs(q - edge) / ramp), ease = e * e * (3 - 2 * e);
      return { ...at, x: at.x + (dx - side.ty * push) * ease, y: at.y + (dy + side.tx * push) * ease };
    }
    pitRamps() { // where the pit lane's joins to the track begin and end, in laps from the line
      const { enter, exit, x, y } = this.pit, gap = (q, i) => { const s = this.point(q); return (60 + Math.hypot(x[i] - s.x, y[i] - s.y)) / this.length; };
      return [enter - 1 - gap(enter, 0), exit + gap(exit, x.length - 1)];
    }
    // usual seconds of running to reach this progress, and back
    toClock(p) {
      const lap = Math.floor(p), f = (p - lap) * this.n, i = Math.min(this.n - 1, Math.floor(f));
      return lap * this.lapS + this.clock[i] + (this.clock[i + 1] - this.clock[i]) * (f - i);
    }
    fromClock(s) {
      const lap = Math.floor(s / this.lapS), r = s - lap * this.lapS;
      const i = Math.max(0, Math.min(this.n - 1, floorIndex(this.n + 1, (k) => this.clock[k], r)));
      return lap + (i + (r - this.clock[i]) / (this.clock[i + 1] - this.clock[i])) / this.n;
    }
  }

  // One trip through the pit lane. u runs 0..1 from the entry line to the exit line.
  class Visit {
    constructor(v, track) {
      Object.assign(this, v);
      this.exit = this.enter + this.lane;
      this.p0 = this.lap - 1 + track.pit.enter; this.p1 = this.lap + track.pit.exit;
      const moving = this.lane - this.still;
      this.halt = this.enter + moving * this.box; this.go = this.halt + this.still;
    }
    u(t) {
      if (t <= this.enter) return 0;
      if (t >= this.exit) return 1;
      if (this.kind === "through") return (t - this.enter) / this.lane;
      if (t < this.halt) { const s = (t - this.enter) / (this.halt - this.enter); return this.box * brake(s, this.halt - this.enter); }
      if (t <= this.go) return this.box;
      const s = (this.exit - t) / (this.exit - this.go);
      return 1 - (1 - this.box) * brake(s, this.exit - this.go);
    }
    timeAt(p) {
      let lo = this.enter, hi = this.exit; const u = (p - this.p0) / (this.p1 - this.p0);
      for (let i = 0; i < 30; i++) { const m = (lo + hi) / 2; if (this.u(m) < u) lo = m; else hi = m; }
      return hi;
    }
  }
  // steady speed, then slowing to a stop over the last two seconds
  function brake(s, len) {
    const b = Math.min(0.5, 2 / len), full = 1 - b / 2;
    return (s < 1 - b ? s : 1 - b + b * (1 - ((1 - s) / b) ** 2) / 2) / full;
  }

  class Path { // one car's race
    constructor(track, knots, visits) {
      this.track = track; this.visits = visits; this.knots = knots; this.segs = [];
      for (let i = 1; i < knots.length; i++) {
        const [t0, p0, v] = knots[i - 1], [t1, p1] = knots[i];
        this.segs.push(v ? { t0, t1, p0, p1, v } : { t0, t1, p0, p1, c0: track.toClock(p0), c1: track.toClock(p1), launch: i === 1 && p0 <= 0 });
      }
      this.start = knots[0][0]; this.end = knots[knots.length - 1][0];
      this.last = knots[knots.length - 1][1];
    }
    seg(t) { return this.segs[Math.max(0, floorIndex(this.segs.length, (i) => this.segs[i].t0, t))]; }
    progress(t) {
      if (t <= this.start) return this.segs[0].p0;
      if (t >= this.end) return this.last;
      const g = this.seg(t);
      if (g.v) return g.p0 + (g.p1 - g.p0) * g.v.u(t);
      return this.track.fromClock(g.c0 + (g.c1 - g.c0) * share(g, t));
    }
    timeAt(p) { // when it reached this progress; null if it never did
      if (p < this.segs[0].p0 || p > this.last) return null;
      const g = this.segs[Math.max(0, floorIndex(this.segs.length, (i) => this.segs[i].p0, p))];
      if (g.v) return g.v.timeAt(p);
      const k = g.c1 > g.c0 ? (this.track.toClock(p) - g.c0) / (g.c1 - g.c0) : 0;
      if (!g.launch) return g.t0 + k * (g.t1 - g.t0);
      const len = g.t1 - g.t0, a = Math.min(LAUNCH_S, len / 2), e = k * (len - a / 2);
      return g.t0 + (e < a / 2 ? Math.sqrt(2 * a * e) : e + a / 2);
    }
    visit(t) { return this.visits.find((v) => t >= v.enter && t < v.exit) || null; }
  }
  function share(g, t) {
    const len = g.t1 - g.t0, s = t - g.t0;
    if (!g.launch) return s / len;
    const a = Math.min(LAUNCH_S, len / 2);
    return (s < a ? s * s / (2 * a) : s - a / 2) / (len - a / 2);
  }

  class Replay {
    // race: lap-by-car tables (engine.js Race or its data). sim: the race's file in data/sim.
    // real: the race as it happened, when `race` has laps written by drive.js.
    // keep: {car, t, path}: up to time t this car stays where `path` had it.
    constructor(race, sim, real = race, keep = null) {
      this.race = race; this.sim = sim; this.track = sim.track instanceof Track ? sim.track : new Track(sim.track);
      this.total = race.laps_total;
      this.keep = keep; this.simulatedFrom = {}; this.paths = {}; this.stops = [];
      this.setBoxes();
      const timed = sim.pits.map(([car, lap, enter, lane, still]) => ({ car, lap, enter, lane, still }));
      const quick = timed.filter((v) => v.lane < LONG_LANE_S);
      let metres = 0; // along the pit lane
      this.track.pit.x.forEach((x, i, a) => { if (i) metres += Math.hypot(x - a[i - 1], this.track.pit.y[i] - this.track.pit.y[i - 1]); });
      const travel = metres / (this.track.pit.limit_kmh / 3.6) + STOP_LOSS_S;
      this.travel = median(quick.filter((v) => v.still != null).map((v) => v.lane - v.still)) || travel; // lane time without the stop itself
      this.usualLane = median(quick.map((v) => v.lane)) || this.track.pit.lane_s;
      // from entering the lane to crossing the line, when no box is in between; else from the line to leaving
      const lineAt = (v) => { const i = race.laps.indexOf(v.lap); return i < 0 ? null : real.line[v.car] && real.line[v.car][i]; };
      this.before = median(quick.map((v) => lineAt(v) - v.enter)); this.after = median(quick.map((v) => v.enter + v.lane - lineAt(v)));
      for (const car of race.cars) this.addCar(car, race, real, timed.filter((v) => v.car === car));
      this.codes = Object.keys(this.paths);
      this.untimed = race.cars.filter((c) => !this.paths[c]); // out before finishing a lap
      this.t0 = sim.lights; this.flag = this.flagTime();
      this.t1 = Math.max(...this.codes.map((c) => this.paths[c].end));
      this.stops.sort((a, b) => a.enter - b.enter);
      this.stops.forEach((v) => this.describe(v));
    }
    flagTime() {
      const i = this.race.laps.indexOf(this.total);
      const done = this.race.cars.map((c) => this.race.line[c][i]).filter((v) => v != null);
      return done.length ? Math.min(...done) : Infinity;
    }
    // Which box each team uses is not in the data: teams are spread evenly along the garages
    setBoxes() {
      const { enter, exit, line_first: first } = this.track.pit, span = 1 - enter + exit, line = (1 - enter) / span;
      const lo = first ? Math.max(line + 0.05, 0.2) : 0.14, hi = first ? 0.86 : Math.min(line - 0.05, 0.8);
      const teams = [...new Set(Object.values(this.sim.cars).map((c) => c[0]))].sort();
      this.boxes = new Map(teams.map((t, i) => [t, lo + (hi - lo) * (i + 0.5) / teams.length]));
    }
    addCar(car, race, real, timed) {
      const T = this.track, [s1p, s2p] = T.sectors, known = new Map(); // better times over the line than the race tables have
      if (this.sim.line1 && car in this.sim.line1) known.set(1, this.sim.line1[car]);
      for (const [c, l, t] of this.sim.lost || []) if (c === car) known.set(l, t);
      const was = real.line[car] || [], line = race.line[car].map((v, i) => known.get(race.laps[i]) ?? v);
      const from = race === real ? Infinity : race.laps.find((l, i) => race.line[car][i] !== was[i] || !!race.pit_in[car][i] !== !!real.pit_in[car][i]) ?? Infinity;
      if (from < Infinity) this.simulatedFrom[car] = from;
      const slot = this.sim.grid.indexOf(car), knots = [];
      let pinned = 0; // the last knot that must stay
      const push = (t, p, v) => {
        const k = knots[knots.length - 1];
        if (t == null || !isFinite(t) || (k && (t <= k[0] + 0.01 || p <= k[1]))) return false;
        const quick = (a) => (T.toClock(p) - T.toClock(a[1])) / (t - a[0]) > TOO_FAST;
        if (k && quick(k)) { // one of the two times is wrong: drop the last if this one fits without it
          const j = knots.length - 2;
          if (j < 0 || j < pinned || k[2] || knots[j][2] || quick(knots[j])) return false;
          knots.pop();
        }
        knots.push([t, p, v]); return true;
      };
      const visits = [];
      const held = this.keep && this.keep.car === car ? this.keep : null;
      if (held) {
        const at = held.path.progress(held.t);
        for (const k of held.path.knots) if (k[0] < held.t && k[1] < at) knots.push(k);
        for (const v of held.path.visits) if (v.exit <= held.t) { visits.push(v); this.stops.push(v); }
        if (knots.length) pinned = knots.push([held.t, at]) - 1;
      }
      if (!knots.length) push(this.sim.lights, -((slot < 0 ? race.cars.length : slot) * GRID_M + 4) / T.length);
      const lost = [...known].filter(([l]) => !race.laps.includes(l)); // laps the race tables don't have at all
      race.laps.forEach((lap, i) => {
        if (held && line[i] != null && line[i] <= held.t) return;
        while (lost.length && lost[0][0] < lap) { const [l, t] = lost.shift(); push(t, l); }
        const end = line[i], prev = i ? (race.laps[i - 1] === lap - 1 ? line[i - 1] : null) : this.sim.lights, exact = lap < from;
        const s1 = exact && this.sim.s1[car] ? this.sim.s1[car][i] : null, s3 = exact && this.sim.s3[car] ? this.sim.s3[car][i] : null;
        const inPit = visits[visits.length - 1];
        const put = (t, p) => { if (!inPit || t > inPit.exit) push(t, p); };
        if (prev != null && s1 != null) put(prev + s1, lap - 1 + s1p);
        if (end != null && s3 != null) put(end - s3, lap - 1 + s2p);
        const boxed = race.pit_in[car][i];
        let v = exact ? timed.find((q) => q.lap === lap) : null;
        if (v && end != null && (v.enter > end + 5 || (prev != null && v.enter < prev - 5) || (v.enter + v.lane < end - 5 && v.lane > LONG_LANE_S))) { // stamped wrongly
          v = { ...v, enter: this.track.pit.line_first ? end - (this.before ?? 2) : end + (this.after ?? 2) - v.lane };
        }
        if (!v && boxed && end != null) {
          const enter = this.track.pit.line_first ? end - (this.before ?? 2) : end + (this.after ?? 2) - this.usualLane;
          v = { car, lap, enter, lane: this.usualLane, still: null, guessed: true };
        }
        if (v && held && !exact) v.enter = Math.max(v.enter, held.t + 0.5);
        if (v) {
          const team = (this.sim.cars[car] || [])[0], spare = v.lane - this.travel, known = v.still != null && v.still < v.lane;
          const kind = v.lane >= LONG_LANE_S ? "long" : !known && spare < THROUGH_S ? "through" : "stop";
          const still = kind === "through" ? 0 : known && kind === "stop" ? v.still : Math.max(1.8, spare);
          const w = new Visit({ ...v, kind, still, stillKnown: known, simulated: !exact, box: this.boxes.get(team) ?? 0.5 }, T);
          if (push(w.enter, w.p0, w)) {
            knots.push([w.exit, w.p1]); visits.push(w); this.stops.push(w);
            return; // the line is crossed inside the lane
          }
        }
        put(end, lap);
      });
      if (knots.length < 2) return;
      this.paths[car] = new Path(T, knots, visits);
    }
    status(car, t) { // "grid", "racing", "finished" or "out"
      const p = this.paths[car];
      if (t < p.start) return "grid";
      if (t < p.end) return "racing";
      return p.end >= this.flag - 0.01 ? "finished" : "out";
    }
    lap(t) { return Math.max(1, Math.min(this.total, Math.floor(Math.max(...this.codes.map((c) => this.paths[c].progress(t)))) + 1)); }
    lapStart(lap) { return Math.min(...this.codes.map((c) => this.paths[c].timeAt(lap - 1) ?? Infinity)); }
    neutral(t) { const n = this.sim.neutral.find(([a, b]) => t >= a && t < b); return n ? n[2] : null; }
    // Running order: progress, then who finished first. gap: seconds since the leader was at this spot
    order(t) {
      const rows = this.codes.map((car) => {
        const path = this.paths[car];
        return { car, p: path.progress(t), end: path.end, status: this.status(car, t), visit: path.visit(t) };
      });
      const live = (r) => r.status !== "out";
      rows.sort((a, b) => live(b) - live(a) || (a.status === "finished" && b.status === "finished"
        ? Math.floor(b.p + 1e-6) - Math.floor(a.p + 1e-6) || a.end - b.end : b.p - a.p));
      const lead = this.paths[rows[0].car];
      rows.forEach((r, i) => {
        r.pos = i + 1;
        const at = (path) => (r.status === "finished" ? r.end - (path.timeAt(r.p) ?? r.end) : t - (path.timeAt(Math.max(r.p, path.segs[0].p0)) ?? t));
        r.gap = i ? at(lead) : 0;
        r.interval = i && live(r) ? at(this.paths[rows[i - 1].car]) : 0;
        r.down = Math.max(0, Math.floor(rows[0].p - r.p));
      });
      return rows;
    }
    // Cars nearest on the road to progress p, whatever lap they are on: [car, seconds], + is ahead
    around(p, t, skip = []) {
      const T = this.track, here = T.toClock(p - Math.floor(p)), out = [];
      for (const car of this.codes) {
        if (skip.includes(car) || this.status(car, t) !== "racing" || this.paths[car].visit(t)) continue;
        const q = this.paths[car].progress(t);
        let d = T.toClock(q - Math.floor(q)) - here;
        d -= Math.round(d / T.lapS) * T.lapS;
        out.push([car, d]);
      }
      return out.sort((a, b) => a[1] - b[1]);
    }
    // Seconds a stop costs by the time we leave the lane, at racing speed. From the stops so far
    // in this race once there are three, before that from what is usual at this circuit.
    stopCost(t) {
      const { enter, exit, lane_s: usual } = this.track.pit, T = this.track;
      const so = this.stops.filter((v) => v.kind === "stop" && v.exit <= t && !this.neutral(v.enter)).map((v) => v.lane);
      return (so.length > 2 ? median(so) : usual) - T.toClock(exit) + T.toClock(enter - 1);
    }
    // The set a car is on: the tables change it on the in-lap or the out-lap, the car in its box
    tyre(car, t) {
      const r = this.race, L = Math.max(1, Math.floor(this.paths[car].progress(t) + 1e-6) + 1);
      const v = this.paths[car].visits.find((q) => q.kind !== "through" && t < (q.halt + q.go) / 2 && (L === q.lap || L === q.lap + 1));
      const row = (l) => { const i = r.laps.indexOf(Math.min(l, r.lastLap(car, r.laps_total))); return i < 0 ? [null, null] : [r.compound[car][i], r.age[car][i]]; };
      if (!v || (L === v.lap && !v.early)) return row(L);
      const old = row(v.early ? v.lap - 1 : v.lap), more = L - (v.early ? v.lap - 1 : v.lap);
      return [old[0], old[1] == null ? null : old[1] + more];
    }
    // Where a car would be if it had already lost `loss` seconds in the pits:
    // the place on the road it passed that long ago.
    rejoin(car, t, loss) {
      const path = this.paths[car];
      if (t - loss <= path.start || this.status(car, t) !== "racing") return null;
      const p = path.progress(t - loss), near = this.around(p, t, [car]);
      const ahead = near.filter((n) => n[1] >= 0)[0] || null, behind = near.filter((n) => n[1] < 0).pop() || null;
      const place = 1 + this.codes.filter((c) => c !== car && this.status(c, t) !== "out" && this.paths[c].progress(t) > p).length;
      return { p, ahead, behind, place };
    }
    describe(v) { // what the stop did to its place, and who it came out between
      const at = (t) => this.order(t).find((r) => r.car === v.car).pos;
      v.from = at(v.enter); v.to = at(v.exit);
      const near = this.around(this.paths[v.car].progress(v.exit), v.exit, [v.car]);
      v.ahead = near.filter((n) => n[1] >= 0)[0] || null; v.behind = near.filter((n) => n[1] < 0).pop() || null;
      const i = this.race.laps.indexOf(v.lap), row = (k, j) => this.race[k][v.car][j];
      const set = (j) => [row("compound", j) ?? null, row("age", j) ?? null];
      v.early = i > 0 && row("age", i) != null && row("age", i) < row("age", i - 1); // the new set is already on the in-lap's row
      v.off = set(v.early ? i - 1 : i); v.on = set(v.early ? i : i + 1);
    }
  }

  const api = { Track, Replay, trim, median, LONG_LANE_S };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.PitwallSim = api;
})(typeof window !== "undefined" ? window : globalThis);
