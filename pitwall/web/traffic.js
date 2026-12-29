// The whole-field engine in JavaScript: a port of traffic.py on top of engine.js.
// Python stays the source of truth; test_pitwall.py checks the two make the same calls.
// Works in a web worker or page (window.PitwallField) and in Node (module.exports).
(function (root) {
  "use strict";
  const E = typeof module !== "undefined" && module.exports ? require("./engine.js") : root.Pitwall;
  const { DRY, FOLLOW_S, LAP_NOISE_S, STOP_MARGIN, phi, sigmoid, gain, median } = E;

  const REACH_S = 8, MAX_QUEUE = 6, QUEUE_LAPS = 6, RACING_S = 15, COVER_S = 5, NEVER = 0, MAX_TRAIN = 10;
  const RATIONAL = 5; // beta of the near-Nash rivals, as in run.py
  const clip = (x, lo, hi) => Math.max(lo, Math.min(hi, x));
  const sum = (a) => { let s = 0; for (const x of a) s += x; return s; };
  const argmin = (a) => { let k = 0; for (let i = 1; i < a.length; i++) if (a[i] < a[k]) k = i; return k; };

  // ---------------------------------------------------------------- the queue
  // Expected seconds lost clearing cars one at a time. cars: [{gap, slower, fresher, boxes}],
  // nearest first; boxes(lap) = P(that car boxes on that lap).
  function queueSeconds(cars, passA, passB) {
    const M = cars.length;
    let prob = new Float64Array(M + 1), lost = new Float64Array(M + 1);
    prob[0] = 1;
    for (let lap = 0; lap < QUEUE_LAPS; lap++) {
      const np = new Float64Array(M + 1), nl = new Float64Array(M + 1);
      np[M] = prob[M]; nl[M] = lost[M];
      for (let m = 0; m < M; m++) {
        const pr = prob[m], c = cars[m], sofar = lost[m] / Math.max(pr, 1e-12);
        const gap = c.gap + sofar - (lap + 1) * c.slower, gone = c.boxes(lap);
        let hold = 0, clear = gone;
        if (gap < FOLLOW_S / 2) {
          const h = sigmoid(passA + passB * clip(c.fresher, -15, 15) / 10);
          hold = Math.min(FOLLOW_S / 2 - gap, Math.max(c.slower, 0)) * (1 - gone);
          clear = 1 - (1 - h) * (1 - gone);
        }
        const after = pr * (sofar + hold);
        np[m] += pr * (1 - clear); nl[m] += after * (1 - clear);
        np[m + 1] += pr * clear; nl[m + 1] += after * clear;
      }
      prob = np; lost = nl;
    }
    return sum(lost);
  }

  // ---------------------------------------------------------------- stop-lap distributions
  function hazardToDist(h) {
    const out = new Float64Array(h.length);
    let alive = 1;
    for (let i = 0; i < h.length; i++) { out[i] = i === h.length - 1 ? alive : alive * h[i]; alive *= 1 - h[i]; }
    return out;
  }
  function distToHazard(d) {
    const out = new Float64Array(d.length);
    let before = 0;
    for (let i = 0; i < d.length; i++) { out[i] = clip(d[i] / Math.max(1 - before, 1e-12), 0, 1); before += d[i]; }
    return out;
  }
  // prior * exp(beta * gamma^k * (places - average)) over the entries in `stops`, total unchanged
  function tilt(prior, places, stops, beta, gamma) {
    const n = prior.length, out = Float64Array.from(prior);
    let total = 0, avg = 0, top = -Infinity, w = 0;
    for (let i = 0; i < n; i++) if (stops[i]) { total += prior[i]; avg += prior[i] * places[i]; }
    if (!(total > 0)) return out;
    avg /= total;
    const z = new Float64Array(n);
    for (let i = 0; i < n; i++) if (stops[i] && prior[i] > 0) { z[i] = beta * (places[i] - avg) * gamma ** i; top = Math.max(top, z[i]); }
    for (let i = 0; i < n; i++) if (stops[i]) { out[i] = prior[i] > 0 ? prior[i] * Math.exp(z[i] - top) : 0; w += out[i]; }
    for (let i = 0; i < n; i++) if (stops[i]) out[i] *= total / w;
    return out;
  }

  // ---------------------------------------------------------------- the game at one lap
  class Game {
    constructor(race, t, p) {
      this.race = race; this.t = t; this.p = p; this.last = race.laps_total - 1;
      this.flag = race.neutral[race.idx.get(t)] ? "SC" : null;
      this.loss = p.loss(race.circuit);
      this.passA = race.circuit in p.pass_a ? p.pass_a[race.circuit] : p.pass_a_default;
      this.longest = Math.max(...DRY.map((c) => E.liveNorm(race, p, c, t)));
      this.offset = E.fieldOffset(race, p, t);
      this.field = E.fieldAt(race, t);
      this.players = new Map();
      // laps in a row under a safety car (or VSC), and who boxed at the end of this one
      this.neutralRun = 0;
      while (race.neutral[race.idx.get(t - this.neutralRun)]) this.neutralRun++;
      this.boxed = race.running(t).filter((c) => race.at("pit_in", t, c) && race.has(c, t - 1));
      for (const c of race.running(t)) {
        const s = E.carState(race, c, t, p);
        if (s) this.players.set(c, this.player(s));
      }
      this.costs = new Map(); this.grids = new Map(); this.near = new Map(); this.stay = new Map();
    }

    // P(it boxes at the end of lap t+1+k | it has not yet), for a car owing a stop.
    // A safety car or a neighbour that just boxed moves the next lap only.
    hazard(s, k) {
      if (!s.fixed) {
        const near = this.boxedNear(s), must = this.race.compoundsUsed(s.code, this.t).size < 2 && !s.stops.length;
        s.fixed = { norm: E.liveNorm(this.race, this.p, s.compound, this.t), must, behind: near[0], ahead: near[1] };
      }
      const { norm, must, behind, ahead } = s.fixed, b = this.p.react_beta, left = this.race.laps_total - this.t;
      let z = b.one + b.worn * Math.min((s.age + k) / norm, 1) + b.offset * this.offset
        + b.short * clip((s.age - 1 + left) / norm - 1, 0, 0.3) / 0.3 + (left - k < 8 ? b.late : 0) + (must ? b.must : 0);
      if (k === 0) z += (this.neutralRun === 1 ? b.sc_new : 0) + (this.neutralRun === 2 ? b.sc_2nd : 0) + (behind ? b.undercut : 0) + (ahead ? b.ahead_boxed : 0);
      return sigmoid(z);
    }
    // Did a car close behind, or close ahead, box at the end of this lap?
    boxedNear(s) {
      const c = s.code, t = this.t;
      if (s.age < 5 || !this.race.has(c, t - 1)) return [false, false];
      const gaps = this.boxed.filter((o) => o !== c).map((o) => this.race.gap(o, c, t - 1));
      return [gaps.some((g) => g > 0 && g < COVER_S), gaps.some((g) => g > -COVER_S && g <= 0)];
    }
    // P(a car whose tyres look too old for the distance stops again, rather than nursing them)
    extraStop(s, norm) {
      const left = this.race.laps_total - this.t, b = this.p.extra_beta;
      return sigmoid(b[0] + b[1] * (s.compound === "?" ? left / this.longest : (s.age - 1 + left) / norm) + b[2] * Math.log(left));
    }

    player(s) {
      const norm = E.liveNorm(this.race, this.p, s.compound, this.t);
      const make = (laps, prior) => ({ state: s, laps, prior, norm, stops: laps.map((l) => l !== NEVER) });
      if (!s.needs_stop) return make([NEVER], Float64Array.of(1));
      const laps = [], h = [];
      for (let l = this.t + 1; l <= this.last; l++) { laps.push(l); h.push(this.hazard(s, l - this.t - 1)); }
      if (this.race.compoundsUsed(s.code, this.t).size < 2 && !s.stops.length) return make(laps, hazardToDist(h));
      // Some cars just stretch old tyres to the flag. The next lap keeps its own chance; the later
      // ones share what is left of the chance of any stop.
      laps.push(NEVER); h.push(1);
      const q = hazardToDist(h), n = q.length - 1, later = Math.max(this.extraStop(s, norm) - q[0], 0), was = Math.max(sum(q.slice(1, n)), 1e-12);
      for (let i = 1; i < n; i++) q[i] *= later / was;
      q[n] = 1 - sum(q.slice(0, n));
      return make(laps, q);
    }

    gap(a, b) {
      const out = (1 - this.p.inLapShare(this.race.circuit)) * this.loss;
      const j = (c) => (this.players.get(c).state.just_boxed ? 1 : 0);
      return this.race.gap(a, b, this.t) + out * (j(a) - j(b));
    }
    netGap(a, b) {
      const owes = (c) => { const pl = this.players.get(c); return sum(pl.prior.filter((_, i) => pl.stops[i])); };
      return this.gap(a, b) + this.loss * (owes(a) - owes(b));
    }
    racing(car) {
      if (!this.near.has(car)) {
        const all = [...this.players.keys()].filter((o) => o !== car).map((o) => [Math.abs(this.netGap(car, o)), o]);
        all.sort((x, y) => x[0] - y[0] || (x[1] < y[1] ? -1 : 1));
        this.near.set(car, all.filter((x) => x[0] < RACING_S).map((x) => x[1]));
      }
      return this.near.get(car);
    }

    lossAt(lap) { return lap === this.t + 1 ? this.p.loss(this.race.circuit, this.flag) : this.loss; }
    owed(lap) {
      if (lap === NEVER) return 0;
      const b = this.p.again_beta;
      return this.p.again_cost * this.loss * sigmoid(b[0] + b[1] * (this.race.laps_total - lap) / this.longest);
    }

    // Cars around the point where `car` rejoins from a stop at the end of `lap`: [name, s ahead]
    road(car, lap, shift = 0) {
      const own = this.race.at("line", this.t, car) + (lap + 1 - this.t) * this.field.get(car)[3] + this.lossAt(lap) + shift;
      const out = [];
      for (const [c, f] of this.field) if (c !== car) { const d = own - f[1]; out.push([c, d - Math.floor(d / f[3]) * f[3]]); }
      return out;
    }

    traffic(car, ignore = null) {
      const key = car + "|" + (ignore || "");
      if (this.costs.has(key)) return this.costs.get(key);
      const pl = this.players.get(car), p = this.p, t = this.t;
      const out = new Float64Array(pl.laps.length);
      if (this.field.has(car)) {
        if (!pl.roads) { // every queue it could meet: [stop][node] -> cars, nearest first
          pl.roads = pl.laps.map((lap) => (lap === NEVER ? [] : p.gh.map(([x]) =>
            this.road(car, lap, p.rejoin_sd * x).filter((q) => q[1] <= REACH_S).sort((a, b) => a[1] - b[1]))));
          pl.meets = new Set(pl.roads.flat(2).map((q) => q[0]));
        }
        if (ignore && !pl.meets.has(ignore)) return this.traffic(car);
        pl.laps.forEach((lap, i) => {
          if (lap === NEVER) return;
          const wait = lap - t - 1, fresh = pl.state.pace - p.fresh(this.race.circuit, pl.state.age + wait);
          let cost = 0;
          pl.roads[i].forEach((q, k) => {
            const cars = q.filter((c) => c[0] !== ignore).slice(0, MAX_QUEUE).map(([c, gap]) => {
              const f = this.field.get(c);
              return { gap, slower: f[2] - fresh, fresher: f[4] + wait + 1, boxes: this.leaving(c, wait) };
            });
            if (cars.length) cost += p.gh[k][1] * queueSeconds(cars, this.passA, p.pass_b);
          });
          out[i] = p.traffic_price * cost * Math.min(1, (this.last - lap) / QUEUE_LAPS);
        });
      }
      this.costs.set(key, out);
      return out;
    }

    // P(car boxes on a lap of our queue), the first lap including "already gone"
    leaving(car, wait) {
      const pl = this.players.get(car);
      if (!pl || !pl.stops[0]) return () => 0;
      if (!pl.leave) {
        pl.leave = []; pl.gone = [0];
        for (let k = 0; k < this.last - this.t + QUEUE_LAPS + 2; k++) {
          pl.leave.push(this.hazard(pl.state, k));
          pl.gone.push(1 - (1 - pl.gone[k]) * (1 - pl.leave[k]));
        }
      }
      return (lap) => (lap ? pl.leave[wait + lap] : 1 - (1 - pl.gone[wait]) * (1 - pl.leave[wait]));
    }

    rejoin(car) {
      const pl = this.players.get(car), race = this.race, t = this.t;
      if (!this.field.has(car) || !pl.stops[0]) return null;
      const road = this.road(car, pl.laps[0]).sort((a, b) => a[1] - b[1]);
      const own = race.at("line", t, car) + 2 * this.field.get(car)[3] + this.lossAt(pl.laps[0]);
      const sd = Math.hypot(this.p.rejoin_sd, LAP_NOISE_S), jumpers = [];
      for (const [c, f] of this.field) {
        if (c === car || !race.has(c, t) || !(race.at("line", t, c) > race.at("line", t, car))) continue;
        const o = this.players.get(c);
        let stays = 1;
        for (let k = 0; k < 2 && k < o.laps.length; k++) if (o.stops[k]) stays -= o.prior[k];
        jumpers.push([c, stays * phi(-(f[1] + (t + 2 - f[0]) * f[3] - own) / sd)]);
      }
      return { jumped_by: sum(jumpers.map((j) => j[1])), jumpers,
        queue: road.filter((q) => q[1] <= REACH_S).slice(0, MAX_QUEUE),
        // for the picture only: cars that will be close behind
        behind: road.map(([c, a]) => [c, this.field.get(c)[3] - a]).filter((q) => q[1] <= REACH_S).sort((a, b) => a[1] - b[1]),
        cost: this.traffic(car)[0] };
    }

    // P(still behind after n laps spent close), by tyre difference
    stayTable(fresher, k0) {
      const f = clip(fresher, -15, 15), key = f + "|" + k0;
      if (!this.stay.has(key)) {
        const n = this.race.laps_total + 2, out = new Float64Array(n + 1), k = this.p.pass_kappa;
        const h = sigmoid(this.passA + this.p.pass_b * f / 10);
        out[0] = 1;
        for (let i = 0; i < n; i++) out[i + 1] = out[i] * (1 - h * k / (k + k0 + i));
        this.stay.set(key, out);
      }
      return this.stay.get(key);
    }

    pAhead(G, sd, left, pace, fresher, followed) {
      const z = G / sd, lead = phi(-z), p = this.p;
      const pdf = Math.exp(-0.5 * z * z) / Math.sqrt(2 * Math.PI);
      const leadBy = lead > 1e-9 ? -G + sd * pdf / Math.max(lead, 1e-9) : 0;
      const trailBy = lead < 1 - 1e-9 ? G + sd * pdf / Math.max(1 - lead, 1e-9) : 0;
      const passes = (margin, closing, fr, k0) => {
        const close = margin <= FOLLOW_S;
        if (!close && closing <= 0) return 0;
        const n = left - (close ? 0 : Math.ceil((margin - FOLLOW_S) / closing));
        return n > 0 ? 1 - this.stayTable(fr, close ? k0 : 0)[n] : 0;
      };
      let lose = 0, take = 0;
      for (const [x, w] of p.gh) {
        const pa = pace + p.sigma_base * x;
        lose += w * passes(leadBy, pa, -fresher, G < 0 ? followed : 0);
        take += w * passes(trailBy, -pa, fresher, G > 0 ? followed : 0);
      }
      return (1 - p.incident) * (lead * (1 - lose) + (1 - lead) * take) + p.incident * 0.5;
    }

    // Pull both pace gaps towards what the two cars showed in earlier races this season
    withForm(a, b, pi, base) {
      const race = this.race, p = this.p, t = this.t, form = race.form || {}, fa = form[a], fb = form[b];
      if (!fa || !fb) return [pi, base];
      const races = Math.min(fa[1], fb[1]), weight = p.form_laps * races / (races + 1), lapS = this.field.has(a) ? this.field.get(a)[3] : 90;
      const A = this.players.get(a).state, B = this.players.get(b).state, before = (s, l) => s.stops.filter((x) => x < l).length;
      const inB = new Set(race.clean(b, t).map((q) => q[0]));
      let n = race.clean(a, t).filter(([l]) => inB.has(l) && before(A, l) === before(B, l)).length;
      n = n >= 3 ? n : 2;
      base = (n * base + weight * (fa[0] - fb[0]) * lapS / 90) / (n + weight);
      if (A.stops.length === B.stops.length) pi = (5 * pi + p.form_laps * (base + p.wearAt(race.circuit) * (A.age - B.age))) / (5 + p.form_laps);
      return [pi, base];
    }

    facts(a, b) {
      const race = this.race, p = this.p, t = this.t, A = this.players.get(a).state, B = this.players.get(b).state;
      let pi = E.paceGap(race, a, b, t, p, A, B);
      let base = E.basePaceGap(race, a, b, t, p);
      if (base == null) {
        base = pi - p.wearAt(race.circuit) * (A.age - B.age);
        if (A.needs_stop && !B.needs_stop) base -= p.fresh(race.circuit, A.age);
        else if (B.needs_stop && !A.needs_stop) base += p.fresh(race.circuit, B.age);
      }
      [pi, base] = this.withForm(a, b, pi, base);
      return { pi, base, g: this.gap(a, b), followed: E.followingLaps(race, a, b, t),
        dA: p.fresh(race.circuit, A.age), dB: p.fresh(race.circuit, B.age), wear: p.wearAt(race.circuit) };
    }

    // P(a ahead of b at the flag) for a's i-th and b's j-th stop choice
    cell(A, B, f, i, j, costA, costB) {
      const t = this.t, p = this.p, sa = A.laps[i], sb = B.laps[j], boxA = A.stops[i], boxB = B.stops[j];
      const end = Math.max(boxA ? sa : t - 1, boxB ? sb : t - 1) + 1;
      const first = Math.min(boxA ? sa : end, boxB ? sb : end);
      const sd = !boxA && !boxB ? LAP_NOISE_S : Math.hypot(p.sigma0, p.sigma_pace * Math.max(end - first + 1, 1));
      const G = f.g + f.pi * (end - t) - (boxA ? gain(f.dA, end - sa - 1, p.fresh_fade) : 0) + (boxB ? gain(f.dB, end - sb - 1, p.fresh_fade) : 0)
        + (boxA ? this.lossAt(sa) + costA + this.owed(sa) : 0) - (boxB ? this.lossAt(sb) + costB + this.owed(sb) : 0);
      const ageA = boxA ? end - sa : A.state.age + end - t - 1, ageB = boxB ? end - sb : B.state.age + end - t - 1;
      return this.pAhead(G, sd, this.race.laps_total - end, f.base + f.wear * (ageA - ageB), ageB - ageA, boxA || boxB ? 0 : f.followed);
    }

    // Row-major grid for the pair as first asked for; `flip` says it is stored for (b, a)
    grid(a, b) {
      if (this.grids.has(a + "|" + b)) return { ...this.grids.get(a + "|" + b), flip: false };
      if (this.grids.has(b + "|" + a)) return { ...this.grids.get(b + "|" + a), flip: true };
      const A = this.players.get(a), B = this.players.get(b), f = this.facts(a, b);
      const ta = this.traffic(a, b), tb = this.traffic(b, a), n = A.laps.length, m = B.laps.length;
      const v = new Float64Array(n * m);
      for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) v[i * m + j] = this.cell(A, B, f, i, j, ta[i], tb[j]);
      const out = { v, n, m, f };
      this.grids.set(a + "|" + b, out);
      return { ...out, flip: false };
    }
    // P(a beats b) for each of a's choices while b plays `q`
    beats(a, b, q) {
      const { v, n, m, flip } = this.grid(a, b);
      if (!flip) { const out = new Float64Array(n); for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) out[i] += v[i * m + j] * q[j]; return out; }
      const out = new Float64Array(m);
      for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) out[j] += (1 - v[i * m + j]) * q[i];
      return out;
    }
    places(car, play) {
      const out = new Float64Array(this.players.get(car).laps.length);
      for (const o of this.racing(car)) this.beats(car, o, play.get(o)).forEach((x, i) => (out[i] += x));
      return out;
    }

    equilibrium(beta, gamma, tol = 1e-6, iters = 500) {
      let play = new Map([...this.players].map(([c, pl]) => [c, pl.prior]));
      for (let k = 0; k < (beta ? iters : 0); k++) {
        let worst = 0;
        const next = new Map();
        for (const [c, pl] of this.players) {
          const old = play.get(c);
          if (!pl.stops[0]) { next.set(c, old); continue; }
          const reply = tilt(pl.prior, this.places(c, play), pl.stops, beta, gamma);
          for (let i = 0; i < reply.length; i++) { worst = Math.max(worst, Math.abs(reply[i] - old[i])); reply[i] = 0.5 * (reply[i] + old[i]); }
          next.set(c, reply);
        }
        play = next;
        if (worst < tol) break;
      }
      return play;
    }

    reply(rival, us, i, play, beta, gamma) {
      const R = this.players.get(rival), U = this.players.get(us), eq = play.get(rival);
      if (U.laps[i] === NEVER) return eq;
      const after = R.laps.map((l, k) => R.stops[k] && l > U.laps[i]);
      const k = after.indexOf(true);
      if (k < 0 || !(sum(eq.filter((_, j) => after[j])) > 0)) return eq;
      const h = distToHazard(R.prior), g = this.gap(us, rival);
      if (Math.abs(g) < COVER_S && k < h.length - 1 && R.state.age + k >= 5 && h[k] > 0 && h[k] < 1)
        h[k] = sigmoid(Math.log(h[k] / (1 - h[k])) + this.p.react_beta[g > 0 ? "undercut" : "ahead_boxed"]);
      const one = new Float64Array(U.laps.length); one[i] = 1;
      let fresh = hazardToDist(h);
      if (beta) fresh = tilt(fresh, this.places(rival, new Map(play).set(us, one)), after, beta, gamma);
      const later = after.map((x, j) => x || !R.stops[j]);
      let was = 0, now = 0;
      later.forEach((x, j) => { if (x) { was += eq[j]; now += fresh[j]; } });
      return eq.map((x, j) => (later[j] ? fresh[j] * was / now : x));
    }

    trainCost(car, n) {
      if (!n) return 0;
      const pl = this.players.get(car), f = [...this.field.values()];
      const pace = median(f.map((x) => x[2])), age = median(f.map((x) => x[4]));
      const slower = pace - (pl.state.pace - this.p.fresh(this.race.circuit, pl.state.age));
      const cars = Array.from({ length: n }, (_, i) => ({ gap: i + 1, slower, fresher: age + 1, boxes: () => 0 }));
      return this.p.traffic_price * queueSeconds(cars, this.passA, this.p.pass_b);
    }
  }

  // ---------------------------------------------------------------- decision (FieldEngine)
  function call(d) {
    if (!d.laps.length) return ["RUN TO THE FLAG", "no stop left to make"];
    if (d.laps.length > 1 && d.stay_finish - d.finish[0] < STOP_MARGIN)
      return ["STAY OUT", `best lap to box now looks like ${d.laps[1 + argmin(d.finish.slice(1))]}`];
    if (d.age < 3) return ["STAY OUT", "the tyres are new"];
    return ["BOX THIS LAP", "worth more places than waiting"];
  }
  // The optional hard rule: never box if more cars than `limit` would jump us
  function capped(d, limit) {
    if (limit == null || d.call !== "BOX THIS LAP" || !d.rejoin || d.rejoin.jumped_by <= limit) return [d.call, d.why];
    return ["STAY OUT", `${d.rejoin.jumped_by.toFixed(1)} cars would jump us, over your limit of ${limit}`];
  }

  function solve(game, us, beta, gamma) {
    const pl = game.players.get(us), play = game.equilibrium(beta, gamma), rivals = game.racing(us);
    let fixed = 1;
    for (const o of game.players.keys()) if (o !== us && !rivals.includes(o) && game.netGap(us, o) > 0) fixed++;
    const n = Math.max(pl.stops.filter(Boolean).length, 1);
    const replies = [], finish = [], beat = [];
    for (let i = 0; i < n; i++) {
      replies.push(new Map(rivals.map((o) => [o, game.reply(o, us, i, play, beta, gamma)])));
      beat.push(rivals.map((o) => {
        const q = replies[i].get(o), { v, m, n: rows, flip } = game.grid(us, o);
        let x = 0;
        if (!flip) for (let j = 0; j < m; j++) x += v[i * m + j] * q[j];
        else for (let j = 0; j < rows; j++) x += (1 - v[j * m + i]) * q[j];
        return x;
      }));
      finish.push(fixed + rivals.length - sum(beat[i]));
    }
    const best = argmin(finish);
    const d = { lap: game.t, laps_total: game.race.laps_total, position: game.race.order(game.t).indexOf(us) + 1,
      compound: pl.state.compound, age: pl.state.age, laps: pl.laps.filter((l) => l !== NEVER), finish,
      stay_finish: n > 1 ? Math.min(...finish.slice(1)) : finish[0],
      rivals: rivals.map((o, k) => [o, game.players.get(o).stops[0] ? play.get(o)[0] : 0, beat[best][k]]) };
    [d.call, d.why] = call(d);
    return { d, replies, base: fixed + rivals.length };
  }

  // One call for `us` against everybody at the end of lap t
  function decide(race, us, p, t, beta = p.nash_beta, gamma = p.nash_gamma) {
    if (t >= race.laps_total - 1 || !race.has(us, t)) return null;
    const game = new Game(race, t, p);
    if (!game.players.has(us)) return null;
    const { d, replies, base } = solve(game, us, beta, gamma);
    d.rejoin = game.rejoin(us);
    d.max_train = null;
    if (d.finish.length > 1) {
      const A = game.players.get(us);
      const worth = (cars) => {
        const cost = game.trainCost(us, cars);
        let won = 0;
        for (const [o, q] of replies[0]) {
          const B = game.players.get(o), f = game.facts(us, o), tb = game.traffic(o, us);
          for (let j = 0; j < q.length; j++) if (q[j] > 0) won += q[j] * game.cell(A, B, f, 0, j, cost, tb[j]);
        }
        return d.stay_finish - (base - won) >= STOP_MARGIN;
      };
      if (worth(0)) {
        let lo = 0, hi = MAX_TRAIN + 1;
        while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (worth(mid)) lo = mid; else hi = mid; }
        d.max_train = lo;
      }
    }
    const nash = solve(game, us, RATIONAL, gamma).d;
    d.nash = { call: nash.call, why: nash.why, finish: nash.finish[0], stay_finish: nash.stay_finish };
    return d;
  }

  // P(each car boxes at the end of the next lap), for cars that still owe a stop: Map car -> chance
  function nextStops(race, t, p) {
    const g = new Game(race, t, p);
    return new Map([...g.players].filter(([, pl]) => pl.stops[0]).map(([c, pl]) => [c, pl.prior[0]]));
  }

  const api = { Game, decide, nextStops, COVER_S, capped, queueSeconds, MAX_TRAIN, REACH_S, RATIONAL };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.PitwallField = api;
})(typeof window !== "undefined" ? window : globalThis);
