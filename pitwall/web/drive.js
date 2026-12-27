// Log your own stops: given what our car did in the pits, write the race it would have had.
// Out comes a race in the same shape as the data files, so both engines read it like a real one.
// Laps stay real until the first stop that differs from the real car's; from there they are simulated.
// Every other car keeps its real laps: nobody reacts to us.
// Works in the browser (window.PitwallDrive) and in Node (module.exports).
(function (root) {
  "use strict";
  const E = typeof module !== "undefined" && module.exports ? require("./engine.js") : root.Pitwall;
  const { DRY, FUEL_S_PER_LAP, NEUTRAL_RATIO, median } = E;
  const TABLES = ["line", "y", "age", "compound", "pit_in", "pit_out"];
  const OUTLIER_S = 3;      // slower than us by more than this on a lap: something went wrong
  const BEHIND_S = 0.5;     // how close we sit behind a car we cannot pass
  const RED_FLAG_S = 300;   // two cars with a lap this long: the race was stopped, and tyres are free

  // Seconds a lap is slower than on a new set, at this tyre age. Past the last knot, keep the last slope.
  function tyreTime(curve, age) {
    let k = 1;
    while (k < curve.length - 1 && age > curve[k][0]) k++;
    const [a0, t0] = curve[k - 1], [a1, t1] = curve[k];
    return Math.max(0, t0 + (t1 - t0) * (age - a0) / (a1 - a0));
  }

  // When the leader takes the flag: nobody starts another lap after that
  function flagTime(race) {
    const last = race.order(race.laps_total)[0];
    return last ? race.at("line", race.laps_total, last) : Infinity;
  }

  function redFlag(race, lap) {
    const cars = race.cars.filter((c) => race.has(c, lap) && race.has(c, lap - 1));
    return cars.filter((c) => race.at("line", lap, c) - race.at("line", lap - 1, c) > RED_FLAG_S).length >= 2;
  }

  // Laps the real car stopped on, leaving out free tyre changes under a red flag
  const realStops = (race, us) => race.stopLaps(us, race.laps_total).filter((l) => !redFlag(race, l));

  // stops: Map lap -> compound fitted, every stop our car makes. Returns {race, from}: `from` is the
  // first simulated lap, null if our stops are the real ones.
  function drive(real, us, stops, p) {
    const T = real.laps_total, did = new Set(realStops(real, us));
    const next = (l) => real.at("compound", l + 1, us);
    const differs = (l) => stops.has(l) !== did.has(l) || (stops.has(l) && next(l) != null && stops.get(l) !== next(l));
    let from = real.laps.find((l) => l > 1 && differs(l));
    while (from > 1 && !real.has(us, from - 1)) from--; // a hole in the data: start from the last lap we know
    if (!(from > 1)) return { race: real, from: null };

    const data = { year: real.year, circuit: real.circuit, laps_total: T, laps: real.laps, cars: real.cars, neutral: real.neutral };
    for (const k of TABLES) data[k] = { ...real[k], [us]: real[k][us].slice() };
    const put = (lap, row) => { const i = real.idx.get(lap); for (const k of TABLES) data[k][us][i] = row[k]; };

    // our car's own pace on each lap, as if on new tyres
    const clean = real.clean(us, T).map(([l, y]) => [l, y - tyreTime(p.tyre_curve, real.at("age", l, us))]);
    const exact = new Map(clean);
    const pace = (lap) => exact.get(lap) ??
      median([...clean].sort((a, b) => Math.abs(a[0] - lap) - Math.abs(b[0] - lap)).slice(0, 5).map((q) => q[1]));

    const loss = p.loss(real.circuit), share = p.inLapShare(real.circuit), end = flagTime(real);
    const pitting = (c, l) => real.at("pit_in", l, c) || real.at("pit_out", l, c);
    // seconds the pits cost another car on this lap, to know its lap without the stop
    const pitCost = (c, l) => {
      const cost = (k) => loss * (real.neutral[real.idx.get(k)] ? NEUTRAL_RATIO.SC : 1);
      return (real.at("pit_in", l, c) ? cost(l) * share : 0) + (real.at("pit_out", l, c) ? cost(l - 1) * (1 - share) : 0);
    };
    const lapTime = (c, l) => real.at("line", l, c) - real.at("line", l - 1, c);
    const typical = median(real.laps.slice(1).map((l) => median(real.cars.map((c) => lapTime(c, l)))));
    const stuck = new Map(); // car ahead -> [laps spent behind it, chance we are still behind]
    let now = real.at("line", from - 1, us), age = real.at("age", from - 1, us) + 1, compound = real.at("compound", from - 1, us);
    let owed = 0, old = 0; // pit loss still to pay on the out-lap; it is measured against the old set's pace

    for (const lap of real.laps.filter((l) => l >= from)) {
      if (!(now < end)) { put(lap, { line: null, y: null, age: null, compound: null, pit_in: 0, pit_out: 0 }); continue; }
      const neutral = real.neutral[real.idx.get(lap)], red = redFlag(real, lap), out = owed > 0;
      const everyone = real.cars.filter((c) => c !== us && real.has(c, lap) && real.has(c, lap - 1))
        .map((c) => ({ c, was: real.at("line", lap - 1, c), is: real.at("line", lap, c) }));
      // a car in trouble neither holds us up nor marks our place
      const usual = median(everyone.map((o) => o.is - o.was)), others = red ? everyone : everyone.filter((o) => o.is - o.was < 1.5 * usual);
      const slow = neutral || red || usual > 1.1 * typical; // safety car, red flag, or a restart
      const fuel = FUEL_S_PER_LAP * (T - lap);
      const free = now + pace(lap) + tyreTime(p.tyre_curve, out ? old : age) + fuel;
      let line = slow ? behindSafetyCar(others.map((o) => ({ was: o.was, is: o.is - pitCost(o.c, lap) })), now, free) : free;
      if (!slow) {
        for (const o of others.filter((q) => q.was < now && !pitting(q.c, lap)).sort((a, b) => a.is - b.is)) {
          if (line + owed >= o.is + BEHIND_S) continue; // never catches it this lap
          if (o.is - o.was > free - now + OUTLIER_S) continue; // it is off the pace: it lets us by
          const [n, still] = stuck.get(o.c) || [0, 1];
          const left = still * (1 - p.passHazard(real.circuit, real.at("age", lap, o.c) - age, n));
          stuck.set(o.c, [n + 1, left]);
          if (left > 0.5) line = o.is + BEHIND_S - owed; // held up until a pass is more likely than not
        }
      }
      line += owed; owed = 0;
      const box = stops.has(lap);
      if (box) {
        const cost = loss * (neutral ? NEUTRAL_RATIO.SC : 1);
        line += cost * share; owed = cost * (1 - share);
      }
      put(lap, { line, y: line - now - fuel, age, compound, pit_in: box || (red && real.at("pit_in", lap, us)) ? 1 : 0, pit_out: out ? 1 : 0 });
      now = line; age += 1;
      if (box) { old = age; age = 1; compound = stops.get(lap); stuck.clear(); }
      else if (red && next(lap) != null && real.at("age", lap + 1, us) <= real.at("age", lap, us)) { age = real.at("age", lap + 1, us); compound = next(lap); }
    }
    return { race: new E.Race(data), from };
  }

  // Under a safety car nobody passes and the field closes up: keep our place between the cars around us
  function behindSafetyCar(others, now, free) {
    let ahead = null, behind = null;
    for (const o of others) {
      if (o.was < now && (!ahead || o.was > ahead.was)) ahead = o;
      if (o.was >= now && (!behind || o.was < behind.was)) behind = o;
    }
    if (ahead && behind && behind.is > ahead.is) return ahead.is + (behind.is - ahead.is) * (now - ahead.was) / Math.max(behind.was - ahead.was, 1e-6);
    if (ahead) return Math.max(now + ahead.is - ahead.was, ahead.is + BEHIND_S);
    return behind ? now + behind.is - behind.was : free;
  }

  // The set to fit: one that lasts to the flag, a new compound if the rules still need one
  function pickTyre(race, us, lap, p) {
    const used = race.compoundsUsed(us, lap), left = race.laps_total - lap - 1;
    const norm = (c) => p.norm(race.circuit, c);
    let sets = DRY.filter((c) => used.size !== 1 || !used.has(c));
    sets = sets.sort((a, b) => norm(a) - norm(b));
    return sets.find((c) => norm(c) >= left) || sets[sets.length - 1];
  }

  // Finishing place, counting laps completed and then time
  function finishPlace(race, us) {
    const key = (c) => { const l = race.lastLap(c, race.laps_total); return [l, race.at("line", l, c)]; };
    const [l, t] = key(us);
    return 1 + race.cars.filter((c) => { if (c === us) return false; const [m, s] = key(c); return m > l || (m === l && s < t); }).length;
  }

  const api = { drive, realStops, pickTyre, finishPlace, tyreTime };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.PitwallDrive = api;
})(typeof window !== "undefined" ? window : globalThis);
