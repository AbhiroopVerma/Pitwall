// Runs the whole-field engine off the page's thread: a race takes several seconds.
// In: {race, params, gh, us, laps, lap}, then {lap} whenever the page moves. `race` is lap-by-car
// tables, wherever they came from: a data file, or our logged stops (drive.js).
// Out: {lap, d} for each of `laps`, the lap on screen first.
"use strict";
importScripts("engine.js", "traffic.js");

let job = null;
self.onmessage = async (e) => {
  if (job) { job.want = e.data.lap; return; }
  const { params, gh, us, laps, lap } = e.data;
  job = { want: lap };
  try {
    const race = new self.Pitwall.Race(e.data.race), p = new self.Pitwall.Params(params, gh);
    const todo = new Set(laps);
    while (todo.size) {
      // the lap on screen, then the ones before it (its chart), then the rest
      let t = [...todo].filter((l) => l <= job.want).pop();
      if (t === undefined) t = Math.min(...todo);
      todo.delete(t);
      self.postMessage({ lap: t, d: self.PitwallField.decide(race, us, p, t) });
      await new Promise((ok) => setTimeout(ok, 0)); // let a new lap request in
    }
  } catch (err) { self.postMessage({ error: String(err) }); }
};
