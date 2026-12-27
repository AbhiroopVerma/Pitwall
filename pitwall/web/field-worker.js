// Runs the whole-field engine off the page's thread: a race takes several seconds.
// In: {file, params, gh, us, lap}, then {lap} whenever the page moves. Out: {lap, d} per lap,
// the lap on screen first.
"use strict";
importScripts("engine.js", "traffic.js");

let job = null;
self.onmessage = async (e) => {
  if (job) { job.want = e.data.lap; return; }
  const { file, params, gh, us, lap } = e.data;
  job = { want: lap };
  try {
    const r = await fetch(file);
    if (!r.ok) throw new Error(`${file}: ${r.status}`);
    const race = new self.Pitwall.Race(await r.json()), p = new self.Pitwall.Params(params, gh);
    const todo = new Set();
    for (let t = 2; t < race.laps_total; t++) todo.add(t);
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
