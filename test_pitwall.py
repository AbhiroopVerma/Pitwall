"""Run with: pytest test_pitwall.py"""
import dataclasses
import time

import numpy as np
import pytest

from pitwall.model import Engine, Params, cycle_gap, undercut_laps, p_ahead_at_flag
from pitwall.race import load_race, find_race
from pitwall.model import base_pace_gap, pace_gap
from pitwall.traffic import FieldEngine, Game, p_ahead_grid, queue_seconds, tilt

P = Params.load()
RACE = (2025, "Monza")


def test_undercut_laps_matches_the_formula():
    # 2 s behind, equal pace, new set worth 1.1 s/lap: 2 - 1.1 m < 0 first at m = 2
    assert undercut_laps(2.0, 0.0, 1.1) == 2
    # slower car needs more laps; a gain that never covers the gap gives None
    assert undercut_laps(2.0, 0.3, 1.1) > 2
    assert undercut_laps(5.0, 1.2, 1.1) is None


def test_cycle_gap_is_symmetric():
    a, _ = cycle_gap(1.5, 10, 11, 14, 0.2, 1.1, 1.0, 22, 22, 0.5, 0.0, 0.13)
    b, _ = cycle_gap(-1.5, 10, 14, 11, -0.2, 1.0, 1.1, 22, 22, 0.0, 0.5, 0.13)
    assert a == pytest.approx(-b)


def test_cycle_gap_counts_new_set_laps():
    # we box end of 11, they box end of 14: compared at 15, we have 3 laps on the new set
    G, E = cycle_gap(0.0, 10, 11, 14, 0.0, 1.0, 1.0, 20, 20)
    assert E == 15 and G == pytest.approx(-3.0)


def test_pass_hazard_rises_with_tyre_advantage():
    hs = [P.pass_hazard("Monza", k) for k in (-10, 0, 5, 10, 15)]
    assert all(x < y for x, y in zip(hs, hs[1:]))


def test_probabilities_are_probabilities():
    for G in (-20, -2, 0, 2, 20):
        pf, pc = p_ahead_at_flag(G, 2.0, 20, 0.1, 3, "Monza", P)
        assert 0 <= pf <= 1 and 0 <= pc <= 1
    assert p_ahead_at_flag(-10, 2.0, 20, 0.0, 0, "Monza", P)[0] > 0.8


def _with_future_changed(race, t):
    """Copy of the race with every lap after t scrambled."""
    rng = np.random.default_rng(0)
    r = dataclasses.replace(race, **{k: getattr(race, k).copy() for k in
                                     ("line", "y", "age", "compound", "pit_in", "pit_out")},
                            neutral=race.neutral.copy())
    later = r.y.index > t
    r.y.loc[later] += rng.normal(0, 2, r.y.loc[later].shape)
    r.line.loc[later] += rng.normal(0, 5, r.line.loc[later].shape)
    r.pit_in.loc[later] = rng.random(r.pit_in.loc[later].shape) < 0.2
    r.neutral.loc[later] = True
    return r


@pytest.mark.parametrize("t", [12, 25, 40])
def test_changing_future_laps_cannot_change_a_call(t):
    race = load_race(*RACE)
    a = Engine(race, "NOR", "PIA", P).decide(t)
    b = Engine(_with_future_changed(race, t + 1), "NOR", "PIA", P).decide(t)
    assert a.call == b.call
    assert [o.p_flag for o in a.options] == pytest.approx([o.p_flag for o in b.options])


def test_full_replay_runs_fast():
    race = load_race(*find_race(2025, "monza"))
    eng = Engine(race, "LEC", "HAM", P)
    start = time.perf_counter()
    calls = [eng.decide(t) for t in range(3, race.laps_total - 1)]
    per_call = (time.perf_counter() - start) / len(calls)
    assert sum(c is not None for c in calls) > 30
    assert per_call < 0.5


def test_export_builds_a_static_site(tmp_path):
    import json
    from pitwall.export import build
    site = build(tmp_path / "site", verbose=False)
    for name in ("index.html", "app.js", "engine.js", "traffic.js", "field-worker.js", "drive.js", "style.css", "dashboard.css", "chase.jpg", "track.jpg", "saira.woff2", "report.html", "report.js",
                 "CNAME", ".nojekyll", "data/index.json", "data/eval.json"):
        assert (site / name).exists(), name
    index = json.loads((site / "data/index.json").read_text())
    assert len(index["races"]) >= 80 and len(index["gh"]) == 7
    assert all((site / "data/races" / r["file"]).exists() for r in index["races"])
    html = (site / "index.html").read_text()
    assert 'src="engine.js"' in html and 'href="/' not in html  # relative paths only


JS_RUNNER = """
const fs = require("fs"), path = require("path");
const [site, file, us, them] = process.argv.slice(2);
const P = require(path.resolve(site, "engine.js"));
const idx = JSON.parse(fs.readFileSync(path.join(site, "data/index.json")));
const race = new P.Race(JSON.parse(fs.readFileSync(path.join(site, "data/races", file))));
const eng = new P.Engine(race, us, them, new P.Params(idx.params, idx.gh));
const out = [];
for (let t = 2; t < race.laps_total; t++) {
  const d = eng.decide(t);
  out.push(d ? [t, d.call, d.phase, d.nstar, d.options.map((o) => [o.label, o.p_flag, o.p_cycle])] : [t, null]);
}
console.log(JSON.stringify(out));
"""


@pytest.mark.parametrize("year,name,us,them", [
    (2025, "las", "PIA", "LEC"), (2025, "monza", "NOR", "PIA"), (2026, "mel", "HAM", "HAD")])
def test_browser_engine_matches_python(tmp_path, year, name, us, them):
    """engine.js (what the website runs) must make the same calls as model.py."""
    import json
    import shutil
    import subprocess
    if not shutil.which("node"):
        pytest.skip("Node.js not installed")
    from pitwall.export import build, slug
    site = build(tmp_path / "site", domain=None, verbose=False)
    runner = tmp_path / "run.js"
    runner.write_text(JS_RUNNER)
    y, c = find_race(year, name)
    js = json.loads(subprocess.check_output(["node", str(runner), str(site), slug(y, c) + ".json", us, them]))
    eng = Engine(load_race(y, c), us, them, P)
    for t, *rest in js:
        d = eng.decide(t)
        if not rest or rest[0] is None:
            assert d is None
            continue
        call, phase, nstar, opts = rest
        assert (d.call, d.phase, d.nstar) == (call, phase, nstar), t
        assert [o.label for o in d.options] == [o[0] for o in opts]
        for o, (_, pf, pc) in zip(d.options, opts):
            assert o.p_flag == pytest.approx(pf, abs=1e-6) and o.p_cycle == pytest.approx(pc, abs=1e-6)


# -- traffic.py ----------------------------------------------------------------------------

def _queue(gaps, slower=1.0, fresher=10, laps=6):
    row = np.ones((1, len(gaps)))
    return queue_seconds(np.array([gaps], float), row * slower, row * fresher,
                         np.zeros((1, len(gaps), laps)), P.pass_a_default, P.pass_b)[0]


def test_queue_costs_more_with_more_cars_and_nothing_when_clear():
    costs = [_queue(np.arange(1, n + 1)) for n in (1, 2, 3, 5)]
    assert 0 < costs[0] < costs[1] <= costs[2] <= costs[3]
    assert _queue([np.inf]) == 0
    assert _queue([1.0], slower=-0.5) == 0          # a faster car ahead never holds us up


def test_queue_empties_when_the_cars_ahead_box():
    row = np.ones((1, 2))
    gone = queue_seconds(row, row, row * 10, np.ones((1, 2, 6)), P.pass_a_default, P.pass_b)[0]
    assert gone == 0


def test_grid_matches_the_1v1_engine():
    rng = np.random.default_rng(0)
    for _ in range(200):
        x = (rng.normal(0, 6), rng.uniform(0.3, 8), int(rng.integers(0, 50)), rng.normal(0, 0.5),
             int(rng.integers(-20, 20)))
        k = int(rng.integers(0, 8))
        assert p_ahead_grid(*x, "Monza", P, k).item() == pytest.approx(
            p_ahead_at_flag(*x, "Monza", P, k)[0], abs=1e-9)


@pytest.fixture(scope="module")
def game():
    return Game(load_race(*RACE), 25, dataclasses.replace(P, nash_beta=2.0, nash_gamma=0.9))


def test_game_pace_gaps_match_the_1v1_engine(game):
    r, cars = game.race, list(game.players)[:6]
    for a in cars:
        for b in cars:
            if a != b:
                pi, base = game._pace_gaps(a, b)
                s = game.players
                assert pi == pytest.approx(pace_gap(r, a, b, 25, P, s[a].state, s[b].state))
                want = base_pace_gap(r, a, b, 25, P)
                assert (base is None) == (want is None) and (base is None or base == pytest.approx(want))


def test_pair_payoffs_add_to_one(game):
    a, b = "NOR", "PIA"
    fresh = Game(game.race, 25, game.p)
    assert game.grid(a, b) == pytest.approx(1 - fresh.grid(b, a).T, abs=1e-6)


def test_equilibrium_is_a_fixed_point_and_beta_zero_is_the_hazard(game):
    play = game.equilibrium()
    assert game.residual < 1e-6
    for c, pl in game.players.items():
        assert play[c].sum() == pytest.approx(1) and (play[c] >= 0).all()
        if pl.stops[0] and game.racing(c):
            again = tilt(pl.prior, game.places(c, play), pl.stops, 2.0, 0.9)
            assert again == pytest.approx(play[c], abs=1e-5)
    assert all(np.array_equal(q, game.players[c].prior) for c, q in game.equilibrium(beta=0).items())


def test_harder_optimising_rivals_gain_places(game):
    """Raising beta must move each car's own plan towards laps worth more places to it."""
    prior = game.equilibrium(beta=0)
    for c, pl in game.players.items():
        if pl.stops[0] and game.racing(c):
            worth = game.places(c, prior)
            assert tilt(pl.prior, worth, pl.stops, 2.0, 1.0) @ worth >= pl.prior @ worth - 1e-9


@pytest.mark.parametrize("t", [12, 25])
def test_field_call_ignores_the_future(t):
    race = load_race(*RACE)
    a = FieldEngine(race, "LEC", P, beta=1.0).decide(t)
    b = FieldEngine(_with_future_changed(race, t + 1), "LEC", P, beta=1.0).decide(t)
    assert a.call == b.call and a.finish == pytest.approx(b.finish)


def test_max_jumped_blocks_a_stop():
    race = load_race(*RACE)
    free, capped = FieldEngine(race, "LEC", P).decide(32), FieldEngine(race, "LEC", P, max_jumped=0).decide(32)
    assert free.call == "BOX THIS LAP" and free.rejoin.jumped_by > 0
    assert capped.call == "STAY OUT"


JS_FIELD_RUNNER = """
const fs = require("fs"), path = require("path");
const [site, file, us, ...laps] = process.argv.slice(2);
const E = require(path.resolve(site, "engine.js")), F = require(path.resolve(site, "traffic.js"));
const idx = JSON.parse(fs.readFileSync(path.join(site, "data/index.json")));
const race = new E.Race(JSON.parse(fs.readFileSync(path.join(site, "data/races", file))));
const p = new E.Params(idx.params, idx.gh);
console.log(JSON.stringify(laps.map((t) => F.decide(race, us, p, +t))));
"""


def test_browser_field_engine_matches_python(tmp_path):
    """traffic.js (the dashboard's whole-field call) must agree with traffic.py."""
    import json
    import shutil
    import subprocess
    if not shutil.which("node"):
        pytest.skip("Node.js not installed")
    from pitwall.export import build, slug
    from pitwall.run import RATIONAL
    site = build(tmp_path / "site", domain=None, verbose=False)
    runner = tmp_path / "run.js"
    runner.write_text(JS_FIELD_RUNNER)
    # Melbourne 50 needs numpy's exact rounding in the live stint norm
    for year, name, us, laps in [(2025, "monza", "LEC", (10, 24, 32, 45)), (2026, "mel", "HAM", (12, 50)),
                                 (2024, "hung", "HAM", (17, 38))]:
        y, c = find_race(year, name)
        js = json.loads(subprocess.check_output(["node", str(runner), str(site), slug(y, c) + ".json", us, *map(str, laps)]))
        race = load_race(y, c)
        for t, j in zip(laps, js):
            d = FieldEngine(race, us, P).decide(t)
            nash = FieldEngine(race, us, P, beta=RATIONAL).decide(t)
            assert (d.call, d.why, d.max_train, d.position, d.laps) == (
                j["call"], j["why"], j["max_train"], j["position"], j["laps"]), (name, t)
            assert nash.call == j["nash"]["call"]
            assert d.finish == pytest.approx(j["finish"], abs=1e-5)
            assert [r[0] for r in d.rivals] == [r[0] for r in j["rivals"]]
            if d.rejoin:
                assert d.rejoin.jumped_by == pytest.approx(j["rejoin"]["jumped_by"], abs=1e-5)
                assert d.rejoin.cost == pytest.approx(j["rejoin"]["cost"], abs=1e-5)


def _priors(t, **changed):
    race = load_race(*RACE)
    return Game(race, t, P).players if not changed else Game(dataclasses.replace(race, **changed), t, P).players


def test_a_safety_car_and_a_stop_behind_make_a_rival_box_sooner():
    race, t = load_race(*RACE), 20
    usual = _priors(t)
    out = race.neutral.copy()
    out[t] = True
    safety = _priors(t, neutral=out)
    owes = [c for c, pl in usual.items() if pl.stops.any() and pl.state.age >= 5]
    assert owes and all(safety[c].prior[0] > 2 * usual[c].prior[0] for c in owes)
    # a car within 5 s behind boxes: only the next lap changes for the car ahead
    pit = race.pit_in.copy()
    pit.loc[t] = False
    calm = _priors(t, pit_in=pit)
    order = race.order(t - 1)
    a, b = next((a, b) for a, b in zip(order, order[1:]) if a in owes and race.gap(b, a, t - 1) < 5)
    pit = pit.copy()
    pit.at[t, b] = True
    assert _priors(t, pit_in=pit)[a].prior[0] > 2 * calm[a].prior[0]


def test_every_race_is_as_long_as_its_last_timed_lap():
    from pitwall.race import list_races
    for key in list_races():
        r = load_race(*key)
        assert r.line.index.max() == r.laps_total and r.line.loc[r.laps_total].notna().any(), key


def test_form_never_uses_the_race_itself_or_later_ones():
    from pitwall.race import list_races
    seen = {}
    for y, c in list_races():
        form = load_race(y, c).form
        assert all(n <= seen.get(y, 0) for _, n in form.values()), (y, c)
        seen[y] = seen.get(y, 0) + 1


JS_DRIVE_RUNNER = """
const fs = require("fs"), path = require("path"), site = process.argv[2];
const E = require(path.resolve(site, "engine.js")), F = require(path.resolve(site, "traffic.js")), D = require(path.resolve(site, "drive.js"));
const idx = JSON.parse(fs.readFileSync(path.join(site, "data/index.json"))), p = new E.Params(idx.params, idx.gh);
const out = {};
for (const [file, us] of [["2025-las-vegas.json", "PIA"], ["2025-monza.json", "LEC"], ["2026-mexico-city.json", "LEC"]]) {
  const race = new E.Race(JSON.parse(fs.readFileSync(path.join(site, "data/races", file)))), T = race.laps_total;
  const real = new Map(D.realStops(race, us).map((l) => [l, race.at("compound", l + 1, us)]));
  const first = [...real.keys()][0], other = real.get(first) === "HARD" ? "MEDIUM" : "HARD";
  const same = D.drive(race, us, real, p);
  // same laps, another compound: every lap from the stop on is simulated, but should land near the truth
  const again = D.drive(race, us, new Map([...real, [first, other]]), p);
  const late = D.drive(race, us, new Map([[first + 4, "HARD"]]), p);
  const line = (r) => race.laps.map((l) => r.at("line", l, us));
  out[file] = { first, untouched: same.from === null && same.race === race, from: late.from, missed: again.race.at("line", T, us) - race.at("line", T, us),
    real: line(race), late: line(late.race), stops: late.race.stopLaps(us, T), tyre: late.race.tyre(us, first + 6),
    others: race.cars.filter((c) => c !== us && !late.moved.some((m) => m.car === c)).every((c) => late.race.line[c] === race.line[c]),
    moved: late.moved.map((m) => [m.from, m.to, D.realStops(race, m.car).includes(m.from), D.realStops(late.race, m.car).includes(m.to), D.realStops(late.race, m.car).includes(m.from)]),
    calm: same.moved.length + again.moved.length,
    call: F.decide(late.race, us, p, first + 6).call };
}
console.log(JSON.stringify(out));
"""


def test_logged_stops_rewrite_only_our_own_race(tmp_path):
    """drive.js: real laps until our stops differ, a sane race after, and advice that follows it."""
    import json
    import shutil
    import subprocess
    if not shutil.which("node"):
        pytest.skip("Node.js not installed")
    from pitwall.export import build
    site = build(tmp_path / "site", domain=None, verbose=False)
    (tmp_path / "run.js").write_text(JS_DRIVE_RUNNER)
    out = json.loads(subprocess.check_output(["node", str(tmp_path / "run.js"), str(site)]))
    for name, r in out.items():
        first = r["first"]
        assert r["untouched"] and r["others"], name
        assert r["calm"] == 0                                 # same stop laps: no rival has a reason to move
        for was, to, real, there, still in r["moved"]:
            assert was != to and to > first and real and there and not still, name
        assert r["from"] == first                             # the first lap that differs
        assert r["late"][:first - 1] == r["real"][:first - 1]
        assert (np.diff([x for x in r["late"] if x is not None]) > 0).all()
        assert first + 4 in r["stops"] and r["tyre"] == ["HARD", 3]
        assert r["call"] != "BOX THIS LAP"                    # we just did
        assert abs(r["missed"]) < 10, (name, r["missed"])


JS_SIM_RUNNER = """
const fs = require("fs"), path = require("path"), site = process.argv[2];
const E = require(path.resolve(site, "engine.js")), D = require(path.resolve(site, "drive.js")), S = require(path.resolve(site, "simcore.js"));
const idx = JSON.parse(fs.readFileSync(path.join(site, "data/index.json"))), p = new E.Params(idx.params, idx.gh);
const read = (dir, f) => JSON.parse(fs.readFileSync(path.join(site, "data", dir, f))), out = {};
for (const [file, us] of [["2025-las-vegas.json", "PIA"], ["2025-monte-carlo.json", "NOR"], ["2026-madring.json", "LEC"], ["2023-jeddah.json", "PER"]]) {
  const race = new E.Race(S.trim(read("races", file))), sim = read("sim", file), R = new S.Replay(race, sim), T = race.laps_total;
  const winner = R.order(R.t1 + 5)[0];
  let offLine = 0, back = 0, inverse = 0;
  for (const c of R.codes) {
    race.laps.forEach((l, i) => { // a car in the pits crosses the line somewhere inside its visit
      const t = race.line[c][i];
      if (t != null && !R.paths[c].visit(t)) offLine = Math.max(offLine, Math.abs(R.paths[c].progress(t) - l));
    });
    let last = -1;
    for (let t = R.t0; t < R.paths[c].end; t += 7) {
      const q = R.paths[c].progress(t); if (q < last) back++; last = q;
      const v = R.paths[c].visit(t);
      if (!v && q > 0) inverse = Math.max(inverse, Math.abs(R.paths[c].timeAt(q) - t));
    }
  }
  const lap = 12, mine = new S.Replay(D.drive(race, us, new Map([[lap, "HARD"]]), p).race, sim, race), v = mine.stops.find((q) => q.car === us && q.lap === lap);
  const t = R.paths[us].timeAt(20.4), kept = new S.Replay(D.drive(race, us, new Map([...D.realStops(race, us).filter((l) => l < 21).map((l) => [l, race.at("compound", l + 1, us)]), [21, "HARD"]]), p).race, sim, race, { car: us, t, path: R.paths[us] });
  out[file] = { winner: winner.status, still: Math.abs(kept.paths[us].progress(t) - 20.4), offLine, back, inverse, order: R.order(R.t1 + 5).filter((r) => race.has(r.car, T)).map((r) => r.car), want: race.order(T),
    stops: R.stops.filter((q) => q.kind === "stop").map((q) => [q.lane, q.still]), others: Object.keys(mine.simulatedFrom).sort(), moved: [us, ...D.drive(race, us, new Map([[lap, "HARD"]]), p).moved.map((m) => m.car)].sort(),
    trial: [v.simulated, v.lane > 10, mine.paths[us].progress(v.enter - 20) > lap - 1] };
}
console.log(JSON.stringify(out));
"""


def test_track_replay_keeps_the_recorded_times(tmp_path):
    """simcore.js: cars cross the line when they really did, never go backwards, and finish in the real order."""
    import json
    import shutil
    import subprocess
    if not shutil.which("node"):
        pytest.skip("Node.js not installed")
    from pitwall.export import build
    site = build(tmp_path / "site", domain=None, verbose=False)
    (tmp_path / "run.js").write_text(JS_SIM_RUNNER)
    out = json.loads(subprocess.check_output(["node", str(tmp_path / "run.js"), str(site)]))
    for name, r in out.items():
        assert r["offLine"] < 0.01 and r["back"] == 0 and r["inverse"] < 0.05, name
        assert r["order"] == r["want"] and r["winner"] == "finished", name
        assert r["still"] < 1e-6, name  # trying a stop does not move our car
        assert r["stops"] and all(0 < still < lane for lane, still in r["stops"]), name
        assert r["others"] == r["moved"] and all(r["trial"]), name


def test_every_race_has_track_data():
    from pitwall.export import sim_json
    from pitwall.race import list_races
    for year, circuit in list_races():
        d = sim_json(year, circuit)
        t = d["track"]
        assert d["lights"] and d["pits"] and len(d["grid"]) >= 19, (year, circuit)
        assert len(t["x"]) == len(t["y"]) == len(t["v"]) and 0 < t["sectors"][0] < t["sectors"][1] < 1
        assert t["pit"]["enter"] > 0.85 and 0 < t["pit"]["exit"] < 0.15
