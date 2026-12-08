"""Run with: pytest test_pitwall.py"""
import dataclasses
import time

import numpy as np
import pytest

from pitwall.model import Engine, Params, cycle_gap, undercut_laps, p_ahead_at_flag
from pitwall.race import load_race, find_race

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


def test_dashboard_api_serves_page_and_calls():
    import json
    import threading
    import urllib.request
    from http.server import ThreadingHTTPServer
    from pitwall.dashboard import Handler

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    get = lambda path: urllib.request.urlopen(base + path).read()
    try:
        assert b"PITWALL" in get("/")
        assert b"lineChart" in get("/app.js")
        q = "year=2025&circuit=Monza&us=NOR&them=PIA"
        race = json.loads(get(f"/api/race?{q}"))
        assert race["laps_total"] == 53 and len(race["rows"]) > 40
        lap = json.loads(get(f"/api/lap?{q}&lap=20"))
        assert lap["ok"] and lap["decision"]["call"] and lap["field"]
        assert all(0 <= o["p_flag"] <= 1 for o in lap["decision"]["options"])
    finally:
        server.shutdown()
