"""Replay a real race through the engine, one lap at a time, and compare with what happened.

    python -m pitwall.run --list
    python -m pitwall.run 2025 monza LEC NOR                 # every lap
    python -m pitwall.run 2025 monza LEC NOR --lap 20        # full breakdown of one call
    python -m pitwall.run 2025 monza LEC NOR --from 15 --to 30

Each call uses only laps up to that point. The cars then do what they really did, so the
right-hand column shows the real stops next to the calls.
"""
from __future__ import annotations

import argparse
import sys

from .model import Engine, Params, explain
from .race import find_race, is_dry, list_races, load_race


def _tyre(c) -> str:
    return f"{c.compound[:1]}{c.age:>2}"


def _events(race, us: str, them: str, lap: int) -> str:
    out = []
    for car in (us, them):
        if lap in race.pit_in.index and race.pit_in.at[lap, car]:
            out.append(f"{car} BOXED")
    if race.neutral.get(lap, False):
        out.append("SC/VSC")
    return ", ".join(out)


def show_lap(d, race) -> None:
    print(f"\nLAP {d.lap}/{d.laps_total}  {d.us.code} vs {d.them.code}  [{d.phase}]")
    print(f"  {d.us.code}: {d.us.compound} age {d.us.age}, stops {d.us.stops or '-'}"
          f"{', needs a stop' if d.us.needs_stop else ''}")
    print(f"  {d.them.code}: {d.them.compound} age {d.them.age}, stops {d.them.stops or '-'}"
          f"{', needs a stop' if d.them.needs_stop else ''}")
    for line in explain(d):
        print("  " + line)
    print(f"\n  {'OPTION':34s} {'P(AHEAD AT FLAG)':>16s} {'P(AHEAD AFTER CYCLE)':>21s}  TRAFFIC")
    best = d.why
    for o in sorted(d.options, key=lambda o: -o.p_flag):
        tr = (f"{o.traffic:.1f}s behind {o.traffic_car} ({o.traffic_gap:.1f}s ahead on road)"
              if o.traffic_car else "clear")
        if o.box_lap is None:
            tr = ""
        mark = ">" if o.label == best else " "
        print(f"{mark} {o.label:34s} {o.p_flag:>16.0%} {o.p_cycle:>21.0%}  {tr}"
              + (f"  [{o.note}]" if o.note else ""))
    print(f"\n  CALL: {d.call}")


def replay(year: int, circuit: str, us: str, them: str, start: int = 2, stop: int | None = None,
           p: Params | None = None) -> list:
    race = load_race(year, circuit)
    eng = Engine(race, us, them, p)
    stop = stop or race.laps_total - 1
    print(f"{year} {circuit}: {us} (us) vs {them}, {race.laps_total} laps. Gap + = we trail.\n"
          f"N*: when we trail, laps {them} must stay out after our stop for our undercut to work "
          f"(STAY = chance they do).\n    when we lead (marked d), laps we would have to stay out "
          f"after their stop for theirs to work: 1 means covering next lap does not save us.")
    if not is_dry(year, circuit):
        print("WARNING: wet running in this race; the models cover dry running only.")
    print(f"{'LAP':>4} {'GAP':>6} {'US':>4} {'THEM':>4} {'PACE':>6} {'PHASE':12s} {'N*':>3} "
          f"{'STAY':>5} {'BEST':>5} {'WAIT':>5}  {'CALL':24s} REAL")
    decisions = []
    for t in range(start, stop + 1):
        d = eng.decide(t)
        ev = _events(race, us, them, t + 1)  # what happened on the lap the call is about
        if d is None:
            print(f"{t:>4}  -- not enough laps yet --{'':48s}{ev}")
            continue
        decisions.append(d)
        best = max(d.options, key=lambda o: o.p_flag) if d.options else None
        wait = next((o for o in d.options if o.box_lap is None), None)
        ns, st = "-", "-"
        if d.phase == "CYCLE" and d.gap > 0:
            ns = f"{d.nstar}" if d.nstar is not None else "inf"
            st = f"{d.p_stay_nstar:.0%}" if d.p_stay_nstar is not None else "0%"
        elif d.phase == "CYCLE":
            ns = f"{d.their_nstar}d" if d.their_nstar is not None else "-"
        print(f"{t:>4} {d.gap:>+6.1f} {_tyre(d.us):>4} {_tyre(d.them):>4} {d.pi:>+6.2f} "
              f"{d.phase:12s} {ns:>3} {st:>5} "
              f"{(f'{best.p_flag:.0%}' if best else '-'):>5} {(f'{wait.p_flag:.0%}' if wait else '-'):>5}"
              f"  {d.call:24s} {ev}")
    T = race.laps_total
    last = min(race.last_lap(us, T), race.last_lap(them, T))
    g = race.gap(us, them, last)
    print(f"\nReal result: {us} {'ahead of' if g < 0 else 'behind'} {them} by {abs(g):.1f}s "
          f"on lap {last}. {us} stopped {race.stop_laps(us, T)}, {them} stopped {race.stop_laps(them, T)}.")
    return decisions


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Replay a real race through the pit-cycle engine")
    ap.add_argument("year", nargs="?", type=int)
    ap.add_argument("circuit", nargs="?", help="prefix is enough: monza, spa, yas")
    ap.add_argument("us", nargs="?", help="our car, e.g. LEC")
    ap.add_argument("them", nargs="?", help="rival, e.g. NOR")
    ap.add_argument("--lap", type=int, help="full breakdown of the call made at the end of this lap")
    ap.add_argument("--from", dest="start", type=int, default=2)
    ap.add_argument("--to", dest="stop", type=int)
    ap.add_argument("--list", action="store_true", help="list bundled races")
    a = ap.parse_args(argv)
    if a.list or a.year is None:
        for y, c in list_races():
            print(y, c, "" if is_dry(y, c) else "(wet)")
        return
    if not (a.circuit and a.us and a.them):
        ap.error("give YEAR CIRCUIT US THEM, e.g. 2025 monza LEC NOR")
    year, circuit = find_race(a.year, a.circuit)
    race = load_race(year, circuit)
    for car in (a.us.upper(), a.them.upper()):
        if car not in race.cars:
            sys.exit(f"{car} not in {year} {circuit}. Cars: {' '.join(sorted(race.cars))}")
    if a.lap is not None:
        d = Engine(race, a.us.upper(), a.them.upper()).decide(a.lap)
        if d is None:
            sys.exit(f"no call at lap {a.lap}: not enough clean laps yet, or race over")
        show_lap(d, race)
        return
    replay(year, circuit, a.us.upper(), a.them.upper(), a.start, a.stop)


if __name__ == "__main__":
    main()
