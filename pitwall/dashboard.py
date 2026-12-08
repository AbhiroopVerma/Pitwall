"""Live race-replay dashboard for the engine.

    python -m pitwall.dashboard            # opens http://127.0.0.1:8050 in your browser
    python -m pitwall.dashboard --port 9000 --no-browser

A small local web server (Python standard library only) and one page in pitwall/web/.
The page plays a real race lap by lap like a live feed. Each lap it asks the engine for
the call, which sees only laps up to that point, and shows everything behind it.

API (all JSON, all GET):
    /api/races                                   bundled races
    /api/cars?year=&circuit=                     cars in start order, laps
    /api/race?year=&circuit=&us=&them=           one compact row per lap, for the charts
    /api/lap?year=&circuit=&us=&them=&lap=       everything about one call
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import threading
import webbrowser
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from .model import DRY, Engine, Params, explain, live_norm
from .race import FUEL_S_PER_LAP, is_dry, list_races, load_race

WEB = Path(__file__).resolve().parent / "web"
TYPES = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
         ".js": "text/javascript; charset=utf-8", ".svg": "image/svg+xml"}
PARAMS = Params.load()
_lock = threading.Lock()


def clean(x):
    """Make engine output JSON-safe: dataclasses, numpy numbers, NaN -> None."""
    if dataclasses.is_dataclass(x):
        return {k: clean(v) for k, v in dataclasses.asdict(x).items()}
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return None if not math.isfinite(float(x)) else round(float(x), 4)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


@lru_cache(maxsize=32)
def engine(year: int, circuit: str, us: str, them: str) -> Engine:
    return Engine(load_race(year, circuit), us, them, PARAMS)


def _events(race, us: str, them: str, lap: int) -> list[str]:
    ev = []
    for car in (us, them):
        if lap in race.pit_in.index and bool(race.pit_in.at[lap, car]):
            ev.append(f"{car} boxed")
    if bool(race.neutral.get(lap, False)):
        ev.append("SC/VSC")
    return ev


@lru_cache(maxsize=32)
def race_summary(year: int, circuit: str, us: str, them: str) -> dict:
    """One compact row per lap. Each row's call uses only laps up to that lap; the page only
    draws rows up to the lap being shown, and the real result only at the end."""
    eng = engine(year, circuit, us, them)
    race = eng.race
    rows = []
    for t in range(2, race.laps_total):
        d = eng.decide(t)
        lap_time = None
        if race.has(us, t) and race.has(us, t - 1):
            lap_time = float(race.line.at[t, us] - race.line.at[t - 1, us])
        row = {"lap": t, "events": _events(race, us, them, t + 1), "lap_time": lap_time,
               "neutral": bool(race.neutral.get(t, False))}
        if d is not None and d.options:
            best = max(d.options, key=lambda o: o.p_flag)
            wait = next((o for o in d.options if o.box_lap is None), None)
            box_now = next((o for o in d.options if o.box_lap == t + 1), None)
            row.update(gap=d.gap, raw_gap=race.gap(us, them, t), pi=d.pi, phase=d.phase,
                       call=d.call, best=best.p_flag, wait=wait.p_flag if wait else None,
                       box_now=box_now.p_flag if box_now else None, nstar=d.nstar,
                       stay=d.p_stay_nstar, their_nstar=d.their_nstar,
                       us_tyre=[d.us.compound, d.us.age], them_tyre=[d.them.compound, d.them.age])
        rows.append(row)
    T = race.laps_total
    last = min(race.last_lap(us, T), race.last_lap(them, T))
    g = race.gap(us, them, last)
    return clean({"year": year, "circuit": circuit, "us": us, "them": them, "laps_total": T,
                  "dry": is_dry(year, circuit), "rows": rows,
                  "result": {"lap": last, "gap": g, "us_stops": race.stop_laps(us, T),
                             "them_stops": race.stop_laps(them, T)},
                  "fitted_on": PARAMS.fitted_on})


def field_table(race, t: int, us: str, them: str) -> list[dict]:
    order = race.order(t)
    if not order:
        return []
    lead = race.line.at[t, order[0]]
    lead_pace = race.pace(order[0], t)
    out = []
    for i, car in enumerate(order):
        comp, age = race.tyre(car, t)
        gap = float(race.line.at[t, car] - lead)
        lap_s = (lead_pace or 90.0) + FUEL_S_PER_LAP * (race.laps_total - t)
        out.append({"pos": i + 1, "car": car, "gap": gap, "laps_down": int(gap // lap_s) if gap > lap_s else 0,
                    "interval": float(race.line.at[t, car] - race.line.at[t, order[i - 1]]) if i else None,
                    "compound": comp, "age": age, "stops": len(race.stop_laps(car, t)),
                    "pace": race.pace(car, t), "us": car == us, "them": car == them,
                    "pit": bool(race.pit_in.at[t, car])})
    return out


def lap_detail(year: int, circuit: str, us: str, them: str, lap: int) -> dict:
    eng = engine(year, circuit, us, them)
    race, p = eng.race, eng.p
    with _lock:  # the engine caches per lap; keep one writer at a time
        d = eng.decide(lap)
        rival = {}
        if d is not None and d.them.needs_stop:
            until = lap + 14
            rival["if_we_stay"] = [[q, pr] for q, pr in eng._rival_stops(lap, d.them, d.gap, None, until)
                                   if q is not None]
            if d.us.needs_stop:
                rival["if_we_box"] = [[q, pr] for q, pr in
                                      eng._rival_stops(lap, d.them, d.gap, lap + 1, until) if q is not None]
        norms = {c: live_norm(race, p, c, lap) for c in DRY}
    if d is None:
        return clean({"lap": lap, "ok": False, "field": field_table(race, lap, us, them),
                      "events": _events(race, us, them, lap + 1)})
    hazard_now = p.pass_hazard(race.circuit, 0)
    return clean({
        "lap": lap, "ok": True, "decision": d, "explain": explain(d), "rival": rival,
        "field": field_table(race, lap, us, them), "events": _events(race, us, them, lap + 1),
        "norms": norms,
        "circuit": {"pit_loss": p.loss(race.circuit), "in_share": p.in_lap_share(race.circuit),
                    "wear": p.wear_at(race.circuit), "pass_equal": hazard_now,
                    "pass_10_fresher": p.pass_hazard(race.circuit, 10),
                    "fresh_fade": p.fresh_fade, "incident": p.incident},
    })


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # keep the terminal quiet
        pass

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(obj).encode(), "application/json")

    def do_GET(self):
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            if url.path == "/api/races":
                return self._json([{"year": y, "circuit": c, "dry": is_dry(y, c)} for y, c in list_races()])
            if url.path == "/api/cars":
                race = load_race(int(q["year"]), q["circuit"])
                first = min(l for l in race.line.index if l >= 1)
                order = race.order(first) + [c for c in race.cars if c not in race.order(first)]
                return self._json({"cars": order, "laps_total": race.laps_total})
            if url.path == "/api/race":
                return self._json(race_summary(int(q["year"]), q["circuit"], q["us"], q["them"]))
            if url.path == "/api/lap":
                return self._json(lap_detail(int(q["year"]), q["circuit"], q["us"], q["them"], int(q["lap"])))
            path = WEB / ("index.html" if url.path in ("/", "") else url.path.lstrip("/"))
            path = path.resolve()
            if WEB.resolve() in path.parents and path.is_file():
                return self._send(200, path.read_bytes(), TYPES.get(path.suffix, "application/octet-stream"))
            return self._json({"error": "not found"}, 404)
        except (KeyError, ValueError) as e:
            return self._json({"error": f"bad request: {e}"}, 400)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="PITWALL live replay dashboard")
    ap.add_argument("--port", type=int, default=8050)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args(argv)
    for port in range(a.port, a.port + 20):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
            break
        except OSError:
            continue
    else:
        raise SystemExit(f"no free port from {a.port}")
    url = f"http://127.0.0.1:{port}"
    print(f"PITWALL dashboard running at {url}  (Ctrl+C to stop)")
    if not a.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
