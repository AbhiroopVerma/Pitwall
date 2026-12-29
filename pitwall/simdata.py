"""Build the data behind the Track tab: circuit shapes, sector times and pit-lane times.

Run once by hand, the results are checked in (the same idea as openf1.py)::

    python -m pitwall.simdata --src DIR

DIR holds the downloads this reads (all public; see DATA_LICENSE.md for credits and terms):

    circ.geojson                  circuit outlines, github.com/bacinger/f1-circuits (MIT)
    laps, pit, drivers, sessions, position  .parquet tables of HiddenTerps/openf1-ml-dataset on Hugging Face
    v2/<circuit>.parquet          fastest-lap telemetry per car, SeanKuo2006/F1-Telemetry-Data-V2, 2025 races
    gps/<circuit>_<n>.json        a few cars' positions round a lap and through the pits (--fetch-gps, from OpenF1)

Output, in pitwall/assets:

    sim_tracks.json      per circuit: outline in metres from the start line, a typical speed at each
                         point, where the sectors end, and where the pit lane starts and ends
    sim_timing.csv.gz    per car and lap: sector 1 and sector 3 times
    sim_pits.json        per race: teams and colours, and every pit visit with its measured times

What is measured and what is worked out
- Sector times, time in the pit lane and (mostly from late 2024) time stationary are measured.
- The start line and usual speeds come from telemetry laid over the outline (GPS for Madring and
  Kuala Lumpur, which have no telemetry here). The pit lane is the path cars drove, from GPS.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .openf1 import _get
from .race import ASSETS, all_laps

OUTLINES = {
    "Austin": "us-2012", "Baku": "az-2016", "Catalunya": "es-1991", "Hungaroring": "hu-1986", "Imola": "it-1953",
    "Interlagos": "br-1940", "Jeddah": "sa-2021", "Kuala Lumpur": "my-1999", "Las Vegas": "us-2023",
    "Lusail": "qa-2004", "Madring": "es-2026", "Melbourne": "au-1953", "Mexico City": "mx-1962", "Miami": "us-2022",
    "Monte Carlo": "mc-1929", "Montreal": "ca-1978", "Monza": "it-1922", "Sakhir": "bh-2002", "Shanghai": "cn-2004",
    "Silverstone": "gb-1948", "Singapore": "sg-2008", "Spa-Francorchamps": "be-1925", "Spielberg": "at-1969",
    "Suzuka": "jp-1962", "Yas Marina Circuit": "ae-2009", "Zandvoort": "nl-1948"}
N = 600                        # points round a lap
LONG_LANE_S = 60               # in the lane longer than this: red flag, repairs or a penalty


def _resample(p: np.ndarray, n: int) -> tuple[np.ndarray, float]:
    q = np.vstack([p, p[:1]])
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    u = np.linspace(0, s[-1], n, endpoint=False)
    return np.c_[np.interp(u, s, q[:, 0]), np.interp(u, s, q[:, 1])], float(s[-1])


def _spline(p: np.ndarray, per: int = 16) -> np.ndarray:
    """Centripetal Catmull-Rom through a closed outline: rounds the drawn polygon's corners."""
    out, n = [], len(p)
    for i in range(n):
        a, b, c, d = p[i - 1], p[i], p[(i + 1) % n], p[(i + 2) % n]
        t0 = 0.0
        t1 = t0 + max(np.hypot(*(b - a)) ** .5, 1e-6)
        t2 = t1 + max(np.hypot(*(c - b)) ** .5, 1e-6)
        t3 = t2 + max(np.hypot(*(d - c)) ** .5, 1e-6)
        t = np.linspace(t1, t2, per, endpoint=False)[:, None]
        a1 = (t1 - t) / (t1 - t0) * a + (t - t0) / (t1 - t0) * b
        a2 = (t2 - t) / (t2 - t1) * b + (t - t1) / (t2 - t1) * c
        a3 = (t3 - t) / (t3 - t2) * c + (t - t2) / (t3 - t2) * d
        b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
        b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
        out.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
    return np.vstack(out)


def _align(track: np.ndarray, tel: np.ndarray) -> tuple[np.ndarray, float]:
    """Reverse, rotate and shift the outline's points so they start at the line and lie on the telemetry."""
    za = (tel - tel.mean(0)) @ [1, 1j]
    best = None
    for q in (track, track[::-1]):
        zb = (q - q.mean(0)) @ [1, 1j]
        cc = np.fft.ifft(np.conj(np.fft.fft(za)) * np.fft.fft(zb))
        i = int(np.abs(cc).argmax())
        turned = np.roll(zb, -i) * np.exp(-1j * np.angle(cc[i]))
        rms = float(np.sqrt((np.abs(turned - za) ** 2).mean()))
        if best is None or rms < best[1]:
            best = (np.c_[turned.real, turned.imag] + tel.mean(0), rms)
    pts, a = best[0], tel @ [1, 1j]
    for _ in range(12):  # then settle each telemetry point on the nearest part of the outline
        b = pts @ [1, 1j]
        near = b[np.abs(a[:, None] - b[None]).argmin(1)]
        turn = np.vdot(near - near.mean(), a - a.mean()) / np.vdot(near - near.mean(), near - near.mean())
        b = (b - near.mean()) * turn + a.mean()
        pts = np.c_[b.real, b.imag]
    miss = np.abs(a[:, None] - b[None])
    return np.roll(pts, -int(miss[0].argmin()), 0), float(np.sqrt((miss.min(1) ** 2).mean()))


def _smooth(v: np.ndarray, k: int) -> np.ndarray:
    pad = np.r_[v[-k:], v, v[:k]]
    return np.convolve(pad, np.ones(2 * k + 1) / (2 * k + 1), "same")[k:-k]


def _telemetry(circuit: str, src: Path) -> list[pd.DataFrame]:
    """Laps with X, Y (decimetres), Distance and Speed. Circuits not in the telemetry set use the GPS."""
    f = src / "v2" / f"{circuit}.parquet"
    if f.exists():
        return [g.sort_values("Distance") for _, g in pd.read_parquet(f).groupby("Driver")]
    out = []
    for g in gps(circuit, src):
        r = np.array([q for q in g["rows"] if g["start"] <= q[0] <= g["enter"]])
        d = np.r_[0, np.cumsum(np.hypot(*np.diff(r[:, 1:], axis=0).T))] / 10
        speed = np.gradient(d, r[:, 0]) * 3.6
        out.append(pd.DataFrame({"X": r[:, 1], "Y": r[:, 2], "Distance": d, "Speed": pd.Series(speed).rolling(3, center=True, min_periods=1).mean()}))
    return out


def fetch_gps(src: Path, per_circuit: int = 3) -> None:
    """Car positions for a lap ending in a stop, three cars per circuit, from OpenF1 (needs no login).
    Slow on purpose: OpenF1 allows about 30 requests a minute. Files already there are kept."""
    _, pits, _ = tables(src)
    v = pit_visits(pits)
    v = v[v.lane_duration.between(14.5, 45) & (v.lap > 4)]
    iso = lambda t: pd.Timestamp(t, unit="s").strftime("%Y-%m-%dT%H:%M:%S.%f")
    (src / "gps").mkdir(exist_ok=True)
    for c, g in v.groupby("circuit"):
        # 2026 positions are missing for Monaco, and use another origin at Hungaroring and Shanghai
        year = 2025 if c in ("Monte Carlo", "Hungaroring", "Shanghai", "Melbourne") else g.year.max()
        g = g[g.year == year].drop_duplicates("team_name").sort_values("lane_duration")
        for i, r in enumerate(g.head(per_circuit).itertuples()):
            f = src / "gps" / f"{c}_{i}.json"
            if f.exists():
                continue
            rows = _get("location", session_key=r.session_key, driver_number=r.driver_number,
                        **{"date>": iso(r.enter - 130), "date<": iso(r.enter + r.lane_duration + 15)})
            f.write_text(json.dumps({"car": r.acronym, "year": int(r.year), "lap": int(r.lap), "start": r.start, "line": r.line,
                                     "enter": r.enter, "exit": r.enter + r.lane_duration,
                                     "rows": [[pd.Timestamp(q["date"]).timestamp(), q["x"], q["y"]] for q in rows]}))


def gps(circuit: str, src: Path) -> list[dict]:
    return [json.loads(f.read_text()) for f in sorted((src / "gps").glob(f"{circuit}_*.json"))]


def pit_road(circuit: str, src: Path, pts: np.ndarray, length: float) -> dict:
    """The pit lane as driven by a few cars: where on the lap it starts and ends,
    which side of the track it is on (+1 left), and its path at 41 points in between."""
    n, roads, starts, ends, speeds = len(pts), [], [], [], []
    ahead = np.roll(pts, -1, 0) - np.roll(pts, 1, 0)
    ahead /= np.hypot(*ahead.T)[:, None]
    for g in gps(circuit, src):
        t = np.array([q[0] for q in g["rows"]])
        p = np.array([q[1:] for q in g["rows"]], float) / 10
        inside = (t > g["enter"] - 2) & (t < g["exit"] + 2)
        # nearest point of the track close to the line, never going back
        k = np.arange(-int(450 / length * n), int(700 / length * n))
        near = np.array([k[np.hypot(*(pts[k % n] - q).T).argmin()] for q in p[inside]])
        near = np.maximum.accumulate(near)
        roads.append((near / n, p[inside]))
        step = np.hypot(*np.diff(p[inside], axis=0).T) / np.diff(t[inside])
        speeds.append(np.percentile(step, 75))
        starts.append(np.interp(g["enter"], t[inside], near / n))
        ends.append(np.interp(g["exit"], t[inside], near / n))
    print(f"  {circuit}: enter {[round(x * length) for x in starts]} exit {[round(x * length) for x in ends]} m, {[round(v * 3.6) for v in speeds]} km/h")
    a, b = float(np.median(starts)), max(float(np.median(ends)), 2 / length)
    grid = np.linspace(a, b, 41)
    road = np.median([np.c_[np.interp(grid, near, q[:, 0]), np.interp(grid, near, q[:, 1])] for near, q in roads], 0)
    i = np.round(grid * n).astype(int) % n
    off = ((road - pts[i]) * np.c_[-ahead[i, 1], ahead[i, 0]]).sum(1)
    return {"enter": round(1 + a, 4), "exit": round(b, 4), "side": int(np.sign(np.median(off))),
            "x": road[:, 0], "y": road[:, 1], "limit_kmh": 80 if np.median(speeds) * 3.6 > 75 else 60}


def track(circuit: str, src: Path, outlines: dict) -> dict:
    ll = np.array(outlines[OUTLINES[circuit]]["geometry"]["coordinates"], float)[:-1]
    xy = np.c_[(ll[:, 0] - ll[0, 0]) * 111320 * np.cos(np.radians(ll[0, 1])), (ll[:, 1] - ll[0, 1]) * 110574]
    xy = xy[np.r_[True, np.hypot(*np.diff(xy, axis=0).T) > 0.5]]
    pts, length = _resample(_spline(xy), 2400)
    cars = _telemetry(circuit, src)
    shape, _ = _resample(cars[0][["X", "Y"]].to_numpy() / 10, 2400)
    pts, rms = _align(pts, shape)
    grid = np.arange(2400) / 2400
    speeds = []
    for g in cars:
        p, d = g[["X", "Y"]].to_numpy() / 10, g["Distance"].to_numpy() / g["Distance"].max()
        # put each sample at the nearest point of the outline within 3% of a lap of where it should be
        near = np.empty(len(p))
        for i, (q, f) in enumerate(zip(p, d)):
            k = (int(f * 2400) + np.arange(-72, 73)) % 2400
            j = k[np.hypot(*(pts[k] - q).T).argmin()] / 2400
            near[i] = j + round(f - j)
        near = np.maximum.accumulate(near)
        keep = np.r_[True, np.diff(near) > 0]
        speeds.append(np.interp(grid, near[keep], g["Speed"].to_numpy()[keep] / 3.6))
    speed = np.median(speeds, 0)
    pit = pit_road(circuit, src, pts, length)
    pts, _ = _resample(pts, N)
    speed = speed[::2400 // N]
    lo = (pts.min(0) + pts.max(0)) / 2
    pit["x"], pit["y"] = np.round(pit["x"] - lo[0], 1).tolist(), np.round(pit["y"] - lo[1], 1).tolist()
    return {"length": round(length), "x": np.round(pts[:, 0] - lo[0], 1).tolist(), "y": np.round(pts[:, 1] - lo[1], 1).tolist(),
            "v": np.round(np.maximum(_smooth(speed, 1), 12), 1).tolist(), "fit_m": round(rms, 1), "pit": pit}


def tables(src: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Laps, pit visits and cars of the bundled races, keyed like race.py (year, circuit, acronym, lap)."""
    s = pd.read_parquet(src / "sessions.parquet").query("session_name == 'Race'")
    s = s[["session_key", "year", "circuit_short_name"]].rename(columns={"circuit_short_name": "circuit"})
    cars = pd.read_parquet(src / "drivers.parquet")[["session_key", "driver_number", "name_acronym", "team_name", "team_colour"]]
    cars = cars.merge(s).rename(columns={"name_acronym": "acronym"}).drop_duplicates(["session_key", "driver_number"])
    ours = all_laps()[["year", "circuit", "acronym", "lap", "start", "time", "pit_in"]].copy()
    # a lap with no recorded time still ends when the next one starts (as in race.py)
    ends = ours.sort_values("lap").groupby(["year", "circuit", "acronym"])["start"].shift(-1)
    ours["line"] = (ours.start + ours.time).fillna(ends)
    # after a red flag on lap 1 the feed stamps that lap with the restart: it ended when lap 2 began
    late = (ours.lap == 1) & (ends.reindex(ours.index) < ours.start)
    ours.loc[late, "line"] = ends[late]
    cars = cars.merge(ours[["year", "circuit"]].drop_duplicates())
    laps = pd.read_parquet(src / "laps.parquet").rename(columns={"lap_number": "lap"})
    laps = laps.merge(cars).merge(ours, on=["year", "circuit", "acronym", "lap"], how="left")
    laps = laps.sort_values(["session_key", "driver_number", "lap"], ignore_index=True)
    pits = pd.read_parquet(src / "pit.parquet").rename(columns={"lap_number": "lap"})
    pits = pits.merge(cars).merge(ours, on=["year", "circuit", "acronym", "lap"])
    return laps, pits, cars


def pit_visits(pits: pd.DataFrame) -> pd.DataFrame:
    """When each car entered the lane, from the time in the lane and when it crossed the line."""
    p = pits[pits.lane_duration.notna()].copy()
    p["after"] = p.date.astype("datetime64[ns, UTC]").astype("int64") / 1e9 - p.line   # line -> leaving the lane
    p["before"] = p.lane_duration - p.after                                             # entering -> line
    good = p[(p.source == "openf1") & (p.lane_duration < LONG_LANE_S) & p.after.between(-5, LONG_LANE_S)]
    ends = {}
    for (circuit, year), g in good.groupby(["circuit", "year"]):
        spread = {k: g[k].quantile(.8) - g[k].quantile(.2) for k in ("before", "after")}
        side = min(spread, key=spread.get)                # the end of the lane with no box between it and the line
        ends[circuit, year] = (side, g[side].median(), spread[side], len(g))
    circuit_end = {}
    for c in {c for c, _ in ends}:
        circuit_end[c] = min((v for (k, _), v in ends.items() if k == c), key=lambda v: v[2])[:2]
    p["side"] = [circuit_end[c][0] for c in p.circuit]
    p["fixed"] = [ends[c, y][1] if (c, y) in ends and ends[c, y][0] == circuit_end[c][0] and ends[c, y][2] < 1 else circuit_end[c][1]
                  for c, y in zip(p.circuit, p.year)]
    p["enter"] = np.where(p.side == "before", p.line - p.fixed, p.line + p.fixed - p.lane_duration)
    return p


def build(src: Path, out: Path = ASSETS) -> None:
    outlines = {f["properties"]["id"]: f for f in json.loads((src / "circ.geojson").read_text())["features"]}
    laps, pits, cars = tables(src)
    visits = pit_visits(pits)
    tracks = {}
    for c in sorted(laps.circuit.unique()):
        t = track(c, src, outlines)
        v = np.array(t["v"])
        clock = np.r_[0, np.cumsum(1 / v)]
        clock /= clock[-1]
        # sectors end where a car at the usual speeds is after the usual share of a quick lap
        q = laps[(laps.circuit == c) & laps.duration_sector_1.notna() & laps.duration_sector_3.notna() & laps.time.notna()]
        q = q[q.time < q.groupby("year").time.transform("quantile", .25)]
        s1, s3 = (q.duration_sector_1 / q.time).median(), (q.duration_sector_3 / q.time).median()
        t["sectors"] = [round(float(np.interp(x, clock, np.arange(N + 1) / N)), 4) for x in (s1, 1 - s3)]
        g = visits[(visits.circuit == c) & (visits.lane_duration < LONG_LANE_S)]
        t["pit"] |= {"line_first": bool(g.side.iloc[0] == "before"), "lane_s": round(float(g.lane_duration.median()), 1)}
        tracks[c] = t
        print(f"{c:20s} {t['length']} m  fit {t['fit_m']} m  sectors {t['sectors']}  pit {t['pit']}", flush=True)
    (out / "sim_tracks.json").write_text(json.dumps(tracks, separators=(",", ":")))

    cols = laps[["year", "circuit", "acronym", "lap", "duration_sector_1", "duration_sector_3"]]
    cols = cols.rename(columns={"duration_sector_1": "s1", "duration_sector_3": "s3"}).dropna(subset=["s1", "s3"], how="all")
    cols = cols.drop_duplicates(["year", "circuit", "acronym", "lap"]).sort_values(["year", "circuit", "acronym", "lap"])
    cols.to_csv(out / "sim_timing.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})

    # the grid: each car's first recorded place
    first = pd.read_parquet(src / "position.parquet").sort_values("date").drop_duplicates(["session_key", "driver_number"])
    cars = cars.merge(first[["session_key", "driver_number", "position"]], how="left")
    # Miami 2025: laps 1-24 are missing or have no start time from the bundled laps but known elsewhere. Keep when each ended,
    # and when lap 1 began
    stamp = laps.date_start.astype("datetime64[ns, UTC]").astype("int64").where(laps.date_start.notna()) / 1e9
    span = laps.groupby(["year", "circuit"]).start.transform(lambda q: q.isna().mean())
    after = stamp.sort_index().groupby([laps.session_key, laps.driver_number]).shift(-1)
    lost = laps.assign(end=after.fillna(stamp + laps.lap_duration))[(span > 0.2) & laps.start.isna()].dropna(subset=["end"])
    races = {}
    for (y, c), g in cars.groupby(["year", "circuit"]):
        v = visits[(visits.year == y) & (visits.circuit == c)].dropna(subset=["enter"])
        v = v.drop_duplicates(["acronym", "lap"]).sort_values("enter")
        races[f"{y}|{c}"] = {
            "cars": {r.acronym: [r.team_name, r.team_colour] for r in g.itertuples()},
            **({"lost": [[r.acronym, int(r.lap), round(r.end, 2)] for r in m.sort_values("lap").itertuples()],
                "start": round(float(laps[(laps.year == y) & (laps.circuit == c) & (laps.lap == 1)].date_start.min().timestamp()), 2)}
               if len(m := lost[(lost.year == y) & (lost.circuit == c)]) else {}),
            "grid": g.sort_values("position").acronym.tolist(),
            "pits": [[r.acronym, int(r.lap), round(r.enter, 2), round(r.lane_duration, 2),
                      None if pd.isna(r.stop_duration) else round(r.stop_duration, 1)] for r in v.itertuples()]}
    (out / "sim_pits.json").write_text(json.dumps(races, separators=(",", ":")))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Build the Track tab's data")
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--fetch-gps", action="store_true", help="download DIR/gps from OpenF1 first (about 4 minutes)")
    a = ap.parse_args(argv)
    if a.fetch_gps:
        fetch_gps(a.src)
    build(a.src)


if __name__ == "__main__":
    main()
