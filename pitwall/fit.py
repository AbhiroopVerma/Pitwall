"""Learn every engine parameter from real races, and build the datasets that score it.

    python -m pitwall.fit            # fit on 2023-24, write assets/params.json

What is measured, per circuit where there is enough data (shrunk towards the overall value):
- pit loss: in-lap + out-lap - 2 x pace before the stop, green-flag stops, and the share of
  it on the in-lap (about 15%, but about 80% where the box is past the line: Monaco, Montreal)
- tyre ageing w: slope of fuel-corrected lap time within a stint
- new-set gain D(age) = d0 + d1 * age: pace before a stop vs laps 2-5 on the new set
- tyre curve: how much slower a lap is at each tyre age, for simulating our own stops (web/drive.js)
- normal stint length: 90th percentile, by compound
- pass hazard: P(pass this lap | within 1 s), logit = a_circuit + b * tyre advantage / 10
- rival stop hazard: logit on x = tyre age / normal stint
- cover: P(a car boxes the lap after a car within 5 s of it boxed)
- traffic: rejoin error, seconds really lost per predicted second in the queue, and the chance
  of a further stop (traffic.py)
- reactions: P(a car boxes next lap) on tyre wear, safety cars, and neighbours that just boxed;
  and P(tyres that look too old really mean one more stop) (traffic.py)
- form: each car's pace against the field in earlier races of the season, written to assets/form.json
- rival rationality beta and discount gamma, by the likelihood of real stops (traffic.py)
- new-set fade, and the cycle-gap spread (sigma0, pace error, incident share) by maximum
  likelihood on real pit cycles
"""
from __future__ import annotations

import json
import math
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd

from .model import (FOLLOW_S, Params, base_pace_gap, car_state, cycle_gap, field_at, live_norm,
                    pace_gap, traffic_cost)
from .race import DRY, FORM, Race, forms, is_dry, list_races, load_race
from .traffic import QUEUE_LAPS, REACT, Game

TRAIN = (2023, 2024)
TEST = (2025, 2026)
SHRINK = 10.0  # observations worth of pull towards the overall value
INCIDENT_S = 12.0  # a cycle missed by more than this went wrong in a way lap times cannot show


def dry_races(years) -> list[Race]:
    return [load_race(y, c) for y, c in list_races() if y in years and is_dry(y, c)]


def logistic(X: np.ndarray, y: np.ndarray, l2: np.ndarray | float = 1e-3, iters: int = 50) -> np.ndarray:
    """L2-penalised logistic regression by Newton steps (first column = bias, not penalised)."""
    b = np.zeros(X.shape[1])
    pen = np.diag(np.broadcast_to(np.asarray(l2, float), (X.shape[1],))).copy()
    pen[0, 0] = 0.0
    for _ in range(iters):
        pr = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
        w = np.clip(pr * (1 - pr), 1e-6, None)
        step = np.linalg.solve((X.T * w) @ X + pen, X.T @ (pr - y) + pen @ b)
        b -= step
        if np.max(np.abs(step)) < 1e-7:
            break
    return b


def shrunk(groups: dict, overall: float, k: float = SHRINK) -> dict:
    return {c: float((len(v) * np.mean(v) + k * overall) / (len(v) + k)) for c, v in groups.items() if v}


# ---------------------------------------------------------------------------------------
# Row builders. Each reads one race; all are reused by evaluate.py on unseen seasons.

def _clean_mask(r: Race) -> pd.DataFrame:
    m = ~r.pit_in & ~r.pit_out & r.y.notna()
    m = m & ~pd.DataFrame(np.repeat(r.neutral.values[:, None], m.shape[1], 1), m.index, m.columns)
    return m & (m.index.values[:, None] > 1)


def stint_rows(r: Race) -> tuple[list, list, list]:
    """(wear slopes, stint lengths (compound, laps), stop rows) for one race."""
    clean = _clean_mask(r)
    slopes, lengths, stops = [], [], []
    for car in r.cars:
        laps = r.y.index[r.y[car].notna() | r.pit_in[car]]
        if len(laps) == 0:
            continue
        pits = [int(l) for l in laps if r.pit_in.at[l, car]]
        bounds = [laps.min() - 1] + pits + [laps.max()]
        for a, b in zip(bounds[:-1], bounds[1:]):
            stint = [l for l in laps if a < l <= b]
            comp = r.compound.at[b, car] if b in r.compound.index else None
            if comp in DRY and np.isfinite(r.age.at[b, car]):
                lengths.append((comp, int(r.age.at[b, car])))
            cl = [l for l in stint if clean.at[l, car]]
            if len(cl) >= 8:
                y = r.y.loc[cl, car]
                y = y[(y - y.median()).abs() < 2]
                if len(y) >= 8:
                    slopes.append(float(np.polyfit(y.index.values.astype(float), y.values, 1)[0]))
        for i, p in enumerate(pits):
            nxt = pits[i + 1] if i + 1 < len(pits) else r.laps_total + 1
            if r.neutral.get(p, True) or r.neutral.get(p + 1, True) or p + 1 not in r.y.index:
                continue
            pre = [l for l in range(p - 5, p) if l in clean.index and clean.at[l, car]]
            post = [l for l in range(p + 2, min(p + 6, nxt)) if l in clean.index and clean.at[l, car]]
            ref = r.y.loc[pre, car].median() if len(pre) >= 2 else np.nan
            cost = r.y.at[p, car] + r.y.at[p + 1, car] - 2 * ref
            stops.append(dict(car=car, lap=p, age=float(r.age.at[p, car]),
                              cost=float(cost) if 10 < cost < 45 else np.nan,
                              share=float((r.y.at[p, car] - ref) / cost) if 10 < cost < 45 else np.nan,
                              pre=float(r.y.loc[pre[-3:], car].median()) if len(pre) >= 2 else np.nan,
                              pre_lap=float(np.mean(pre[-3:])) if pre else np.nan,
                              post=float(r.y.loc[post, car].median()) if len(post) >= 2 else np.nan,
                              post_lap=float(np.mean(post)) if post else np.nan))
    return slopes, lengths, stops


TYRE_AGES = np.array([1, 3, 6, 10, 15, 20, 30, 40])


def fit_tyre_curve(races: list[Race]) -> list[list[float]]:
    """Seconds slower than on a one-lap-old set, by tyre age. Each car's own pace and each lap's
    track are averaged out within a race, so only the tyre is left."""
    X, Y = [], []
    for r in races:
        rows = [(l, c, y, r.age.at[l, c]) for c in r.cars for l, y in r.clean(c, r.laps_total).items()
                if np.isfinite(r.age.at[l, c])]
        if len(rows) < 100:
            continue
        laps, cars, y, age = zip(*rows)
        bend = [np.interp(age, TYRE_AGES, row) for row in np.eye(len(TYRE_AGES))[1:]]
        M = np.column_stack([y, *bend])
        groups = [np.unique(g, return_inverse=True)[1] for g in (laps, cars)]
        for _ in range(60):
            for g in groups:
                M = M - (pd.DataFrame(M).groupby(g).transform("mean")).to_numpy()
        Y.append(M[:, 0]); X.append(M[:, 1:])
    slower = np.linalg.lstsq(np.concatenate(X), np.concatenate(Y), rcond=None)[0]
    return [[int(a), round(float(s), 3)] for a, s in zip(TYRE_AGES, [0.0, *slower])]


def pass_rows(r: Race) -> list[tuple[float, int, int]]:
    """(tyre advantage of the car behind, passed next lap, laps it has already followed without
    passing) for every lap a car starts within 1 s of the car ahead."""
    out = []
    busy = r.pit_in | r.pit_out
    streak: dict = {}
    for n in r.line.index[:-1]:
        if n < 2 or n + 1 not in r.line.index or r.neutral.at[n] or r.neutral.at[n + 1]:
            continue
        row = r.line.loc[n].dropna().sort_values()
        cars, te = list(row.index), row.values
        for i in range(1, len(cars)):
            a, f = cars[i - 1], cars[i]
            if not 0 < te[i] - te[i - 1] < FOLLOW_S:
                continue
            if busy.at[n, a] or busy.at[n, f] or busy.at[n + 1, a] or busy.at[n + 1, f]:
                continue
            a1, f1 = r.line.at[n + 1, a], r.line.at[n + 1, f]
            if np.isfinite(a1) and np.isfinite(f1):
                k = streak.get((f, a, n - 1), 0)
                passed = int(f1 < a1)
                out.append((float(r.age.at[n, a] - r.age.at[n, f]), passed, k))
                if not passed:
                    streak[(f, a, n)] = k + 1
    return out


def hazard_rows(r: Race, p: Params) -> tuple[list, list]:
    """Rival stop hazard rows (x, stopped) and cover rows (defending, gap, x, covered)."""
    stop, cover = [], []
    T = r.laps_total
    needs = {}
    for l in r.line.index:
        if l < 2 or l >= T - 1:
            continue
        for car in r.cars:
            if not r.has(car, l - 1) or not r.has(car, l):
                continue
            st = car_state(r, car, l - 1, p)  # state for driving lap l
            if st is None or st.compound not in DRY:
                continue
            needs[(car, l)] = st
            if st.needs_stop and not r.neutral.get(l, False):
                stop.append((st.age / live_norm(r, p, st.compound, l - 1), int(r.pit_in.at[l, car])))
    for l in r.line.index:
        if l < 3 or l >= T - 2 or r.neutral.get(l, False) or r.neutral.get(l + 1, False):
            continue
        for x in r.cars:
            if not r.pit_in.at[l, x] or not r.has(x, l - 1):
                continue
            for y in r.cars:
                st = needs.get((y, l + 1))
                if y == x or st is None or not st.needs_stop or r.pit_in.at[l, y] or st.age < 5:
                    continue
                g = r.line.at[l - 1, x] - r.line.at[l - 1, y]  # + = x was behind y
                if np.isfinite(g) and abs(g) < 5.0:
                    cover.append((float(g > 0), abs(g), st.age / live_norm(r, p, st.compound, l),
                                  int(r.pit_in.at[l + 1, y])))
    return stop, cover


def cycle_rows(r: Race, p: Params, max_gap: float = 5.0) -> list[dict]:
    """Real pit cycles between two cars within `max_gap` before the first one boxed.

    Prediction is made at t = s1 - 1 from laps <= t, with both stop laps as they happened.
    Outcome is the real gap at the end of the second car's out-lap.
    """
    out = []
    for x in r.cars:
        for s1 in r.stop_laps(x, r.laps_total):
            t = s1 - 1
            if t < 5:
                continue
            for y in r.cars:
                if y == x or not r.has(y, t) or not r.has(x, t):
                    continue
                g = r.gap(x, y, t)
                if not np.isfinite(g) or abs(g) >= max_gap:
                    continue
                later = [s for s in r.stop_laps(y, r.laps_total) if s > t]
                if not later or later[0] == s1 or later[0] > s1 + 20:
                    continue
                s2 = later[0]
                nxt = [s for s in r.stop_laps(x, r.laps_total) if s > s1]
                if nxt and nxt[0] <= s2 + 1:
                    continue
                E = s2 + 1
                if E not in r.line.index or any(r.neutral.get(l, True) for l in range(t, E + 1)):
                    continue
                sx, sy = car_state(r, x, t, p), car_state(r, y, t, p)
                if sx is None or sy is None or not (sx.needs_stop and sy.needs_stop):
                    continue
                actual = r.gap(x, y, E)
                if not np.isfinite(actual):
                    continue
                loss = p.loss(r.circuit)
                dx, dy = p.fresh(r.circuit, sx.age + (s1 - t - 1)), p.fresh(r.circuit, sy.age + (s2 - t - 1))
                fld = field_at(r, t)
                trx = traffic_cost(r, x, t, s1, loss, sx.pace - dx, max(2, min(6, E - s1 - 1)), p, (y,), fld)[0]
                tr_y = traffic_cost(r, y, t, s2, loss, sy.pace - dy, 2, p, (x,), fld)[0]
                pi = pace_gap(r, x, y, t, p, sx, sy)
                mu, _ = cycle_gap(g, t, s1, s2, pi, dx, dy, loss, loss, trx, tr_y, p.fresh_fade)
                out.append(dict(year=r.year, circuit=r.circuit, first=x, second=y, t=t, s1=s1,
                                s2=s2, m=s2 - s1, gap=g, pi=pi, mu=mu,
                                late=max(0, E - s1 - 3),
                                traffic=trx, actual=actual, ahead=int(actual < 0)))
    return out


def fit_spread(cyc: pd.DataFrame) -> tuple[float, float, float, float]:
    """(fade, sigma0, sigma_pace, incident) from cycles predicted with fade = 0."""
    res0 = (cyc.actual - cyc.mu).values
    late = cyc.late.values.astype(float)
    ok = np.abs(res0) < INCIDENT_S
    fade = float(np.sum(late[ok] * res0[ok]) / max(np.sum(late[ok] ** 2), 1e-9))
    res = res0 - fade * late
    n = (cyc.s2 + 1 - cyc.t).values.astype(float)
    wide = np.exp(-0.5 * res ** 2 / 30.0 ** 2) / (np.sqrt(2 * np.pi) * 30.0)
    best = None
    for s0 in np.arange(0.5, 5.01, 0.1):
        for sp in np.arange(0.0, 1.21, 0.01):
            var = s0 ** 2 + (sp * n) ** 2
            narrow = np.exp(-0.5 * res ** 2 / var) / np.sqrt(2 * np.pi * var)
            for e in np.arange(0.0, 0.31, 0.01):
                ll = np.sum(np.log((1 - e) * narrow + e * wide + 1e-300))
                if best is None or ll > best[0]:
                    best = (ll, s0, sp, e)
    return fade, float(best[1]), float(best[2]), float(best[3])


def base_pace_rows(r: Race, p: Params, ahead: int = 15) -> list[float]:
    """Error of the race-so-far pace difference in predicting the next `ahead` laps, s/lap,
    for neighbouring cars once both have the same number of stops (as after a cycle)."""
    out = []
    w = p.wear_at(r.circuit)
    for t in range(20, r.laps_total - ahead, 10):
        order = r.order(t) if t in r.line.index else []
        for a, b in zip(order[:-1:2], order[1::2]):
            if len(r.stop_laps(a, t)) != len(r.stop_laps(b, t)) or not r.stop_laps(a, t):
                continue
            base = base_pace_gap(r, a, b, t, p)
            ca, cb = r.clean(a, t + ahead), r.clean(b, t + ahead)
            both = ca.index.intersection(cb.index)
            both = both[(both > t)]
            stopped_since = r.stop_laps(a, t + ahead)[-1] > t or r.stop_laps(b, t + ahead)[-1] > t
            if base is None or len(both) < 8 or stopped_since:
                continue
            real = ((ca[both] - cb[both]) - w * (r.age.loc[both, a] - r.age.loc[both, b])).median()
            out.append(float(real - base))
    return out


# ---------------------------------------------------------------------------------------
# Traffic and the pit game (traffic.py)

BETAS = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0)
GAMMAS = (0.7, 0.8, 0.9, 1.0)


def over_races(fn, keys: list) -> list:
    """fn(race key) -> list of rows, over many races at once, one process each."""
    with ProcessPoolExecutor() as ex:
        return [x for rows in ex.map(fn, keys) for x in rows]


def dry_keys(years) -> list[tuple[int, str]]:
    return [(y, c) for y, c in list_races() if y in years and is_dry(y, c)]


def rejoin_rows(p: Params, key: tuple[int, str]) -> list[dict]:
    """Every green stop with clear running after it: where the car was predicted to rejoin, and
    the seconds it then really lost against its expected new-set pace."""
    r, out = load_race(*key), []
    for x in r.cars:
        stops = r.stop_laps(x, r.laps_total)
        for s in stops:
            t, end = s - 1, s + 1 + QUEUE_LAPS
            if t < 6 or end > r.laps_total or not all(r.has(x, l) for l in range(t, end + 1)):
                continue
            if any(r.neutral.get(l, True) for l in range(t, end + 1)) or any(s < q <= end for q in stops):
                continue
            after = r.y.loc[s + 2:end, x]
            g = Game(r, t, p)
            pl = g.players.get(x)
            if pl is None or not pl.stops.any() or x not in g.field or after.isna().any():
                continue
            new = pl.state.pace - p.fresh(r.circuit, pl.state.age)
            own = r.line.at[t, x] + 2 * g.field[x][3] + g.loss
            errors = []
            for c, (last, line, _, lap_s, _) in g.field.items():
                if c == x or not r.has(c, s + 1) or r.pit_in.loc[t:s + 1, c].any():
                    continue
                gap = own - (line + (s + 1 - last) * lap_s)
                if abs(gap) < 8:
                    errors.append(gap - (r.line.at[s + 1, x] - r.line.at[s + 1, c]))
            behind = [c for c in r.running(t) if r.line.at[t, c] > r.line.at[t, x] and r.has(c, s + 1)]
            j = g.rejoin(x)
            old = traffic_cost(r, x, t, s, g.loss, new, QUEUE_LAPS, p, (), g.field)[0]
            out.append(dict(year=r.year, circuit=r.circuit, car=x, lap=s, errors=errors,
                            lost=float(after.sum() - QUEUE_LAPS * new), predicted=j.cost, single=old,
                            queue=len(j.queue), jumped=j.jumped_by,
                            really_jumped=sum(r.line.at[s + 1, c] < r.line.at[s + 1, x] for c in behind)))
    return out


RED_FLAG_S = 300.0     # two cars with a lap this long: the race was stopped, and tyres are free
FORM_HALF_LIFE = 4     # races; set by hand


def red_laps(r: Race) -> set[int]:
    return set(r.line.index[(r.line.diff() > RED_FLAG_S).sum(axis=1) >= 2])


def react_rows(p: Params, key: tuple[int, str]) -> list[list]:
    """[Game.stop_features on the next lap..., boxed on it] for every car owing a stop."""
    r, out = load_race(*key), []
    red = red_laps(r)
    for t in range(2, r.laps_total - 1):
        if t not in r.line.index or t + 1 not in r.line.index or red & {t, t + 1}:
            continue
        g = Game(r, t, p)
        for c, pl in g.players.items():
            if pl.state.needs_stop and pl.state.compound in DRY and r.has(c, t + 1):
                out.append([*g.stop_features(pl.state, 1)[0], int(r.pit_in.at[t + 1, c])])
    return out


def extra_rows(p: Params, key: tuple[int, str]) -> list[list]:
    """[laps needed / normal stint, laps left, stopped again] for finishers no rule makes stop."""
    r, out = load_race(*key), []
    T = r.laps_total
    for t in range(6, T - 1, 5):
        for c in r.cars:
            if r.last_lap(c, T) < 0.9 * T or not r.has(c, t):
                continue
            s = car_state(r, c, t, p)
            if s is None or (len(r.compounds_used(c, t)) < 2 and not s.stops):
                continue
            left = T - t
            needed = left / max(live_norm(r, p, k, t) for k in DRY) if s.compound == "?" else \
                (s.age - 1 + left) / live_norm(r, p, s.compound, t)
            out.append([needed, left, int(any(x > t for x in r.stop_laps(c, T)))])
    return out


def race_form(curve: list, key: tuple[int, str]) -> list[tuple[str, float]]:
    """(car, seconds slower than the usual car on equal tyres, per 90 s lap) over one whole race."""
    r = load_race(*key)
    ages, slower = zip(*curve)
    rows = [(l, c, y - np.interp(r.age.at[l, c], ages, slower)) for c in r.cars
            for l, y in r.clean(c, r.laps_total).items() if np.isfinite(r.age.at[l, c])]
    if len(rows) < 100:
        return [[]]
    d = pd.DataFrame(rows, columns=["lap", "car", "y"])
    car = pd.Series(0.0, index=d.car.unique())
    for _ in range(30):         # each lap's level, then each car's, until they settle
        lap = (d.y - d.car.map(car)).groupby(d.lap).median()
        car = (d.y - d.lap.map(lap)).groupby(d.car).median()
        car -= car.median()
    n = d.groupby("car").size()
    return [[(c, min(float(car[c] / d.y.median() * 90), 3.0)) for c in car.index if n[c] >= 15]]


def write_form(p: Params) -> None:
    """For each race, every car's average form in the races before it that season."""
    keys = list_races()
    seen: dict = {}
    out = {}
    for (year, circuit), rows in zip(keys, over_races(partial(race_form, p.tyre_curve), keys)):
        season = seen.setdefault(year, {})
        out[f"{year} {circuit}"] = {
            c: [round(float(np.average(v, weights=0.5 ** (np.arange(len(v))[::-1] / FORM_HALF_LIFE))), 4), len(v)]
            for c, v in season.items()}
        for c, v in rows:
            season.setdefault(c, []).append(v)
    FORM.write_text(json.dumps(out, separators=(",", ":")))
    forms.cache_clear()


def again_rows(p: Params, key: tuple[int, str]) -> list[tuple[float, int]]:
    """(laps left / longest normal stint, stopped again) for every green stop by a finisher."""
    r, out = load_race(*key), []
    for c in r.cars:
        if r.last_lap(c, r.laps_total) < r.laps_total:
            continue
        stops = r.stop_laps(c, r.laps_total)
        for s in stops:
            if 6 <= s < r.laps_total - 1 and not r.neutral.get(s, False):
                longest = max(live_norm(r, p, k, s - 1) for k in DRY)
                out.append(((r.laps_total - s) / longest, int(stops[-1] > s)))
    return out


def play_rows(p: Params, settings: list, every: int, key: tuple[int, str]) -> list[list]:
    """[year, boxed next lap, P(boxes next lap) for each (beta, gamma)] for every car with a stop
    to make."""
    r, out = load_race(*key), []
    for t in range(6, r.laps_total - 2, every):
        if t + 1 not in r.line.index or r.neutral.get(t, True) or r.neutral.get(t + 1, True):
            continue
        g = Game(r, t, p)
        if not g.players:
            continue
        plays = [g.equilibrium(b, gm) for b, gm in settings]
        for c, pl in g.players.items():
            if pl.stops[0] and pl.state.compound in DRY and r.has(c, t + 1):
                out.append([r.year, int(r.pit_in.at[t + 1, c])] + [float(q[c][0]) for q in plays])
    return out


def fit_traffic(p: Params, years=TRAIN, say=print) -> Params:
    """Add the traffic and pit-game parameters to a fitted 1v1 model."""
    keys = dry_keys(years)
    write_form(p)
    R = np.array(over_races(partial(react_rows, p), keys), float)
    p.react_beta = dict(zip(REACT, logistic(R[:, :-1], R[:, -1]).tolist()))
    X = np.array(over_races(partial(extra_rows, p), keys), float)
    p.extra_beta = logistic(np.column_stack([np.ones(len(X)), X[:, 0], np.log(X[:, 1])]), X[:, 2]).tolist()

    again = np.array(over_races(partial(again_rows, p), keys))
    p.again_beta = logistic(np.column_stack([np.ones(len(again)), again[:, 0]]), again[:, 1]).tolist()

    err = np.concatenate([x["errors"] for x in over_races(partial(rejoin_rows, p), keys) if x["errors"]])
    p.rejoin_sd = float(1.4826 * np.median(np.abs(err - np.median(err))))
    p.traffic_price = 1.0
    d = pd.DataFrame(over_races(partial(rejoin_rows, p), keys))
    d = d[d.lost.abs() < 3 * QUEUE_LAPS]        # beyond 3 s a lap it was not traffic
    p.traffic_price = float(max(0.0, np.polyfit(d.predicted, d.lost, 1)[0]))

    settings = [(0.0, 1.0)] + [(b, g) for b in BETAS[1:] for g in GAMMAS]
    rows = np.array(over_races(partial(play_rows, p, settings, 4), keys))
    y, q = rows[:, 1:2], np.clip(rows[:, 2:], 1e-6, 1 - 1e-6)
    ll = np.mean(y * np.log(q) + (1 - y) * np.log(1 - q), 0)
    p.nash_beta, p.nash_gamma = settings[int(np.argmax(ll))]

    say("  boxing next lap  " + ", ".join(f"{k} {v:+.2f}" for k, v in p.react_beta.items()) + f" ({len(R)} car-laps)")
    say(f"  one more stop    {np.round(p.extra_beta, 2).tolist()} on laps needed / normal stint, log laps left ({len(X)})")
    say(f"  rejoin error     {p.rejoin_sd:.2f}s ({len(err)} gaps)")
    say(f"  traffic price    {p.traffic_price:.2f}s really lost per predicted second ({len(d)} stops)")
    say(f"  another stop     {np.round(p.again_beta, 2).tolist()} on laps left / longest stint")
    say(f"  rival game       beta {p.nash_beta:g}, gamma {p.nash_gamma:g} ({len(rows)} car-laps); "
        "log-likelihood per car-lap by beta:")
    for b in BETAS:
        best = max(l for l, (bb, _) in zip(ll, settings) if bb == b)
        say(f"    beta {b:<5g} {best:.5f}")
    return p


# ---------------------------------------------------------------------------------------

def fit(years=TRAIN, verbose: bool = True) -> Params:
    races = dry_races(years)
    p = Params(fitted_on=f"{years[0]}-{years[-1]}, {len(races)} dry races")
    say = print if verbose else (lambda *a, **k: None)

    slopes, lengths, stops = {}, {}, {}
    for r in races:
        s, l, st = stint_rows(r)
        slopes.setdefault(r.circuit, []).extend(s)
        lengths.setdefault(r.circuit, []).extend(l)
        stops.setdefault(r.circuit, []).extend(st)

    allslope = np.concatenate([v for v in slopes.values() if v])
    p.wear_default = float(np.median(allslope))
    p.tyre_curve = fit_tyre_curve(races)
    p.wear = shrunk({c: [float(np.clip(x, -0.2, 0.3)) for x in v] for c, v in slopes.items()},
                    p.wear_default)

    costs = {c: [s["cost"] for s in v if np.isfinite(s["cost"])] for c, v in stops.items()}
    p.pit_loss_default = float(np.median(np.concatenate([v for v in costs.values() if v])))
    p.pit_loss = {c: float(np.median(v)) for c, v in costs.items() if len(v) >= 5}
    shares = {c: [s["share"] for s in v if np.isfinite(s["share"])] for c, v in stops.items()}
    p.in_share_default = float(np.median(np.concatenate([v for v in shares.values() if v])))
    p.in_share = {c: float(np.clip(np.median(v), 0, 1)) for c, v in shares.items() if len(v) >= 5}

    allstint = pd.DataFrame([x for v in lengths.values() for x in v], columns=["c", "n"])
    p.stint_norm_default = {c: int(np.percentile(g.n, 90)) for c, g in allstint.groupby("c")}
    p.stint_norm = {}
    for circ, v in lengths.items():
        df = pd.DataFrame(v, columns=["c", "n"])
        p.stint_norm[circ] = {c: int(np.percentile(g.n, 90)) for c, g in df.groupby("c") if len(g) >= 5}

    # New-set gain, corrected for the old set ageing over the gap between the laps compared.
    rows = []
    for circ, v in stops.items():
        w = p.wear_at(circ)
        for s in v:
            if np.isfinite(s["pre"]) and np.isfinite(s["post"]):
                dval = s["pre"] - s["post"] + w * (s["post_lap"] - s["pre_lap"])
                if abs(dval) < 5:
                    rows.append((circ, s["age"], dval))
    D = pd.DataFrame(rows, columns=["c", "age", "d"])
    p.fresh_age = float(np.polyfit(D.age, D.d, 1)[0])
    resid = D.d - p.fresh_age * D.age
    p.fresh0_default = float(resid.median())
    p.fresh0 = shrunk({c: list(resid[D.c == c]) for c in D.c.unique()}, p.fresh0_default)

    # Pass hazard with circuit intercepts pulled towards the overall one.
    circs, X, Y, K = [], [], [], []
    for r in races:
        for adv, passed, k in pass_rows(r):
            circs.append(r.circuit); X.append(adv); Y.append(passed); K.append(k)
    cl = sorted(set(circs))
    M = np.zeros((len(X), 2 + len(cl)))
    M[:, 0], M[:, 1] = 1.0, np.clip(X, -15, 15) / 10.0
    for i, c in enumerate(circs):
        M[i, 2 + cl.index(c)] = 1.0
    b = logistic(M, np.array(Y, float), np.array([0.0, 1e-3] + [5.0] * len(cl)))
    p.pass_a_default, p.pass_b = float(b[0]), float(b[1])
    p.pass_a = {c: float(b[0] + b[2 + i]) for i, c in enumerate(cl)}
    # Pairs differ: a car that keeps failing to pass is probably one that cannot. With a Beta
    # prior on each pair's hazard, after k failed laps it is h * kappa / (kappa + k).
    h0 = 1 / (1 + np.exp(-M @ b))
    Yv, Kv = np.array(Y, float), np.array(K, float)
    best = None
    for kappa in np.exp(np.linspace(np.log(0.5), np.log(200), 80)):
        h = h0 * kappa / (kappa + Kv)
        ll = np.sum(Yv * np.log(h) + (1 - Yv) * np.log(1 - h))
        if best is None or ll > best[0]:
            best = (ll, kappa)
    p.pass_kappa = float(best[1])

    stop, cover = [], []
    for r in races:
        s, c = hazard_rows(r, p)
        stop += s; cover += c
    S = np.array(stop)
    p.stop_beta = logistic(np.column_stack([np.ones(len(S)), S[:, 0], S[:, 0] ** 2]), S[:, 1]).tolist()
    C = np.array(cover)
    p.cover_beta = logistic(np.column_stack([np.ones(len(C)), C[:, 0], C[:, 1] / 4.0, C[:, 2]]),
                            C[:, 3]).tolist()

    bp = np.array([x for r in races for x in base_pace_rows(r, p)])
    p.sigma_base = float(1.4826 * np.median(np.abs(bp - np.median(bp))))  # robust sd

    # Fade of the new-set gain, then the cycle-gap spread, on real cycles. The spread is a
    # mixture: a normal whose width grows with the pace error times the laps of the cycle,
    # plus a small share of incidents (slow stop, damage, penalty) that lap times cannot see.
    p.fresh_fade = 0.0
    cyc = pd.DataFrame([row for r in races for row in cycle_rows(r, p)])
    p.fresh_fade, p.sigma0, p.sigma_pace, p.incident = fit_spread(cyc)
    res = cyc.actual - cyc.mu - p.fresh_fade * cyc.late

    say(f"Fitted on {p.fitted_on}")
    say(f"  pit loss         {p.pit_loss_default:.1f}s overall, {len(p.pit_loss)} circuits "
        f"({min(p.pit_loss.values()):.1f} to {max(p.pit_loss.values()):.1f}s)")
    say(f"  in-lap share     {p.in_share_default:.2f} overall "
        f"({min(p.in_share.values()):.2f} to {max(p.in_share.values()):.2f})")
    say(f"  tyre ageing w    {p.wear_default:.3f}s/lap")
    say(f"  tyre curve       {', '.join(f'{s:.2f}s at {a} laps' for a, s in p.tyre_curve[1:])}")
    say(f"  new-set gain D   {p.fresh0_default:.2f} + {p.fresh_age:.3f} x age  s/lap  ({len(D)} stops)")
    say(f"  stint norm p90   {p.stint_norm_default}")
    say(f"  pass hazard      equal tyres {1 / (1 + math.exp(-p.pass_a_default)):.1%}/lap, "
        f"10 laps fresher {1 / (1 + math.exp(-p.pass_a_default - p.pass_b)):.1%}/lap, "
        f"kappa {p.pass_kappa:.1f} ({len(Y)} laps)")
    say(f"  stop hazard      {np.round(p.stop_beta, 2).tolist()} on age/norm ({len(S)} laps)")
    say(f"  cover            {np.round(p.cover_beta, 2).tolist()}  base rate {C[:, 3].mean():.0%} "
        f"({len(C)} chances)")
    say(f"  post-cycle pace  error {p.sigma_base:.3f}s/lap ({len(bp)} pairs)")
    say(f"  new-set fade     {p.fresh_fade:.3f}s/lap after the second lap")
    say(f"  cycle gap        median miss {np.median(res):+.2f}s, sigma0 {p.sigma0:.2f}s, "
        f"pace error {p.sigma_pace:.2f}s/lap, incidents {p.incident:.1%} ({len(cyc)} real cycles)")
    return fit_traffic(p, years, say)


def main() -> None:
    p = fit()
    p.save()
    print("wrote pitwall/assets/params.json")


if __name__ == "__main__":
    main()
