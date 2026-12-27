"""Score every part of the engine on seasons it never saw (2025-26), against simple baselines.

    python -m pitwall.evaluate          # about 15 minutes, writes assets/eval.json

1. Pit cycle: given when both cars really stopped, who is ahead after the cycle?
   Baselines are logistic fits on 2023-24: gap alone, and gap plus laps between the stops.
2. Pass hazard: P(pass on a lap started within 1 s) vs a constant rate.
3. Rival stop hazard and cover response vs constant rates.
4. Live calls on real races: P(ahead at the flag) for the option the team really took, vs a
   gap-and-laps-left baseline. Calls cannot be scored directly: the other options never happened.
5. Traffic and the pit game (traffic.py): where a car rejoins, the seconds it loses there, when
   rivals stop under different rationality, and the calls of part 4 against the 1v1 engine.

    python -m pitwall.evaluate --field   # part 5 only
"""
from __future__ import annotations

import json
import math
import sys
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from .fit import (QUEUE_LAPS, TEST, TRAIN, cycle_rows, dry_keys, dry_races, hazard_rows, logistic,
                  over_races, pass_rows, play_rows, rejoin_rows)
from .model import Engine, Params, car_state, cycle_sd, field_offset, live_norm, phi
from .race import DRY, load_race
from .traffic import Game

OUT = Path(__file__).resolve().parent / "assets" / "eval.json"


def brier(p, y) -> float:
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def logloss(p, y) -> float:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _lr(X, y):
    X = np.column_stack([np.ones(len(X)), X])
    b = logistic(X, np.asarray(y, float))
    return lambda Z: 1 / (1 + np.exp(-np.column_stack([np.ones(len(Z)), Z]) @ b))


def cycle_prob(c: pd.DataFrame, p: Params) -> np.ndarray:
    sd = np.array([cycle_sd(p, int(n)) for n in (c.s2 + 1 - c.s1 + 1)])
    z = -c.mu.values / sd
    return (1 - p.incident) * np.array([phi(v) for v in z]) + p.incident * 0.5


def stop_rows_live(r, p: Params) -> list[tuple[float, float, int]]:
    """(hazard with live field recalibration, without it, stopped) per lap a car needed a stop."""
    out = []
    for l in r.line.index:
        if l < 2 or l >= r.laps_total - 1 or r.neutral.get(l, False):
            continue
        off = field_offset(r, p, l - 1)
        for car in r.cars:
            if not r.has(car, l - 1) or not r.has(car, l):
                continue
            st = car_state(r, car, l - 1, p)
            if st is None or st.compound not in DRY or not st.needs_stop:
                continue
            n = live_norm(r, p, st.compound, l - 1)
            out.append((p.stop_hazard(st.age, n, off), p.stop_hazard(st.age, n), int(r.pit_in.at[l, car])))
    return out


def pairs_at_lap5(race) -> list[tuple[str, str]]:
    lap = min(l for l in race.line.index if l >= 5)
    order = race.order(lap)[:8]
    out = []
    for i in range(0, len(order) - 1, 2):
        a, b = order[i], order[i + 1]
        out.append((a, b) if (i // 2) % 2 == 0 else (b, a))  # alternate which car is ours
    return out


def live_rows(races, p: Params, every: int = 2) -> list[dict]:
    rows = []
    for r in races:
        T = r.laps_total
        for us, them in pairs_at_lap5(r):
            fin = min(r.last_lap(us, T), r.last_lap(them, T))
            if fin < T:  # a car retired: no result to score against
                continue
            final = r.gap(us, them, T)
            eng = Engine(r, us, them, p)
            for t in range(6, T - 1, every):
                d = eng.decide(t)
                if d is None or not d.options:
                    continue
                boxed = bool(r.pit_in.at[t + 1, us]) if t + 1 in r.pit_in.index else False
                pick = next((o for o in d.options if o.box_lap == t + 1), None) if boxed else \
                    next((o for o in d.options if o.box_lap is None), None)
                if pick is None:
                    continue
                rows.append(dict(year=r.year, circuit=r.circuit, us=us, them=them, t=t,
                                 left=T - t, gap=r.gap(us, them, t), p=pick.p_flag,
                                 call=d.call, phase=d.phase, ahead=int(final < 0)))
    return rows


# ---------------------------------------------------------------------------------------
# 5. Traffic and the pit game

RIVALS = (0.0, 1.0, 3.0)     # rationalities scored beside the fitted one


def pair_forecast(game: Game, play: dict, us: str, them: str, boxed: bool, best: bool = False) -> float:
    """P(us ahead of them at the flag) given only whether we box on the next lap. If we stay out
    we are then taken to stop like a normal car, or with `best` at our best lap, which is what
    the 1v1 engine assumes."""
    pl, rival = game.players[us], play[them]
    mine = pl.prior.copy()
    if pl.stops[0]:
        if boxed:
            mine = np.eye(len(mine))[0]
            rival = game.reply(them, us, 0, play)
        elif len(mine) > 1:
            mine[0] = 0.0
            mine /= mine.sum()
            if best and pl.stops[1]:
                worth = np.where(pl.stops, game.grid(us, them) @ rival, -1.0)
                mine = np.eye(len(mine))[1 + int(np.argmax(worth[1:]))]
    return float(mine @ game.grid(us, them) @ rival)


def versus_rows(variants: list, every: int, key: tuple[int, str]) -> list[dict]:
    """The decisions of live_rows, with the field model's forecast under each set of parameters
    beside the 1v1 engine's."""
    r = load_race(*key)
    rows, games = live_rows([r], variants[0], every), {}
    for x in rows:
        t = x["t"]
        if t not in games:
            games[t] = []
            for p in variants:
                g = Game(r, t, p)
                games[t].append((g, g.equilibrium()))
        boxed = bool(r.pit_in.at[t + 1, x["us"]]) if t + 1 in r.pit_in.index else False
        x["field"] = [pair_forecast(g, play, x["us"], x["them"], boxed) for g, play in games[t]]
        x["best"] = pair_forecast(*games[t][0], x["us"], x["them"], boxed, best=True)
    return rows


def stop_forecast_rows(variants: list, key: tuple[int, str]) -> list[list]:
    """Every real stop, against the nearest rivals still in play: the 1v1 engine's
    P(ahead at the flag) for boxing on that lap, then the field model's under each variant."""
    r, out = load_race(*key), []
    T = r.laps_total
    finish = {c: i for i, c in enumerate(r.order(T))}
    for us in finish:
        for s in r.stop_laps(us, T):
            t = s - 1
            if t < 6 or s >= T - 1:
                continue
            games = [Game(r, t, p) for p in variants]
            if us not in games[0].players or not games[0].players[us].stops[0]:
                continue
            plays = [g.equilibrium() for g in games]
            for them in [c for c in games[0].racing(us) if c in finish][:4]:
                d = Engine(r, us, them, variants[0]).decide(t)
                pick = next((o for o in d.options if o.box_lap == s), None) if d else None
                if pick is not None:
                    out.append([r.year, s, int(finish[us] < finish[them]), pick.p_flag]
                               + [pair_forecast(g, q, us, them, True) for g, q in zip(games, plays)])
    return out


def score_field(p: Params) -> dict:
    train, test = dry_keys(TRAIN), dry_keys(TEST)
    out: dict = {"beta": p.nash_beta, "gamma": p.nash_gamma, "traffic_price": p.traffic_price}
    print(f"\n5. Traffic and the pit game (rival beta {p.nash_beta:g}, gamma {p.nash_gamma:g})")

    rows = lambda keys: pd.DataFrame(over_races(partial(rejoin_rows, p), keys))
    tr, te = rows(train), rows(test)
    out["jumped"] = {"n": len(te), "mean": float(te.really_jumped.mean()),
                     "model_mae": float((te.jumped - te.really_jumped).abs().mean()),
                     "constant_mae": float((te.really_jumped - tr.really_jumped.mean()).abs().mean())}
    print(f"   Cars that jump us at a stop ({len(te)} stops, {out['jumped']['mean']:.1f} on average): "
          f"off by {out['jumped']['model_mae']:.2f} cars vs {out['jumped']['constant_mae']:.2f} for the average")
    tr, te = (d[d.lost.abs() < 3 * QUEUE_LAPS] for d in (tr, te))
    rmse = lambda f: float(np.sqrt(np.mean((te.lost - f) ** 2)))
    line = lambda c: np.polyval(np.polyfit(tr[c], tr.lost, 1), te[c])
    out["lost"] = {"n": len(te), "queue": rmse(line("predicted")), "single_car": rmse(line("single")),
                   "none": rmse(tr.lost.mean())}
    print(f"   Seconds lost over {QUEUE_LAPS} laps after a stop, rms error: queue {out['lost']['queue']:.2f}, "
          f"worst single car {out['lost']['single_car']:.2f}, no traffic {out['lost']['none']:.2f}")
    every = pd.concat([tr, te])
    clear = every.lost[every.queue == 0].mean()
    out["by_queue"] = []
    for lo, hi in [(0, 0), (1, 1), (2, 2), (3, 3), (4, 6)]:
        s = (every.queue >= lo) & (every.queue <= hi)
        x = every.lost[s] - clear
        out["by_queue"].append([f"{lo}-{hi}" if lo != hi else str(lo), int(s.sum()), float(x.mean()),
                                float(x.std() / math.sqrt(max(s.sum(), 1)))])
        print(f"   {out['by_queue'][-1][0]:>5s} cars within 8 s ahead: {x.mean():+.2f}s vs clear road "
              f"(+-{out['by_queue'][-1][3]:.2f}, n={s.sum()})")

    settings = [(0.0, 1.0), (p.nash_beta, p.nash_gamma)] + [(b, p.nash_gamma) for b in RIVALS[1:]]
    d = np.array(over_races(partial(play_rows, p, settings, 2), test))
    out["stops"] = {"n": len(d), "rows": [[b, brier(d[:, 2 + i], d[:, 1]), logloss(d[:, 2 + i], d[:, 1])]
                                          for i, (b, _) in enumerate(settings)]}
    print(f"   When rivals stop ({len(d)} car-laps), by rationality beta:")
    for b, br, ll in out["stops"]["rows"]:
        print(f"      beta {b:<4g} Brier {br:.4f}  log loss {ll:.4f}")

    variants = [p, replace(p, traffic_price=0.0)] + [replace(p, nash_beta=b) for b in RIVALS]
    v = pd.DataFrame(over_races(partial(versus_rows, variants, 2), test))
    F = np.array(v.field.tolist())
    pairs = v.groupby(["year", "circuit", "us"]).ngroup().values
    diff = (v.p - v.ahead) ** 2 - (F[:, 0] - v.ahead) ** 2
    by_pair = [diff[pairs == i].values for i in range(pairs.max() + 1)]
    rng = np.random.default_rng(0)      # whole pairs are resampled: laps of one race are not independent
    boot = [np.concatenate([by_pair[i] for i in rng.integers(0, len(by_pair), len(by_pair))]).mean()
            for _ in range(2000)]
    out["versus"] = {"n": len(v), "pairs": len(by_pair),
                     "engine": [brier(v.p, v.ahead), logloss(v.p, v.ahead)],
                     "field": [brier(F[:, 0], v.ahead), logloss(F[:, 0], v.ahead)],
                     "gain_95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                     "without_traffic": brier(F[:, 1], v.ahead),
                     "by_beta": [[b, brier(F[:, 2 + i], v.ahead)] for i, b in enumerate(RIVALS)]}
    print(f"   P(ahead at flag) on the {len(v)} decisions of part 4: Brier {out['versus']['field'][0]:.3f} "
          f"vs 1v1 engine {out['versus']['engine'][0]:.3f} "
          f"(gain 95% interval {out['versus']['gain_95'][0]:+.3f} to {out['versus']['gain_95'][1]:+.3f}, by pair)")
    out["versus"]["best_lap"] = brier(v.best, v.ahead)
    print(f"      if it too assumes we then stop at our best lap, like the engine: {out['versus']['best_lap']:.3f}")
    out["versus"]["by_laps_left"] = []
    for lo, hi in [(26, 99), (11, 25), (1, 10)]:
        s = ((v.left >= lo) & (v.left <= hi)).values
        out["versus"]["by_laps_left"].append([f"{lo}-{hi}", int(s.sum()), brier(v.p[s], v.ahead[s]),
                                              brier(F[s, 0], v.ahead[s])])
        print(f"      laps left {lo}-{hi}: {out['versus']['by_laps_left'][-1][3]:.3f} vs "
              f"{out['versus']['by_laps_left'][-1][2]:.3f}")
    print(f"      same model with traffic free: {out['versus']['without_traffic']:.4f} "
          f"(with it {out['versus']['field'][0]:.4f})")
    print("      by beta: " + ", ".join(f"{b:g}: {x:.4f}" for b, x in out["versus"]["by_beta"]))
    cal = v.groupby(pd.cut(F[:, 0], [0, .1, .3, .5, .7, .9, 1.0], include_lowest=True), observed=True)
    out["versus"]["calibration"] = [[str(i), float(m), int(n)] for i, (m, n) in
                                    cal.ahead.agg(["mean", "size"]).iterrows()]
    print("      calibration: " + "  ".join(f"{i}: {m:.0%} (n={n})" for i, m, n in out["versus"]["calibration"]))

    d = np.array(over_races(partial(stop_forecast_rows, variants[:2]), test))
    out["at_stops"] = {"n": len(d), **{k: [brier(d[:, i], d[:, 2]), logloss(d[:, i], d[:, 2])]
                                       for k, i in (("engine", 3), ("field", 4), ("without_traffic", 5))}}
    print(f"   P(ahead at flag) at real stops ({len(d)} stop-rival pairs): Brier "
          f"{out['at_stops']['field'][0]:.4f} vs 1v1 engine {out['at_stops']['engine'][0]:.4f}, "
          f"without traffic {out['at_stops']['without_traffic'][0]:.4f}")
    return out


def main(argv: list[str] | None = None) -> dict:
    if "--field" in (sys.argv[1:] if argv is None else argv):
        out = json.loads(OUT.read_text())
        out["field"] = score_field(Params.load())
        OUT.write_text(json.dumps(out, indent=1))
        return out
    p = Params.load()
    print(f"Parameters fitted on {p.fitted_on}. Scoring on {TEST[0]}-{TEST[-1]}.")
    train, test = dry_races(TRAIN), dry_races(TEST)
    out: dict = {"fitted_on": p.fitted_on, "test_races": len(test)}

    # 1. pit cycles
    ctr = pd.DataFrame([x for r in train for x in cycle_rows(r, p)])
    cte = pd.DataFrame([x for r in test for x in cycle_rows(r, p)])
    pm = cycle_prob(cte, p)
    gap_only = _lr(ctr[["gap"]].values, ctr.ahead)(cte[["gap"]].values)
    gap_m = _lr(np.column_stack([ctr.gap, ctr.m, ctr.gap * ctr.m]), ctr.ahead)(
        np.column_stack([cte.gap, cte.m, cte.gap * cte.m]))
    out["cycle"] = {"n": len(cte), "model": [brier(pm, cte.ahead), logloss(pm, cte.ahead)],
                    "gap_only": [brier(gap_only, cte.ahead), logloss(gap_only, cte.ahead)],
                    "gap_and_m": [brier(gap_m, cte.ahead), logloss(gap_m, cte.ahead)],
                    "median_miss_s": float(np.median(cte.actual - cte.mu))}
    print(f"\n1. Pit cycles ({len(cte)} real cycles, cars within 5 s before the first stop)")
    print(f"   {'':26s}{'Brier':>8s}{'log loss':>10s}")
    for k, name in [("model", "PITWALL cycle model"), ("gap_and_m", "logistic: gap, m, gap*m"),
                    ("gap_only", "logistic: gap only")]:
        print(f"   {name:26s}{out['cycle'][k][0]:8.3f}{out['cycle'][k][1]:10.3f}")
    print("   First stopper ahead after the cycle, by laps between the stops (m):")
    print(f"   {'m':>8s}{'n':>6s}{'real':>7s}{'model':>7s}")
    by_m = []
    for lo, hi in [(1, 1), (2, 2), (3, 4), (5, 8), (9, 20)]:
        s = (cte.m >= lo) & (cte.m <= hi)
        row = [f"{lo}-{hi}" if lo != hi else str(lo), int(s.sum()), float(cte.ahead[s].mean()),
               float(pm[s.values].mean())]
        by_m.append(row)
        print(f"   {row[0]:>8s}{row[1]:6d}{row[2]:7.0%}{row[3]:7.0%}")
    out["cycle"]["by_m"] = by_m

    # 2. pass hazard
    ptr = [x for r in train for x in pass_rows(r)]
    rows = [(r.circuit, adv, y, k) for r in test for adv, y, k in pass_rows(r)]
    base = float(np.mean([x[1] for x in ptr]))
    pp = [p.pass_hazard(c, a, k) for c, a, _, k in rows]
    yy = [y for _, _, y, _ in rows]
    out["pass"] = {"n": len(rows), "model": brier(pp, yy), "constant": brier([base] * len(yy), yy),
                   "model_ll": logloss(pp, yy), "constant_ll": logloss([base] * len(yy), yy)}
    print(f"\n2. Pass hazard ({len(rows)} laps started within 1 s)")
    print(f"   Brier {out['pass']['model']:.4f} vs constant {out['pass']['constant']:.4f};  "
          f"log loss {out['pass']['model_ll']:.4f} vs {out['pass']['constant_ll']:.4f}")
    adv = np.array([a for _, a, _, _ in rows]); yv = np.array(yy); pv = np.array(pp)
    for lo, hi in [(-99, -1), (0, 4), (5, 9), (10, 14), (15, 99)]:
        s = (adv >= lo) & (adv <= hi)
        print(f"   behind car fresher by {lo:>3}..{hi:<3}: real {yv[s].mean():5.1%}/lap, "
              f"model {pv[s].mean():5.1%}/lap  (n={s.sum()})")

    # 3. rival stop hazard and cover
    st_tr, cv_tr, st, cv = [], [], [], []
    for r in train:
        a, b = hazard_rows(r, p); st_tr += a; cv_tr += b
    for r in test:
        cv += hazard_rows(r, p)[1]
    C = np.array(cv)
    S = np.array([x for r in test for x in stop_rows_live(r, p)])
    pc = [p.cover(bool(dv), g, 1.0 * x, 1.0) for dv, g, x, _ in C]
    out["stop"] = {"n": len(S), "model": brier(S[:, 0], S[:, 2]), "no_live_offset": brier(S[:, 1], S[:, 2]),
                   "constant": brier([np.mean([y for _, y in st_tr])] * len(S), S[:, 2])}
    out["cover"] = {"n": len(C), "model": brier(pc, C[:, 3]),
                    "constant": brier([np.mean([c[3] for c in cv_tr])] * len(C), C[:, 3]),
                    "rate": float(C[:, 3].mean())}
    print(f"\n3. Rival stop hazard ({len(S)} laps): Brier {out['stop']['model']:.4f} "
          f"(without live recalibration {out['stop']['no_live_offset']:.4f}) vs constant {out['stop']['constant']:.4f}")
    print(f"   Cover next lap ({len(C)} chances, real rate {out['cover']['rate']:.0%}): "
          f"Brier {out['cover']['model']:.4f} vs constant {out['cover']['constant']:.4f}")

    # 4. live calls
    ltr = pd.DataFrame(live_rows(train[::3], p, every=4))
    lte = pd.DataFrame(live_rows(test, p))
    feat = lambda df: np.column_stack([df.gap / np.sqrt(df.left)])
    base = _lr(feat(ltr), ltr.ahead)(feat(lte))
    out["live"] = {"n": len(lte), "model": brier(lte.p, lte.ahead), "gap_baseline": brier(base, lte.ahead)}
    print(f"\n4. Live calls ({len(lte)} decisions, {lte.groupby(['year', 'circuit', 'us']).ngroups} "
          f"pairs): P(ahead at flag) for the option really taken")
    print(f"   Brier {out['live']['model']:.3f} vs gap/sqrt(laps left) baseline {out['live']['gap_baseline']:.3f}")
    rows = []
    for lo, hi in [(26, 99), (11, 25), (1, 10)]:
        s = (lte.left >= lo) & (lte.left <= hi)
        rows.append([f"{lo}-{hi}", int(s.sum()), brier(lte.p[s], lte.ahead[s]), brier(base[s.values], lte.ahead[s])])
        print(f"   laps left {rows[-1][0]:>6s}: model {rows[-1][2]:.3f}, baseline {rows[-1][3]:.3f}  (n={rows[-1][1]})")
    out["live"]["by_laps_left"] = rows
    bins = pd.cut(lte.p, [0, .1, .3, .5, .7, .9, 1.0], include_lowest=True)
    cal = lte.groupby(bins, observed=True).ahead.agg(["mean", "size"])
    print("   calibration: " + "  ".join(f"{str(i)}: {m:.0%} (n={n})" for i, (m, n) in cal.iterrows()))
    out["live"]["calibration"] = [[str(i), float(m), int(n)] for i, (m, n) in cal.iterrows()]
    out["field"] = score_field(p)
    OUT.write_text(json.dumps(out, indent=1))
    print(f"\nwrote {OUT.relative_to(OUT.parents[2])}")
    return out


if __name__ == "__main__":
    main()
