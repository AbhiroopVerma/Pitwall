"""Score every part of the engine on seasons it never saw (2025-26), against simple baselines.

    python -m pitwall.evaluate          # about 3 minutes, writes assets/eval.json

1. Pit cycle: given when both cars really stopped, who is ahead after the cycle?
   Baselines are logistic fits on 2023-24: gap alone, and gap plus laps between the stops.
2. Pass hazard: P(pass on a lap started within 1 s) vs a constant rate.
3. Rival stop hazard and cover response vs constant rates.
4. Live calls on real races: P(ahead at the flag) for the option the team really took, vs a
   gap-and-laps-left baseline. Calls cannot be scored directly: the other options never happened.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .fit import TEST, TRAIN, cycle_rows, dry_races, hazard_rows, logistic, pass_rows
from .model import Engine, Params, car_state, cycle_sd, field_offset, live_norm, phi
from .race import DRY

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


def main() -> dict:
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
    OUT.write_text(json.dumps(out, indent=1))
    print(f"\nwrote {OUT.relative_to(OUT.parents[2])}")
    return out


if __name__ == "__main__":
    main()
