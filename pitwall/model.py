"""The pit-cycle model: who is ahead once both cars have stopped, and does it hold to the flag.

In free air a 1v1 race is separable: each car's best stop just minimises its own race time,
and the rival's timing does not matter. The rival matters only through track position:
who comes out of the pit cycle in front, and whether the car behind can pass. So the
model is built around one pit cycle.

Pace (all measured from 2023-24 lap times, see fit.py)
    lap time on the current set     = P + w * laps from now
    lap time on a new set           = P + w * laps from now - D(age of the old set)
    D(age) = d0 + d1 * age          about 1.1 s/lap, less `fade` after the second lap
    in-lap / out-lap                = share of the pit loss L, by circuit (where the box is)

Gap once both have stopped, compared at the end of the later out-lap E:
    G = g + pi * (E - t) - D_us * n_us + D_them * n_them + (L_us - L_them) + traffic
where g is the gap now (+ = we trail), pi our pace minus theirs, n the laps each car has
done on its new set by E (each lap after the second counts `fade` less). Fuel and tyre
ageing cancel between the two cars. About 5% of real cycles go wrong for reasons no
lap-time model sees (slow stop, damage, penalty): `incident` covers them as a coin flip.

The undercut in one line: boxing next lap, we lead after the cycle if the rival stays out
    N* = smallest m with  g + pi * (m + 2) - m * D_us < 0
laps after our stop. Everything else is the probability they stay out that long, and the
chance the order changes on track afterwards.
"""
from __future__ import annotations

import json
import math

import numpy as np
from dataclasses import dataclass, field, asdict
from pathlib import Path

from .race import Race, DRY, FUEL_S_PER_LAP

PARAMS = Path(__file__).resolve().parent / "assets" / "params.json"
NEUTRAL_RATIO = {"SC": 0.67, "VSC": 0.81}  # stop cost vs green, measured on 2023-24
FOLLOW_S = 1.0          # within this, the car behind is racing the car ahead
TRAFFIC_S = 1.5         # a car this close ahead on the road when we rejoin can hold us up
LAP_NOISE_S = 0.3       # spread of a measured gap, s
HORIZON = 20            # laps of rival stop timing considered after a decision
STOP_MARGIN = 0.02      # a stop must beat waiting by this much: it cannot be undone


def phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


@dataclass
class Params:
    """Every number the engine uses. Fitted by fit.py on 2023-24 unless marked assumed."""
    pit_loss: dict = field(default_factory=dict)        # circuit -> green stop cost, s
    pit_loss_default: float = 22.5
    in_share: dict = field(default_factory=dict)        # circuit -> share of the loss on the in-lap
    in_share_default: float = 0.15
    stint_norm: dict = field(default_factory=dict)      # circuit -> compound -> p90 stint laps
    stint_norm_default: dict = field(default_factory=lambda: {"SOFT": 24, "MEDIUM": 30, "HARD": 40})
    fresh0: dict = field(default_factory=dict)          # circuit -> d0, s/lap
    fresh0_default: float = 0.9
    fresh_age: float = 0.015                            # d1, s/lap per lap of old-set age
    wear: dict = field(default_factory=dict)            # circuit -> s/lap of tyre ageing
    wear_default: float = 0.044
    pass_a: dict = field(default_factory=dict)          # circuit -> logit of pass/lap at equal tyres
    pass_a_default: float = -2.5
    pass_b: float = 0.8                                 # logit per 10 laps fresher
    pass_kappa: float = 10.0                            # pair-to-pair spread: lower = more
    stop_beta: list = field(default_factory=lambda: [-4.0, 2.0, 0.0])   # on x = age / norm
    cover_beta: list = field(default_factory=lambda: [-1.5, 0.5, -0.5, 1.0])
    fresh_fade: float = 0.2  # new-set gain lost on each lap after the second, s/lap
    sigma0: float = 1.3      # spread of the cycle gap, s
    sigma_pace: float = 0.75 # error in the measured pace difference, s/lap: compounds per lap
    incident: float = 0.05   # share of cycles decided by something lap times cannot see
    sigma_base: float = 0.15 # error of the race-so-far pace difference over the next laps, s/lap
    # traffic.py only: the 1v1 engine does not read these
    rejoin_sd: float = 1.5     # error in where a car rejoins, s
    traffic_price: float = 1.0 # seconds really lost per second the queue model predicts
    again_beta: list = field(default_factory=lambda: [-10.7, 10.75])  # P(another stop) on laps left / longest stint
    again_cost: float = 1.0    # share of a pit loss that extra stop costs
    nash_beta: float = 0.0     # how strongly rivals play for places (0 = the fitted hazard alone)
    nash_gamma: float = 0.9    # discount per lap on places gained by stopping later
    react_beta: dict = field(default_factory=lambda: {   # logit that a car boxes next lap (Game._hazards)
        "one": -7.2, "worn": 4.1, "offset": 1.0, "short": 1.3, "late": -1.5, "must": 0.5,
        "sc_new": 2.1, "sc_2nd": 1.5, "undercut": 1.4, "ahead_boxed": 0.5})
    extra_beta: list = field(default_factory=lambda: [-11.9, 6.4, 1.36])  # logit that worn tyres mean one
                               # more stop, on laps needed / normal stint and log laps left
    form_laps: float = 10.0    # earlier races count like this many laps when measuring pace
    # drive.js only: seconds a lap is slower than on a new set, as [tyre age, s] points
    tyre_curve: list = field(default_factory=lambda: [[1, 0.0], [10, 1.0], [40, 2.0]])
    fitted_on: str = "defaults"

    # -- lookups ---------------------------------------------------------------------
    def loss(self, circuit: str, flag: str | None = None) -> float:
        base = self.pit_loss.get(circuit, self.pit_loss_default)
        return base * NEUTRAL_RATIO.get(flag or "", 1.0)

    def in_lap_share(self, circuit: str) -> float:
        return self.in_share.get(circuit, self.in_share_default)

    def norm(self, circuit: str, compound: str) -> int:
        return int(self.stint_norm.get(circuit, {}).get(compound,
                   self.stint_norm_default.get(compound, 30)))

    def max_norm(self, circuit: str) -> int:
        return max(self.norm(circuit, c) for c in DRY)

    def fresh(self, circuit: str, old_age: float) -> float:
        """D: s/lap a new set is faster than carrying on with the old one."""
        return self.fresh0.get(circuit, self.fresh0_default) + self.fresh_age * old_age

    def wear_at(self, circuit: str) -> float:
        return self.wear.get(circuit, self.wear_default)

    def pass_hazard(self, circuit: str, fresher_by: float, followed: int = 0) -> float:
        """P(the car behind passes on a lap it starts within FOLLOW_S), by its tyre advantage
        and the laps it has already followed this car without getting past."""
        a = self.pass_a.get(circuit, self.pass_a_default)
        h = sigmoid(a + self.pass_b * max(-15.0, min(15.0, fresher_by)) / 10.0)
        return h * self.pass_kappa / (self.pass_kappa + followed)

    def stop_hazard(self, age: float, norm: float, offset: float = 0.0) -> float:
        b = self.stop_beta
        x = age / norm
        return sigmoid(b[0] + b[1] * x + b[2] * x * x + offset)

    def cover(self, defending: bool, gap: float, age: float, norm: float) -> float:
        """P(they box the lap after we box), when we are within a few seconds of each other."""
        b = self.cover_beta
        return sigmoid(b[0] + b[1] * float(defending) + b[2] * abs(gap) / 4.0 + b[3] * age / norm)

    # -- persistence -----------------------------------------------------------------
    def save(self, path: Path = PARAMS) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=1, sort_keys=True))

    @classmethod
    def load(cls, path: Path = PARAMS) -> "Params":
        if not Path(path).exists():
            return cls()
        return cls(**json.loads(Path(path).read_text()))


# ---------------------------------------------------------------------------------------
# The pit cycle

def _gain(d: float, n: int, fade: float) -> float:
    """Total seconds a new set gains over n laps against carrying on with the old one."""
    return d * n - fade * max(0, n - 2)


def cycle_gap(g: float, t: int, s_us: int | None, s_them: int | None, pi: float,
              d_us: float, d_them: float, loss_us: float, loss_them: float,
              traffic_us: float = 0.0, traffic_them: float = 0.0,
              fade: float = 0.0) -> tuple[float, int]:
    """(expected gap at E, E). s = lap a car boxes at the end of, None = no stop to come."""
    stops = [s for s in (s_us, s_them) if s is not None]
    E = max(stops) + 1 if stops else t  # no stops to come: the cycle is over, compare now
    n_us = max(0, E - s_us - 1) if s_us is not None else 0
    n_them = max(0, E - s_them - 1) if s_them is not None else 0
    G = (g + pi * (E - t) - _gain(d_us, n_us, fade) + _gain(d_them, n_them, fade)
         + (loss_us if s_us is not None else 0.0) - (loss_them if s_them is not None else 0.0)
         + traffic_us - traffic_them)
    return G, E


def cycle_sd(p: "Params", laps: int) -> float:
    return math.hypot(p.sigma0, p.sigma_pace * max(laps, 1))


def pace_gap(race: Race, us: str, them: str, t: int, p: "Params",
             a: "CarState", b: "CarState") -> float:
    """Our pace minus theirs, s/lap. Median of same-lap differences over the last 5 laps both
    ran clean on their current sets, corrected to today's tyre-age difference. Pairing laps
    cancels fuel, track evolution and lap-to-lap conditions."""
    ca, cb = race.stint_clean(us, t), race.stint_clean(them, t)
    both = ca.index.intersection(cb.index)
    if len(both) >= 2:
        w = p.wear_at(race.circuit)
        da = race.age.loc[both, us] - race.age.loc[both, them]
        diff = (ca[both] - cb[both]) - w * da + w * (a.age - b.age)
        return float(diff.tail(5).median())
    return a.pace - b.pace


def base_pace_gap(race: Race, us: str, them: str, t: int, p: "Params") -> float | None:
    """Our pace minus theirs on equal tyres, over the race so far: same-lap differences on laps
    both ran clean with the same number of stops behind them, corrected for tyre age. Used
    after the cycle, where a pace difference is held for many laps and a few laps of new-set
    running would say little."""
    ca, cb = race.clean(us, t), race.clean(them, t)
    both = ca.index.intersection(cb.index)
    if len(both) < 3:
        return None
    sa = np.searchsorted(race.stop_laps(us, t), both.values, side="left")
    sb = np.searchsorted(race.stop_laps(them, t), both.values, side="left")
    same = both[sa == sb]
    if len(same) < 3:
        return None
    w = p.wear_at(race.circuit)
    diff = (ca[same] - cb[same]) - w * (race.age.loc[same, us] - race.age.loc[same, them])
    return float(diff.median())


def following_laps(race: Race, us: str, them: str, t: int) -> int:
    """Laps in a row, up to t, that the car behind has been within FOLLOW_S without passing."""
    n, lap = 0, t - 1
    ahead_us = race.gap(us, them, t) < 0
    while lap >= 2 and race.has(us, lap) and race.has(them, lap):
        g = race.gap(us, them, lap)
        if not (0 < abs(g) < FOLLOW_S) or (g < 0) != ahead_us:
            break
        if race.pit_in.at[lap, us] or race.pit_in.at[lap, them]:
            break
        n, lap = n + 1, lap - 1
    return n


def undercut_laps(g: float, pi: float, d_us: float, fade: float = 0.0,
                  max_m: int = 40) -> int | None:
    """N*: laps the rival must stay out after we box next lap for us to lead after the cycle."""
    for m in range(1, max_m + 1):
        if g + pi * (m + 2) - _gain(d_us, m, fade) < 0:
            return m
    return None


def _overtake(margin: float, closing: float, laps: int, hazard: float, kappa: float = 1e9,
              followed: int = 0) -> float:
    """P(a car `margin` s behind, gaining `closing` s/lap, passes within `laps`). Each lap it
    follows without passing lowers its hazard: h * kappa / (kappa + laps followed)."""
    if laps <= 0:
        return 0.0
    if margin <= FOLLOW_S:
        reach = 0
    elif closing <= 0:
        return 0.0
    else:
        reach = math.ceil((margin - FOLLOW_S) / closing)
    n = laps - reach
    if n <= 0:
        return 0.0
    stay, k = 1.0, (followed if reach == 0 else 0)
    for _ in range(n):
        stay *= 1.0 - hazard * kappa / (kappa + k)
        k += 1
    return 1.0 - stay


_x, _w = np.polynomial.hermite_e.hermegauss(7)
_GH = list(zip(_x.tolist(), (_w / _w.sum()).tolist()))


def p_ahead_at_flag(G: float, sd: float, laps_after: int, pace_after: float,
                    fresher_us: float, circuit: str, p: "Params",
                    followed: int = 0) -> tuple[float, float]:
    """(P ahead at the flag, P ahead after the cycle) from the cycle gap G.

    pace_after: our pace minus theirs after the cycle, s/lap (+ = we are slower).
    fresher_us: laps our tyres are fresher than theirs after the cycle.
    """
    z = G / sd
    lead = phi(-z)
    # mean margin on each side of the normal
    pdf = math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
    lead_by = (-G + sd * pdf / max(lead, 1e-9)) if lead > 1e-9 else 0.0
    trail_by = (G + sd * pdf / max(1 - lead, 1e-9)) if lead < 1 - 1e-9 else 0.0
    # The pace difference after the cycle is uncertain, and whether a chaser arrives before the
    # flag is a knife edge, so average over it (Gauss-Hermite, 7 points).
    h_them, h_us = p.pass_hazard(circuit, -fresher_us), p.pass_hazard(circuit, fresher_us)
    lose_it = take_it = 0.0
    for x, wt in _GH:
        pa = pace_after + p.sigma_base * x
        lose_it += wt * _overtake(lead_by, pa, laps_after, h_them, p.pass_kappa,
                                  followed if G < 0 else 0)
        take_it += wt * _overtake(trail_by, -pa, laps_after, h_us, p.pass_kappa,
                                  followed if G > 0 else 0)
    flag = lead * (1 - lose_it) + (1 - lead) * take_it
    e = p.incident
    return (1 - e) * flag + e * 0.5, (1 - e) * lead + e * 0.5


# ---------------------------------------------------------------------------------------
# State read from the race at lap t (only laps <= t)

def live_norm(race: Race, p: Params, compound: str, t: int) -> int:
    """Normal stint length for this compound in THIS race so far: the circuit's history,
    raised once the field shows longer stints. Each car's longest stint on the compound up to
    lap t counts (ongoing stints too, since every car's tyre age is public); the 70th
    percentile over cars is used once at least 5 cars have run it."""
    key = (compound, t)
    cache = race.__dict__.setdefault("_norm_cache", {})
    if key not in cache:
        prior = p.norm(race.circuit, compound) if compound in DRY else p.max_norm(race.circuit)
        if compound in DRY:
            mask = (race.compound.index <= t)
            ages = race.age[mask].where(race.compound[mask] == compound)
            longest = ages.max().dropna()
            if len(longest) >= 5:
                prior = max(prior, int(np.percentile(longest.values, 70)))
        cache[key] = prior
    return cache[key]

@dataclass
class CarState:
    code: str
    compound: str           # on the lap being driven
    age: int                # tyre age on the lap being driven
    pace: float             # fuel-corrected, current stint
    stops: list[int]
    needs_stop: bool        # must use a second compound, or tyres cannot reach the flag
    just_boxed: bool        # boxed at the end of lap t: out-lap cost still to pay
    in_cycle_done: bool = False


def field_offset(race: Race, p: Params, t: int, prior: float = 3.0) -> float:
    """Logit shift of the rival stop hazard, learned from this race's field up to lap t.

    Stop rates move between seasons (2026 cars run far longer stints), so the hazard is
    recalibrated live: log((stops seen + k) / (stops the model expected + k)) over every car
    that needed a stop on every lap so far. k = `prior` keeps it near zero early on.
    """
    if "_field_rows" not in race.__dict__:
        obs, exp = {}, {}
        for l in race.line.index:
            if l < 2 or l >= race.laps_total - 1 or race.neutral.get(l, False):
                continue
            o = e = 0.0
            for car in race.cars:
                if not race.has(car, l - 1) or not race.has(car, l):
                    continue
                st = car_state(race, car, l - 1, p)
                if st is None or st.compound not in DRY or not st.needs_stop:
                    continue
                e += p.stop_hazard(st.age, live_norm(race, p, st.compound, l - 1))
                o += float(race.pit_in.at[l, car])
            obs[l], exp[l] = o, e
        race.__dict__["_field_rows"] = (obs, exp)
    obs, exp = race.__dict__["_field_rows"]
    o = sum(v for l, v in obs.items() if l <= t)
    e = sum(v for l, v in exp.items() if l <= t)
    return math.log((o + prior) / (e + prior))


def car_state(race: Race, car: str, t: int, p: Params) -> CarState | None:
    pace = race.pace(car, t)
    if pace is None or not race.has(car, t):
        return None
    compound, age = race.tyre(car, t)
    stops = race.stop_laps(car, t)
    if stops and len(race.stint_clean(car, t)) < 2:
        # Too few laps on the new set to measure it: old-set pace minus the new-set gain.
        old = race.clean(car, stops[-1])
        if len(old) >= 2:
            pace = float(old.tail(5).median()) - p.fresh(race.circuit, race.age.at[stops[-1], car])
    left = race.laps_total - t
    used = race.compounds_used(car, t)
    must = len(used) < 2 and not stops and bool(used)
    if compound == "?":  # just boxed: next set unknown, assume it reaches the flag
        long_way = left > max(live_norm(race, p, c, t) for c in DRY)
    else:
        long_way = age - 1 + left > live_norm(race, p, compound, t)
    return CarState(car, compound, age, pace, stops, must or long_way,
                    bool(race.pit_in.at[t, car]))


def field_at(race: Race, t: int) -> dict:
    """car -> (last lap, line time then, raw lap time now, tyre age next lap), from laps <= t."""
    fuel = FUEL_S_PER_LAP * (race.laps_total - t)
    out = {}
    for other in race.running(t):
        po = race.pace(other, t)
        last = race.last_lap(other, t)
        if po is not None and last >= t - 1:
            out[other] = (last, float(race.line.at[last, other]), po, po + fuel, race.tyre(other, t)[1])
    return out


def traffic_cost(race: Race, car: str, t: int, box: int, loss: float, new_pace: float,
                 laps: int, p: Params, ignore: tuple = (),
                 field: dict | None = None) -> tuple[float, str | None, float | None]:
    """Expected time lost behind slower cars after rejoining from a stop at the end of `box`.

    Every other car holds its recent pace and does not stop. A car up to TRAFFIC_S ahead on
    the road that is slower than our new-set pace holds us until we pass, lap by lap, with the
    circuit's pass hazard for our tyre advantage. Returns (seconds, car, road gap).
    """
    field = field if field is not None else field_at(race, t)
    if car not in field or laps <= 0:
        return 0.0, None, None
    t_own = race.line.at[t, car] + (box + 1 - t) * field[car][3] + loss
    worst = (0.0, None, None)
    for other, (last, line_last, po, lap_s, their_age) in field.items():
        if other == car or other in ignore:
            continue
        n = round((t_own - line_last) / lap_s)
        ahead_by = t_own - (line_last + n * lap_s)
        if ahead_by < 0:
            ahead_by += lap_s
        if not 0 <= ahead_by <= TRAFFIC_S:
            continue
        slower = po - new_pace  # s/lap they would hold us back
        if slower <= 0:
            continue
        h = p.pass_hazard(race.circuit, their_age + (box + 1 - t))
        lost, stuck = 0.0, 1.0
        for _ in range(laps):
            lost += stuck * slower
            stuck *= 1 - h
        if lost > worst[0]:
            worst = (lost, other, float(ahead_by))
    return worst


# ---------------------------------------------------------------------------------------
# Decision

@dataclass
class Option:
    label: str
    box_lap: int | None          # None = stay out and respond to their stop
    p_flag: float                # P(ahead at the flag)
    p_cycle: float               # P(ahead straight after the pit cycle)
    traffic: float = 0.0         # expected seconds lost to traffic after our stop
    traffic_car: str | None = None
    traffic_gap: float | None = None
    note: str = ""


@dataclass
class Decision:
    lap: int
    laps_total: int
    us: CarState
    them: CarState
    gap: float                   # + = we trail, once any stop in progress is paid for
    pi: float                    # our pace minus theirs, s/lap
    loss: float
    flag: str | None
    d_us: float
    d_them: float
    base_pi: float | None = None  # our pace minus theirs on equal tyres, race so far
    followed: int = 0            # laps the car behind has run within 1 s without passing
    nstar: int | None = None     # laps they must stay out after our stop for the undercut
    p_stay_nstar: float | None = None
    their_nstar: int | None = None
    phase: str = ""              # CYCLE | WE_STOPPED | THEY_STOPPED | NO_CYCLE
    options: list[Option] = field(default_factory=list)
    call: str = ""
    why: str = ""


class Engine:
    """One call per lap for `us` against `them`, from laps <= t only."""

    def __init__(self, race: Race, us: str, them: str, params: Params | None = None,
                 window: int = 5):
        self.race, self.us, self.them = race, us, them
        self.p = params or Params.load()
        self.window = window
        self._field: tuple | None = None

    def _flag(self, t: int) -> str | None:
        return "SC" if bool(self.race.neutral.get(t, False)) else None

    def _rival_stops(self, t: int, them: CarState, gap: float, our_box: int | None,
                     until: int) -> list[tuple[int | None, float]]:
        """P(they box at the end of lap q), q = t+1 .. until, then (None, rest)."""
        p, race = self.p, self.race
        norm = live_norm(race, p, them.compound, t)
        offset = field_offset(race, p, t)
        out, alive = [], 1.0
        for q in range(t + 1, min(until, race.laps_total - 1) + 1):
            age = them.age + (q - t - 1)
            h = p.stop_hazard(age, norm, offset)
            if our_box is not None and q == our_box + 1 and abs(gap) < p.loss(race.circuit):
                h = max(h, p.cover(gap < 0, gap, age, norm))
            out.append((q, alive * h))
            alive *= 1 - h
        out.append((None, alive))
        return out

    def _outcome(self, d: Decision, s_us: int | None, s_them: int | None,
                 tr_us: float, tr_them: float) -> tuple[float, float]:
        race, p, t = self.race, self.p, d.lap
        loss_us = p.loss(race.circuit, d.flag if s_us == t + 1 else None)
        loss_them = p.loss(race.circuit, d.flag if s_them == t + 1 else None)
        G, E = cycle_gap(d.gap, t, s_us, s_them, d.pi, d.d_us, d.d_them, loss_us, loss_them,
                         tr_us, tr_them, p.fresh_fade)
        # Before anyone stops, the gap is watched and the call is redone every lap, so only
        # the laps from the first stop to the end of the cycle are uncertain.
        if s_us is None and s_them is None:
            sd = LAP_NOISE_S  # nothing left in flight: the gap is measured
        else:
            first = min(x for x in (s_us, s_them) if x is not None)
            sd = cycle_sd(p, E - first + 1)
        age_us = (E - s_us) if s_us is not None else d.us.age + (E - t - 1)
        age_them = (E - s_them) if s_them is not None else d.them.age + (E - t - 1)
        w = p.wear_at(race.circuit)
        pace_base = d.base_pi
        if pace_base is None:
            # Not enough comparable laps: today's pace difference on equal tyres. If one car
            # is already on its new set, the other still carries the old-set penalty.
            pace_base = d.pi - w * (d.us.age - d.them.age)
            if d.phase == "THEY_STOPPED":
                pace_base -= d.d_us
            elif d.phase == "WE_STOPPED":
                pace_base += d.d_them
        followed = d.followed if (s_us is None and s_them is None) else 0
        return p_ahead_at_flag(G, sd, race.laps_total - E, pace_base + w * (age_us - age_them),
                               age_them - age_us, race.circuit, p, followed)

    def _traffic(self, d: Decision, car: CarState, box: int, rival: str) -> tuple:
        race, p, t = self.race, self.p, d.lap
        laps = max(2, min(6, race.laps_total - box - 1))
        new_pace = car.pace - p.fresh(race.circuit, car.age + (box - t - 1))
        loss = p.loss(race.circuit, d.flag if box == t + 1 else None)
        if self._field is None or self._field[0] != t:
            self._field = (t, field_at(race, t))
        return traffic_cost(race, car.code, t, box, loss, new_pace, laps, p, (rival,), self._field[1])

    def decide(self, t: int) -> Decision | None:
        race, p = self.race, self.p
        us, them = car_state(race, self.us, t, p), car_state(race, self.them, t, p)
        if us is None or them is None or t >= race.laps_total - 1:
            return None
        flag = self._flag(t)
        loss = p.loss(race.circuit)
        gap = race.gap(self.us, self.them, t)
        gap += (1 - p.in_lap_share(race.circuit)) * loss * (int(us.just_boxed) - int(them.just_boxed))
        d = Decision(t, race.laps_total, us, them, gap, pace_gap(race, self.us, self.them, t, p, us, them),
                     loss, flag,
                     p.fresh(race.circuit, us.age), p.fresh(race.circuit, them.age))
        d.base_pi = base_pace_gap(race, self.us, self.them, t, p)
        d.followed = following_laps(race, self.us, self.them, t)
        last = race.laps_total - 1
        boxes = [s for s in range(t + 1, min(t + self.window, last) + 1)
                 if us.needs_stop and (us.age + (s - t - 1)) >= 3]

        if us.needs_stop and them.needs_stop:
            d.phase = "CYCLE"
        elif us.needs_stop:
            d.phase = "THEY_STOPPED"
        elif them.needs_stop:
            d.phase = "WE_STOPPED"
        else:
            d.phase = "NO_CYCLE"
        d.nstar = undercut_laps(gap, d.pi, d.d_us, p.fresh_fade) if us.needs_stop else None
        d.their_nstar = (undercut_laps(-gap, -d.pi, d.d_them, p.fresh_fade)
                         if them.needs_stop else None)

        cache: dict = {}

        def tr(car: CarState, box: int, rival: str):
            key = (car.code, box)
            if key not in cache:
                cache[key] = self._traffic(d, car, box, rival)
            return cache[key]

        def value(s_us: int | None, s_them: int | None):
            t_us = tr(us, s_us, them.code) if s_us is not None else (0.0, None, None)
            t_th = tr(them, s_them, us.code) if s_them is not None else (0.0, None, None)
            return self._outcome(d, s_us, s_them, t_us[0], t_th[0])

        def respond(q: int) -> tuple[float, float]:
            """Our best stop after they box at q."""
            if not us.needs_stop:
                return value(None, q)
            best = (-1.0, 0.0)
            for s in range(q + 1, min(q + 15, last) + 1):
                v = value(s, q)
                if v[0] > best[0]:
                    best = v
            return best

        until = t + HORIZON
        if d.phase == "NO_CYCLE":
            pf, pc = value(None, None)
            d.options = [Option("run to the flag", None, pf, pc)]
        elif d.phase == "WE_STOPPED":
            pf = pc = 0.0
            for q, pr in self._rival_stops(t, them, gap, None, until):
                v = value(None, q if q is not None else min(until + 1, last))
                pf, pc = pf + pr * v[0], pc + pr * v[1]
            d.options = [Option("run to the flag", None, pf, pc)]
        else:
            for s in boxes:
                pf = pc = 0.0
                if d.phase == "THEY_STOPPED":
                    pf, pc = value(s, None)
                else:
                    for q, pr in self._rival_stops(t, them, gap, s, until):
                        if q is not None and q < s:      # they go first: we respond instead
                            v = respond(q)
                        elif q is None:
                            v = value(s, min(until + 1, last))
                        else:
                            v = value(s, q)
                        pf, pc = pf + pr * v[0], pc + pr * v[1]
                cost, car, rgap = tr(us, s, them.code)
                label = "box this lap" if s == t + 1 else f"box end of lap {s}"
                note = ""
                if race.laps_total - s > max(live_norm(race, p, c, t) for c in DRY):
                    note = "needs another stop later"
                d.options.append(Option(label, s, pf, pc, cost, car, rgap, note))
            if d.phase == "CYCLE":
                # Stay out and answer their stop. If they have not stopped by the end of the
                # window, box then.
                pf = pc = 0.0
                for q, pr in self._rival_stops(t, them, gap, None, t + self.window):
                    v = respond(q) if q is not None else (
                        value(min(t + self.window + 1, last), None) if not them.needs_stop else
                        self._late(d, t + self.window + 1, them, gap, until, value))
                    pf, pc = pf + pr * v[0], pc + pr * v[1]
                d.options.append(Option("stay out, respond to their stop", None, pf, pc))
            elif not boxes:
                pf, pc = value(None, None)
                d.options.append(Option("stay out", None, pf, pc))
        if d.nstar is not None and d.phase == "CYCLE":
            dist = self._rival_stops(t, them, gap, t + 1, t + 1 + HORIZON)
            d.p_stay_nstar = sum(pr for q, pr in dist if q is None or q >= t + 1 + d.nstar)
        self._call(d)
        return d

    def _late(self, d, s, them, gap, until, value) -> tuple[float, float]:
        """They have not stopped by lap s - 1 and we box at s. Uses only laps <= d.lap."""
        last = self.race.laps_total - 1
        s = min(s, last)
        dist = [(q, pr) for q, pr in self._rival_stops(d.lap, them, gap, s, until)
                if q is None or q >= s]
        total = sum(pr for _, pr in dist) or 1.0
        pf = pc = 0.0
        for q, pr in dist:
            v = value(s, q if q is not None else min(until + 1, last))
            pf, pc = pf + pr / total * v[0], pc + pr / total * v[1]
        return pf, pc

    def _call(self, d: Decision) -> None:
        if not d.options:
            d.call, d.why = "NO CALL", "no legal option"
            return
        best = max(d.options, key=lambda o: o.p_flag)
        wait = next((o for o in d.options if o.box_lap is None), None)
        if best.box_lap is not None and wait is not None and best.p_flag - wait.p_flag < STOP_MARGIN:
            best = wait  # near-ties go to waiting, which keeps every option open
        if best.box_lap == d.lap + 1:
            d.call = "BOX THIS LAP"
        elif best.box_lap is not None:
            d.call = f"PLAN: BOX END OF LAP {best.box_lap}"
        else:
            d.call = "STAY OUT"
        d.why = best.label


def explain(d: Decision) -> list[str]:
    """Plain lines for the pit wall."""
    lines = []
    side = "behind" if d.gap > 0 else "ahead of"
    lines.append(f"{abs(d.gap):.1f}s {side} {d.them.code}, pace {d.pi:+.2f}s/lap "
                 f"({'slower' if d.pi > 0 else 'faster'}), pit loss {d.loss:.1f}s"
                 + (f", {d.flag} out" if d.flag else ""))
    if d.phase == "CYCLE" and d.gap > 0:
        if d.nstar is None:
            lines.append("Undercut cannot work: the fresh-tyre gain never covers the gap.")
        else:
            lines.append(f"Undercut: box this lap and we lead if {d.them.code} stays out "
                         f"{d.nstar}+ laps after us (new set worth {d.d_us:.2f}s/lap). "
                         f"Chance they do: {d.p_stay_nstar:.0%}.")
    if d.phase == "CYCLE" and d.gap < 0 and d.their_nstar is not None:
        lines.append(f"Defence: {d.them.code}'s undercut works if we stay out "
                     f"{d.their_nstar}+ laps after they box. Covering next lap "
                     f"{'holds' if d.their_nstar > 1 else 'does NOT hold'} it.")
    if d.phase == "THEY_STOPPED":
        lines.append(f"{d.them.code} has done their stop; every lap we stay out costs about "
                     f"{d.d_us:.2f}s against a new set.")
    if d.phase == "WE_STOPPED":
        lines.append(f"Our stop is done. {d.them.code} still has to stop.")
    return lines
