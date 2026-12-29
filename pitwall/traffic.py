"""Traffic and the pit game: when to box with the whole field on the road.

The 1v1 engine in model.py asks who leads one rival after the pit cycle. This module keeps
its maths for every pair of cars and adds what a single rival cannot show:

1. The queue. Project every car to the moment we rejoin, and price the cars we would have to
   clear one at a time (queue_cost). Cars likely to box themselves count for less.
2. The objective. Expected places against the cars we are racing: the sum over them of
   P(ahead at the flag). With one rival this is the 1v1 objective.
3. The rivals. Each car picks its stop lap q with probability

       s_i(q)  ~  prior_i(q) * exp(beta * gamma^(q - t - 1) * [places_i(q) - average])

   prior is how real cars stop, reactions to safety cars and to neighbours that box
   included (Game._hazards); places_i(q) is that car's own expected places
   if it boxes at q while everyone else plays s. beta = 0 is the 1v1 engine's rival, a large
   beta is a perfectly rational one, and gamma discounts laps further ahead. The s that
   reproduces itself is the equilibrium (a quantal response equilibrium: Nash with noise).
4. The call. Our best stop lap against that equilibrium, with rivals free to react once they
   have seen us box.

Everything reads laps <= t only.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from .model import (_GH, CarState, FOLLOW_S, LAP_NOISE_S, STOP_MARGIN, Params,
                    car_state, field_at, field_offset, following_laps, live_norm)
from .race import DRY, Race

REACH_S = 8.0        # cars up to this far ahead of our rejoin point can be caught in the queue
MAX_QUEUE = 6        # cars cleared one by one; anything beyond is too far to matter
QUEUE_LAPS = 6       # laps after the out-lap over which traffic is priced
RACING_S = 15.0      # cars this close once every owed stop is paid are in the game
COVER_S = 5.0        # a car this close to one that boxes may answer
NEVER = 0            # a stop lap that means "does not stop again"
REACT = ("one", "worn", "offset", "short", "late", "must", "sc_new", "sc_2nd", "undercut", "ahead_boxed")
MAX_TRAIN = 10       # longest train tried when looking for the break-even

_NODES = np.array([x for x, _ in _GH])
_WEIGHTS = np.array([w for _, w in _GH])


# ---------------------------------------------------------------------------------------
# The queue

def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def queue_seconds(ahead: np.ndarray, slower: np.ndarray, fresher: np.ndarray, boxes: np.ndarray,
                  pass_a: float, pass_b: float, laps: int = QUEUE_LAPS) -> np.ndarray:
    """Expected seconds lost clearing a queue, one car at a time.

    Every row is one scenario, its columns the cars ahead of us, nearest first:
      ahead    seconds ahead on the road when we rejoin (inf = no car)
      slower   seconds a lap that car is slower than us on our new set
      fresher  laps our tyres are fresher than its tyres
      boxes    [row, car, lap] P(it boxes that lap); lap 0 includes "already gone"

    We run free until we reach the next car, then lose `slower` a lap until we pass it (the
    circuit's pass hazard) or it boxes, and go on to the one after.
    """
    R, M = ahead.shape
    h = _sigmoid(pass_a + pass_b * np.clip(fresher, -15, 15) / 10.0)
    prob = np.zeros((M + 1, R))    # P(m cars cleared)
    lost = np.zeros((M + 1, R))    # E[seconds lost; m cars cleared]
    prob[0] = 1.0
    for lap in range(laps):
        nprob, nlost = np.zeros_like(prob), np.zeros_like(lost)
        nprob[M], nlost[M] = prob[M], lost[M]
        for m in range(M):
            pr = prob[m]
            sofar = lost[m] / np.maximum(pr, 1e-12)
            gap = ahead[:, m] + sofar - (lap + 1) * slower[:, m]   # if we ran free this lap
            stuck = gap < FOLLOW_S / 2
            gone = boxes[:, m, lap]
            hold = np.where(stuck, np.minimum(FOLLOW_S / 2 - np.where(stuck, gap, 0.0),
                                              np.maximum(slower[:, m], 0.0)) * (1 - gone), 0.0)
            clear = np.where(stuck, 1 - (1 - h[:, m]) * (1 - gone), gone)
            after = pr * (sofar + hold)
            nprob[m] += pr * (1 - clear)
            nlost[m] += after * (1 - clear)
            nprob[m + 1] += pr * clear
            nlost[m + 1] += after * clear
        prob, lost = nprob, nlost
    return lost.sum(0)


@dataclass
class Rejoin:
    """Where one car comes out if it boxes at the end of the next lap."""
    jumped_by: float                       # expected cars now behind it that come out ahead
    queue: list[tuple[str, float]]         # (car, seconds ahead on the road), nearest first
    cost: float                            # expected seconds lost clearing them


# ---------------------------------------------------------------------------------------
# P(ahead at the flag) for a whole grid of stop laps at once

def p_ahead_grid(G, sd, laps_after, pace_after, fresher_us, circuit: str, p: Params,
                 followed: int = 0, following=True) -> np.ndarray:
    """model.p_ahead_at_flag (its first value) over arrays. `followed` counts only where
    `following` holds: a pit cycle ends any run of laps spent behind the same car."""
    G, sd, laps_after, pace_after, fresher_us, following = np.broadcast_arrays(
        *(np.asarray(a, float) for a in (G, sd, laps_after, pace_after, fresher_us, following)))
    z = G / sd
    lead = 0.5 * np.vectorize(math.erfc, otypes=[float])(z / math.sqrt(2.0))
    pdf = np.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
    lead_by = np.where(lead > 1e-9, -G + sd * pdf / np.maximum(lead, 1e-9), 0.0)
    trail_by = np.where(lead < 1 - 1e-9, G + sd * pdf / np.maximum(1 - lead, 1e-9), 0.0)
    a = p.pass_a.get(circuit, p.pass_a_default)
    N = int(max(laps_after.max(), 0)) + 1
    k = np.arange(N)

    # P(still behind after n laps spent close), one row per tyre difference on the grid.
    ages, row = np.unique(fresher_us, return_inverse=True)
    row = row.reshape(fresher_us.shape)

    def stay_table(sign: int, k0: int) -> np.ndarray:
        h = _sigmoid(a + p.pass_b * np.clip(sign * ages, -15, 15) / 10.0)[:, None]
        stay = np.cumprod(1 - h * p.pass_kappa / (p.pass_kappa + k0 + k), 1)
        return np.concatenate([np.ones((len(ages), 1)), stay], 1)

    tables = {(sign, k0): stay_table(sign, k0) for sign in (1, -1) for k0 in {0, followed}}

    def passes(margin, closing, sign, k0):
        """P(the car behind gets past): model._overtake over the grid."""
        close = margin <= FOLLOW_S
        with np.errstate(divide="ignore", invalid="ignore"):
            reach = np.where(close, 0.0, np.where(closing > 0, np.ceil((margin - FOLLOW_S) / closing), 1e9))
        n = np.clip(laps_after - reach, 0, N).astype(int)
        stay = tables[sign, 0][row, n]
        if followed:
            stay = np.where(close & k0 & (following > 0), tables[sign, followed][row, n], stay)
        return 1.0 - stay

    lose_it = take_it = 0.0
    for x, w in _GH:
        pa = pace_after + p.sigma_base * x
        lose_it = lose_it + w * passes(lead_by, pa, -1, G < 0)
        take_it = take_it + w * passes(trail_by, -pa, 1, G > 0)
    flag = lead * (1 - lose_it) + (1 - lead) * take_it
    return (1 - p.incident) * flag + p.incident * 0.5


# ---------------------------------------------------------------------------------------
# The game at one lap

@dataclass
class Player:
    state: CarState
    laps: np.ndarray        # stop laps open to it; NEVER = runs to the flag on this set
    prior: np.ndarray       # P(each), from the fitted hazard
    norm: float             # normal stint on this compound here

    @property
    def stops(self) -> np.ndarray:
        """Which entries are real stops. Empty of them: no stop left to make."""
        return self.laps != NEVER


class Game:
    """Every car's stop choice at the end of lap t. One game answers for any car in the field."""

    def __init__(self, race: Race, t: int, p: Params):
        self.race, self.t, self.p = race, t, p
        self.last = race.laps_total - 1
        self.flag = "SC" if bool(race.neutral.get(t, False)) else None
        self.loss = p.loss(race.circuit)
        self.longest = max(live_norm(race, p, c, t) for c in DRY)
        self.offset = field_offset(race, p, t)
        self.field = field_at(race, t)
        # laps in a row under a safety car (or VSC), and who boxed at the end of this one
        self.neutral_run = 0
        while bool(race.neutral.get(t - self.neutral_run, False)):
            self.neutral_run += 1
        self.boxed = [c for c in race.running(t) if race.pit_in.at[t, c] and race.has(c, t - 1)]
        states = {c: car_state(race, c, t, p) for c in race.running(t)}
        self.players = {c: self._player(s) for c, s in states.items() if s is not None}
        self._costs: dict = {}
        self._grids: dict = {}
        self._pairs: dict = {}

    def owed(self, laps: np.ndarray) -> np.ndarray:
        """Seconds expected for a further stop, if this one is made at the end of each lap.

        Boxing early leaves more laps than one set lasts. The 1v1 engine decides one cycle at a
        time and only notes this; a car choosing among every lap to the flag has to pay for it."""
        x = (self.race.laps_total - laps) / self.longest
        b = self.p.again_beta
        return np.where(laps == NEVER, 0.0, self.p.again_cost * self.loss * _sigmoid(b[0] + b[1] * x))

    # -- each car's own choices --------------------------------------------------------
    def stop_features(self, s: CarState, n: int) -> np.ndarray:
        """[lap t+1, t+2, ...; REACT] what a car owing a stop looks at when it decides to box.

        A safety car or a neighbour that just boxed moves the next lap only."""
        k, now = np.arange(n), np.arange(n) == 0
        norm, left = live_norm(self.race, self.p, s.compound, self.t), self.race.laps_total - self.t
        must = len(self.race.compounds_used(s.code, self.t)) < 2 and not s.stops
        behind, ahead = self._boxed_near(s)
        cols = {"one": 1.0,
                "worn": np.minimum((s.age + k) / norm, 1),
                "offset": self.offset,                                              # this race so far
                "short": np.clip((s.age - 1 + left) / norm - 1, 0, 0.3) / 0.3,      # set cannot reach the flag
                "late": left - k < 8,
                "must": must,                                                       # second compound still owed
                "sc_new": now & (self.neutral_run == 1),
                "sc_2nd": now & (self.neutral_run == 2),
                "undercut": now & behind,
                "ahead_boxed": now & ahead}
        return np.stack([np.broadcast_to(np.asarray(cols[c], float), n) for c in REACT], 1)

    def _hazards(self, s: CarState, n: int) -> np.ndarray:
        """P(it boxes at the end of lap t+1, t+2, ... | it has not yet)."""
        return _sigmoid(self.stop_features(s, n) @ [self.p.react_beta[c] for c in REACT])

    def _boxed_near(self, s: CarState) -> tuple[bool, bool]:
        """Did a car close behind, or close ahead, box at the end of this lap?"""
        race, t, c = self.race, self.t, s.code
        if s.age < 5 or not race.has(c, t - 1):
            return False, False
        gaps = [race.gap(o, c, t - 1) for o in self.boxed if o != c]
        return any(0 < g < COVER_S for g in gaps), any(-COVER_S < g <= 0 for g in gaps)

    def _extra_stop(self, s: CarState, norm: float) -> float:
        """P(a car whose tyres look too old for the distance stops again, rather than nursing them)."""
        left, b = self.race.laps_total - self.t, self.p.extra_beta
        needed = left / self.longest if s.compound == "?" else (s.age - 1 + left) / norm
        return float(_sigmoid(b[0] + b[1] * needed + b[2] * math.log(left)))

    def _player(self, s: CarState) -> Player:
        norm = live_norm(self.race, self.p, s.compound, self.t)
        if not s.needs_stop:
            return Player(s, np.array([NEVER]), np.ones(1), norm)
        # Every lap to the flag. Cutting the list short would pile the rest of a rival's chances
        # on its last lap, and make boxing one lap before that look like a free undercut.
        laps = np.arange(self.t + 1, self.last + 1)
        h = self._hazards(s, len(laps))
        if len(self.race.compounds_used(s.code, self.t)) < 2 and not s.stops:
            return Player(s, laps, _hazard_to_dist(h), norm)      # must use a second compound
        # Old tyres, but no rule makes it stop: some cars just stretch them to the flag. The next
        # lap keeps its own chance; the later ones share what is left of the chance of any stop.
        q = _hazard_to_dist(np.append(h, 1.0))
        later = max(self._extra_stop(s, norm) - q[0], 0.0)
        q[1:-1] *= later / max(q[1:-1].sum(), 1e-12)
        q[-1] = 1 - q[:-1].sum()
        return Player(s, np.append(laps, NEVER), q, norm)

    def gap(self, a: str, b: str) -> float:
        """Seconds a trails b, once any stop in progress is paid for."""
        out = (1 - self.p.in_lap_share(self.race.circuit)) * self.loss
        A, B = self.players[a].state, self.players[b].state
        return self.race.gap(a, b, self.t) + out * (int(A.just_boxed) - int(B.just_boxed))

    def net_gap(self, a: str, b: str) -> float:
        """The gap with every stop still likely already paid."""
        owes = lambda c: float(self.players[c].prior[self.players[c].stops].sum())
        return self.gap(a, b) + self.loss * (owes(a) - owes(b))

    def racing(self, car: str) -> list[str]:
        """The cars whose finishing order against `car` is still open."""
        if car not in self._pairs:
            near = [(abs(self.net_gap(car, o)), o) for o in self.players if o != car]
            self._pairs[car] = [o for g, o in sorted(near) if g < RACING_S]
        return self._pairs[car]

    # -- traffic -----------------------------------------------------------------------
    def _loss_at(self, laps: np.ndarray) -> np.ndarray:
        return np.where(laps == self.t + 1, self.p.loss(self.race.circuit, self.flag), self.loss)

    def _road(self, car: str, laps: np.ndarray, shift: np.ndarray):
        """Cars around the rejoin point: (names, seconds ahead [box, shift, car])."""
        names = [c for c in self.field if c != car]
        own = (self.race.line.at[self.t, car] + (laps + 1 - self.t) * self.field[car][3]
               + self._loss_at(laps))[:, None, None] + shift[None, :, None]
        line = np.array([self.field[c][1] for c in names])
        lap_s = np.array([self.field[c][3] for c in names])
        return names, np.mod(own - line, lap_s)

    def traffic(self, car: str, ignore: str | None = None) -> np.ndarray:
        """Expected seconds lost to the queue for each stop lap this car can choose, averaged
        over the error in where it rejoins and scaled by the fitted price."""
        key = (car, ignore)
        if key in self._costs:
            return self._costs[key]
        pl, p = self.players[car], self.p
        if car not in self.field or not pl.stops.any():
            out = np.zeros(len(pl.laps))
        else:
            laps = pl.laps[pl.stops]
            names, ahead = self._road(car, laps, p.rejoin_sd * _NODES)
            skip = np.array([c == ignore for c in names], bool)
            if ignore is not None and not np.any(ahead[..., skip] <= REACH_S):
                out = self.traffic(car)     # the rival is nowhere near: same queue
            else:
                ahead = np.where((ahead <= REACH_S) & ~skip, ahead, np.inf)
                out = np.zeros(len(pl.laps))
                out[pl.stops] = self._price(car, pl, laps, names, ahead)
        self._costs[key] = out
        return out

    def _price(self, car: str, pl: Player, laps: np.ndarray, names: list[str], ahead: np.ndarray) -> np.ndarray:
        p, t, B, N = self.p, self.t, len(laps), ahead.shape[1]
        M = min(MAX_QUEUE, ahead.shape[2])
        idx = np.argsort(ahead, axis=-1)[..., :M].reshape(B * N, M)
        gaps = np.take_along_axis(ahead.reshape(B * N, -1), idx, -1)
        wait = laps - t - 1                                  # laps before we box
        new = pl.state.pace - np.array([p.fresh(self.race.circuit, pl.state.age + k) for k in wait])
        pace = np.array([self.field[c][2] for c in names])
        age = np.array([self.field[c][4] for c in names])
        rep = np.repeat(np.arange(B), N)
        slower = pace[idx] - new[rep][:, None]
        fresher = age[idx] + (wait[rep] + 1)[:, None]
        leave = self._leaving(names, int(wait.max()) + 1 + QUEUE_LAPS)
        boxes = np.stack([leave[idx, wait[rep][:, None] + l] for l in range(QUEUE_LAPS)], -1)
        gone = 1 - np.concatenate([np.ones((len(names), 1)), np.cumprod(1 - leave, 1)], 1)
        boxes[..., 0] = 1 - (1 - gone[idx, wait[rep][:, None]]) * (1 - boxes[..., 0])
        a = p.pass_a.get(self.race.circuit, p.pass_a_default)
        cost = queue_seconds(gaps, slower, fresher, boxes, a, p.pass_b).reshape(B, N) @ _WEIGHTS
        # No room left to lose more than the laps that remain.
        return p.traffic_price * cost * np.minimum(1.0, (self.last - laps) / QUEUE_LAPS)

    def _leaving(self, names: list[str], n: int) -> np.ndarray:
        """[car, lap] P(it boxes that lap): cars with no stop left stay on the road."""
        if "_leave" not in self.__dict__ or self._leave[1] < n:
            rows = {c: self._hazards(pl.state, n) if pl.stops.any() else np.zeros(n)
                    for c, pl in self.players.items()}
            self._leave = (rows, n)
        return np.array([self._leave[0].get(c, np.zeros(self._leave[1]))[:n] for c in names])

    def rejoin(self, car: str) -> Rejoin | None:
        """What boxing at the end of the next lap looks like on the road."""
        pl, t = self.players[car], self.t
        if car not in self.field or not pl.stops.any():
            return None
        names, ahead = self._road(car, pl.laps[:1], np.zeros(1))
        near = sorted((float(a), c) for a, c in zip(ahead[0, 0], names) if a <= REACH_S)
        own = self.race.line.at[t, car] + 2 * self.field[car][3] + self._loss_at(pl.laps[:1])[0]
        jumped = 0.0
        for c in names:
            if self.race.has(c, t) and self.race.line.at[t, c] > self.race.line.at[t, car]:
                f = self.field[c]
                o = self.players[c]
                stays = 1 - o.prior[:2][o.stops[:2]].sum()
                behind = f[1] + (t + 2 - f[0]) * f[3] - own
                jumped += stays * 0.5 * math.erfc(behind / (p_sd(self.p) * math.sqrt(2)))
        return Rejoin(jumped, [(c, a) for a, c in near[:MAX_QUEUE]], float(self.traffic(car)[0]))

    # -- payoffs -----------------------------------------------------------------------
    def grid(self, a: str, b: str, extra: np.ndarray | None = None) -> np.ndarray:
        """P(a ahead of b at the flag) for every pair of stop laps [a's lap, b's lap].

        `extra` replaces a's traffic with given seconds (used for the break-even train)."""
        if extra is None:
            if (a, b) in self._grids:
                return self._grids[a, b]
            if (b, a) in self._grids:
                return 1.0 - self._grids[b, a].T
        race, p, t = self.race, self.p, self.t
        A, B = self.players[a], self.players[b]
        pi, base, g, followed = self._pair_facts(a, b)
        sa, sb = A.laps[:, None], B.laps[None, :]
        box_a, box_b = A.stops[:, None], B.stops[None, :]
        neither = ~box_a & ~box_b
        # E ends the later out-lap. With no stop to come the cycle is over: compare now.
        E = np.maximum(np.where(box_a, sa, t - 1), np.where(box_b, sb, t - 1)) + 1
        first = np.minimum(np.where(box_a, sa, E), np.where(box_b, sb, E))
        sd = np.where(neither, LAP_NOISE_S, np.hypot(p.sigma0, p.sigma_pace * np.maximum(E - first + 1, 1)))
        new_a, new_b = np.where(box_a, E - sa - 1, 0), np.where(box_b, E - sb - 1, 0)
        gain = lambda d, n: d * n - p.fresh_fade * np.maximum(0, n - 2)
        d_a, d_b = (p.fresh(race.circuit, x.state.age) for x in (A, B))
        cost_a = (self.traffic(a, b) if extra is None else extra) + self.owed(A.laps)
        cost_b = self.traffic(b, a) + self.owed(B.laps)
        G = (g + pi * (E - t) - gain(d_a, new_a) + gain(d_b, new_b)
             + np.where(box_a, self._loss_at(sa) + cost_a[:, None], 0.0)
             - np.where(box_b, self._loss_at(sb) + cost_b[None, :], 0.0))
        age_a = np.where(box_a, E - sa, A.state.age + E - t - 1)
        age_b = np.where(box_b, E - sb, B.state.age + E - t - 1)
        out = p_ahead_grid(G, sd, race.laps_total - E, base + p.wear_at(race.circuit) * (age_a - age_b),
                           age_b - age_a, race.circuit, p, followed, neither)
        if extra is None:
            self._grids[a, b] = out
        return out

    def _pair_facts(self, a: str, b: str) -> tuple:
        key = ("facts", a, b)
        if key not in self._grids:
            race, p, t = self.race, self.p, self.t
            A, B = self.players[a].state, self.players[b].state
            pi, base = self._pace_gaps(a, b)
            if base is None:     # as in the 1v1 engine: today's difference on equal tyres
                base = pi - p.wear_at(race.circuit) * (A.age - B.age)
                if A.needs_stop and not B.needs_stop:
                    base -= p.fresh(race.circuit, A.age)
                elif B.needs_stop and not A.needs_stop:
                    base += p.fresh(race.circuit, B.age)
            pi, base = self._with_form(a, b, pi, base)
            self._grids[key] = (pi, base, self.gap(a, b), following_laps(race, a, b, t))
        return self._grids[key]

    def _pace_gaps(self, a: str, b: str) -> tuple[float, float | None]:
        """model.pace_gap and model.base_pace_gap, from tables read once per car."""
        if "_tables" not in self.__dict__:
            laps = self.race.line.index
            on = lambda s: s.reindex(laps).to_numpy(float)
            self._tables = {}
            for c in self.players:
                stops = np.searchsorted(self.race.stop_laps(c, self.t), laps.values, side="left")
                self._tables[c] = (on(self.race.stint_clean(c, self.t)), on(self.race.clean(c, self.t)),
                                   self.race.age[c].to_numpy(float), stops)
        A, B = self.players[a].state, self.players[b].state
        (stint_a, all_a, age_a, stops_a), (stint_b, all_b, age_b, stops_b) = self._tables[a], self._tables[b]
        w = self.p.wear_at(self.race.circuit)
        level = w * (age_a - age_b)
        now = stint_a - stint_b
        both = np.isfinite(now)
        pi = A.pace - B.pace
        if both.sum() >= 2:
            pi = float(np.median((now - level)[both][-5:] + w * (A.age - B.age)))
        sofar = all_a - all_b
        same = np.isfinite(sofar) & (stops_a == stops_b)
        base = float(np.median((sofar - level)[same])) if same.sum() >= 3 else None
        return pi, base

    def _with_form(self, a: str, b: str, pi: float, base: float) -> tuple[float, float]:
        """Pull both pace gaps towards what the two cars showed in earlier races this season.
        A few laps, often spent in traffic, say less than a season does."""
        fa, fb = self.race.form.get(a), self.race.form.get(b)
        if not fa or not fb:
            return pi, base
        races = min(fa[1], fb[1])
        weight = self.p.form_laps * races / (races + 1)
        lap_s = self.field[a][3] if a in self.field else 90.0
        (_, all_a, _, stops_a), (_, all_b, _, stops_b) = self._tables[a], self._tables[b]
        n = int((np.isfinite(all_a - all_b) & (stops_a == stops_b)).sum())
        n = n if n >= 3 else 2
        base = (n * base + weight * (fa[0] - fb[0]) * lap_s / 90) / (n + weight)
        A, B = self.players[a].state, self.players[b].state
        if len(A.stops) == len(B.stops):
            level = base + self.p.wear_at(self.race.circuit) * (A.age - B.age)
            pi = (5 * pi + self.p.form_laps * level) / (5 + self.p.form_laps)
        return pi, base

    # -- equilibrium -------------------------------------------------------------------
    def places(self, car: str, play: dict) -> np.ndarray:
        """Expected cars beaten, for each of this car's stop laps, while the others play `play`."""
        return sum((self.grid(car, o) @ play[o] for o in self.racing(car)),
                   np.zeros(len(self.players[car].prior)))

    def _stack(self):
        """Every payoff grid in one matrix, so a round of replies is one product."""
        if "_stacked" not in self.__dict__:
            cars = list(self.players)
            size = max(len(self.players[c].prior) for c in cars)
            pay = np.zeros((len(cars) * size, len(cars) * size))
            prior = np.zeros((len(cars), size))
            stops = np.zeros((len(cars), size), bool)
            for i, c in enumerate(cars):
                prior[i, :len(self.players[c].prior)] = self.players[c].prior
                stops[i, :len(self.players[c].prior)] = self.players[c].stops
                for o in self.racing(c):
                    g, j = self.grid(c, o), cars.index(o)
                    pay[i * size:i * size + g.shape[0], j * size:j * size + g.shape[1]] = g
            self._stacked = cars, pay, prior, stops
        return self._stacked

    def equilibrium(self, beta: float | None = None, gamma: float | None = None,
                    tol: float = 1e-6, iters: int = 500) -> dict:
        """car -> P(each stop lap), each a noisy best reply to all the others.

        Damped iteration: start from the priors and move halfway to the reply each round."""
        beta = self.p.nash_beta if beta is None else beta
        gamma = self.p.nash_gamma if gamma is None else gamma
        self.residual = 0.0
        if beta == 0:
            return {c: pl.prior for c, pl in self.players.items()}
        cars, pay, prior, stops = self._stack()
        play = prior
        for _ in range(iters):
            new = tilt(prior, (pay @ play.ravel()).reshape(play.shape), stops, beta, gamma)
            self.residual = float(np.abs(new - play).max())
            play = 0.5 * (play + new)
            if self.residual < tol:
                break
        return {c: play[i, :len(self.players[c].prior)] for i, c in enumerate(cars)}

    def reply(self, rival: str, us: str, i: int, play: dict) -> np.ndarray:
        """The rival's stop laps if we box at our lap i. Until then it cannot know, so it plays
        the equilibrium; afterwards it has seen us stop, and may cover."""
        R, U = self.players[rival], self.players[us]
        eq = play[rival]
        if U.laps[i] == NEVER:
            return eq
        after = R.stops & (R.laps > U.laps[i])      # laps on which it already knows
        if not after.any() or eq[after].sum() <= 0:
            return eq
        h = _dist_to_hazard(R.prior)
        k = int(np.argmax(after))
        g = self.gap(us, rival)
        if abs(g) < COVER_S and k < len(h) - 1 and R.state.age + k >= 5 and 0 < h[k] < 1:
            z = math.log(h[k] / (1 - h[k])) + self.p.react_beta["undercut" if g > 0 else "ahead_boxed"]
            h[k] = float(_sigmoid(z))
        prior = _hazard_to_dist(h)
        others = {**play, us: np.eye(len(U.laps))[i]}
        new = tilt(prior, self.places(rival, others), after, self.p.nash_beta, self.p.nash_gamma)
        later = after | ~R.stops
        out = np.where(later, new, eq)
        out[later] *= eq[later].sum() / out[later].sum()
        return out

    def train_cost(self, car: str, cars: int) -> float:
        """Seconds lost if this car boxed next lap and rejoined 1 s behind a train of `cars`
        ordinary cars, 1 s apart, none of them about to stop."""
        if cars == 0:
            return 0.0
        pl, p, circuit = self.players[car], self.p, self.race.circuit
        pace = float(np.median([f[2] for f in self.field.values()]))
        age = float(np.median([f[4] for f in self.field.values()]))
        row = np.ones((1, cars))
        new = pl.state.pace - p.fresh(circuit, pl.state.age)
        return p.traffic_price * float(queue_seconds(
            np.cumsum(row, 1), row * (pace - new), row * (age + 1), np.zeros((1, cars, QUEUE_LAPS)),
            p.pass_a.get(circuit, p.pass_a_default), p.pass_b)[0])


# ---------------------------------------------------------------------------------------
# Decision

@dataclass
class FieldDecision:
    lap: int
    laps_total: int
    us: CarState
    position: int                  # on the road now
    laps: list[int]                # stop laps open to us
    finish: list[float]            # expected finishing position for each
    stay_finish: float             # the best we can do without boxing next lap
    rejoin: Rejoin | None          # what boxing next lap looks like on the road
    max_train: int | None          # longest train worth rejoining behind (None = not worth it
                                   # even in clear air, MAX_TRAIN = no train we tried stops it)
    rivals: list[tuple[str, float, float]]   # (car, P(boxes next lap), P(we beat it))
    call: str = ""
    why: str = ""

    @property
    def box_finish(self) -> float | None:
        return self.finish[0] if self.laps and self.laps[0] == self.lap + 1 else None


class FieldEngine:
    """One call per lap for `us` against everybody, from laps <= t only.

    beta, gamma  override the fitted rival rationality and discount (see the module docstring)
    max_jumped   optional hard rule: never box if more cars than this are expected to jump us
    """

    def __init__(self, race: Race, us: str, params: Params | None = None,
                 beta: float | None = None, gamma: float | None = None,
                 max_jumped: float | None = None):
        p = params or Params.load()
        changes = {k: v for k, v in (("nash_beta", beta), ("nash_gamma", gamma)) if v is not None}
        self.race, self.us, self.p = race, us, replace(p, **changes)
        self.max_jumped = max_jumped

    def decide(self, t: int) -> FieldDecision | None:
        race, us = self.race, self.us
        if t >= race.laps_total - 1 or not race.has(us, t):
            return None
        game = Game(race, t, self.p)
        if us not in game.players:
            return None
        pl, play, rivals = game.players[us], game.equilibrium(), game.racing(us)
        # Cars out of reach finish where the gap says.
        fixed = 1 + sum(game.net_gap(us, o) > 0 for o in game.players if o != us and o not in rivals)
        replies = [{o: game.reply(o, us, i, play) for o in rivals} for i in range(max(int(pl.stops.sum()), 1))]
        beat = lambda i, o: float(game.grid(us, o)[i] @ replies[i][o])
        finish = [fixed + len(rivals) - sum(beat(i, o) for o in rivals) for i in range(len(replies))]
        d = FieldDecision(t, race.laps_total, pl.state, race.order(t).index(us) + 1,
                          [int(l) for l in pl.laps[pl.stops]], finish, min(finish[1:], default=finish[0]),
                          game.rejoin(us), None, [])
        best = int(np.argmin(finish))
        d.rivals = [(o, float(play[o][0]) if game.players[o].stops[0] else 0.0, beat(best, o))
                    for o in rivals]
        if len(finish) > 1:
            d.max_train = self._break_even(game, replies[0], fixed + len(rivals), d.stay_finish)
        self._call(d, best)
        return d

    def _break_even(self, game: Game, reply: dict, base: float, stay: float) -> int | None:
        """The longest train we could rejoin behind with boxing next lap still the better call."""
        def worth(cars: int) -> bool:
            cost = np.full(len(game.players[self.us].laps), game.train_cost(self.us, cars))
            won = sum(float(game.grid(self.us, o, cost)[0] @ reply[o]) for o in reply)
            return stay - (base - won) >= STOP_MARGIN
        if not worth(0):
            return None
        lo, hi = 0, MAX_TRAIN + 1        # worth(lo) holds, and a longer train only costs more
        while hi - lo > 1:
            mid = (lo + hi) // 2
            lo, hi = (mid, hi) if worth(mid) else (lo, mid)
        return lo

    def _call(self, d: FieldDecision, best: int) -> None:
        if not d.laps:
            d.call, d.why = "RUN TO THE FLAG", "no stop left to make"
            return
        if len(d.laps) > 1 and d.stay_finish - d.finish[0] < STOP_MARGIN:
            later = 1 + int(np.argmin(d.finish[1:]))
            d.call, d.why = "STAY OUT", f"best lap to box now looks like {d.laps[later]}"
        elif d.us.age < 3:
            d.call, d.why = "STAY OUT", "the tyres are new"
        elif self.max_jumped is not None and d.rejoin and d.rejoin.jumped_by > self.max_jumped:
            d.call = "STAY OUT"
            d.why = f"{d.rejoin.jumped_by:.1f} cars would jump us, over your limit of {self.max_jumped:g}"
        else:
            d.call, d.why = "BOX THIS LAP", "worth more places than waiting"


def explain_field(d: FieldDecision) -> list[str]:
    """Plain lines for the pit wall."""
    out = [f"P{d.position} now, {d.us.compound} age {d.us.age}"]
    if d.rejoin:
        q = ", ".join(f"{c} {g:.1f}s" for c, g in d.rejoin.queue) or "clear road"
        out.append(f"Box now: {d.rejoin.jumped_by:.1f} cars jump us; ahead on the road: {q}")
        out.append(f"Traffic would cost {d.rejoin.cost:.1f}s")
    if len(d.laps) > 1:
        out.append(f"Expected finish: P{d.finish[0]:.2f} if we box now, P{d.stay_finish:.2f} if we wait")
        out.append("Boxing now does not pay even in clear air" if d.max_train is None else
                   f"Boxing now pays behind a train of up to {d.max_train} car{'s' * (d.max_train != 1)}"
                   + (" or more" if d.max_train == MAX_TRAIN else ""))
    return out


def p_sd(p: Params) -> float:
    return math.hypot(p.rejoin_sd, LAP_NOISE_S)


def _hazard_to_dist(h: np.ndarray) -> np.ndarray:
    """Per-lap stop chances to P(stops at each lap); the last lap takes whatever is left."""
    alive = np.concatenate([[1.0], np.cumprod(1 - h[:-1])])
    out = alive * h
    out[-1] = alive[-1]
    return out


def _dist_to_hazard(d: np.ndarray) -> np.ndarray:
    alive = 1 - np.concatenate([[0.0], np.cumsum(d)[:-1]])
    return np.clip(d / np.maximum(alive, 1e-12), 0, 1)


def tilt(prior: np.ndarray, places: np.ndarray, stops: np.ndarray, beta: float, gamma: float) -> np.ndarray:
    """prior * exp(beta * gamma^k * (places - average)) over the entries marked in `stops`,
    normalised so that their total stays as it was. Works row by row."""
    p = np.where(stops, prior, 0.0)
    total = p.sum(-1, keepdims=True)
    adv = places - (p * places).sum(-1, keepdims=True) / np.maximum(total, 1e-300)
    z = np.where(p > 0, beta * adv * gamma ** np.arange(prior.shape[-1]), -np.inf)
    w = p * np.exp(z - np.maximum(z.max(-1, keepdims=True), -1e300))
    return np.where(stops, w / np.maximum(w.sum(-1, keepdims=True), 1e-300) * total, prior)
