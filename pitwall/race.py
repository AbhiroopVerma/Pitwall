"""Bundled real races as lap-by-driver tables, and the few facts the engine reads from them.

Every reader takes a lap ``t`` and looks only at laps <= t, so nothing from the future
can reach a decision.

Conventions
- ``line[lap, car]`` is the time the car crossed the line at the END of that lap.
- A gap is ``line[us] - line[them]``: + means we trail.
- ``pit_in`` marks the in-lap (the car boxes at the end of it), ``pit_out`` the out-lap.
- ``y`` is lap time with the fuel effect removed, so laps from different parts of the race
  compare directly. Fuel cancels between two cars on the same laps anyway.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ASSETS = Path(__file__).resolve().parent / "assets"
BUNDLE = ASSETS / "openf1_laps.csv.gz"
FORM = ASSETS / "form.json"  # written by fit.py
FUEL_S_PER_LAP = 0.04  # assumed: lap times alone cannot separate fuel from tyre age
DRY = ("SOFT", "MEDIUM", "HARD")
OUTLIER_S = 3.0


@lru_cache(maxsize=1)
def all_laps() -> pd.DataFrame:
    d = pd.read_csv(BUNDLE).drop_duplicates(["year", "circuit", "acronym", "lap"])
    d["acronym"] = d["acronym"].astype(str)
    return d


def list_races() -> list[tuple[int, str]]:
    d = all_laps()
    order = d.groupby(["year", "circuit"], sort=False)["start"].min().sort_values()
    return [(int(y), str(c)) for y, c in order.index]


def is_dry(year: int, circuit: str, max_wet_share: float = 0.02) -> bool:
    r = all_laps().query("year == @year and circuit == @circuit")
    return float((~r["compound"].isin(DRY + ("UNKNOWN",))).mean()) <= max_wet_share


@dataclass
class Race:
    year: int
    circuit: str
    laps_total: int
    line: pd.DataFrame      # lap x car, line time at end of lap
    y: pd.DataFrame         # fuel-corrected lap time
    age: pd.DataFrame       # tyre age on that lap, 1 = new set
    compound: pd.DataFrame
    pit_in: pd.DataFrame
    pit_out: pd.DataFrame
    neutral: pd.Series      # lap -> any SC / VSC / red flag on that lap

    @property
    def form(self) -> dict:
        """car -> (s/lap slower than the usual car, races behind it), from earlier races this season."""
        return forms().get(f"{self.year} {self.circuit}", {})

    @property
    def cars(self) -> list[str]:
        return list(self.line.columns)

    # -- per car ---------------------------------------------------------------------
    def has(self, car: str, lap: int) -> bool:
        return lap in self.line.index and np.isfinite(self.line.at[lap, car])

    def last_lap(self, car: str, t: int) -> int:
        laps = self.line.index[(self.line.index <= t) & self.line[car].notna()]
        return int(laps.max()) if len(laps) else 0

    def clean(self, car: str, t: int) -> pd.Series:
        """Fuel-corrected times of racing laps up to t (no lap 1, pit laps or neutral laps)."""
        cache = self.__dict__.setdefault("_clean_cache", {})
        if (car, t) not in cache:
            cache[car, t] = self._clean(car, t)
        return cache[car, t]

    def _clean(self, car: str, t: int) -> pd.Series:
        if not hasattr(self, "_ok"):
            ok = ~self.pit_in & ~self.pit_out & self.y.notna()
            ok = ok & ~np.repeat(self.neutral.values[:, None], ok.shape[1], 1)
            self._ok = ok & (ok.index.values[:, None] > 1)
        col = self.y[car]
        s = col[self._ok[car].values & (col.index.values <= t)]
        if len(s) >= 3:  # drop traffic, mistakes and cool-down laps
            s = s[(s - s.median()).abs() <= OUTLIER_S]
        return s

    def stint_clean(self, car: str, t: int) -> pd.Series:
        """Clean laps of the current stint only."""
        s = self.clean(car, t)
        stops = self.stop_laps(car, t)
        if stops:
            s = s[s.index > stops[-1] + 1]
        return s

    def pace(self, car: str, t: int, n: int = 5) -> float | None:
        """Current pace: median of the last n clean laps of this stint (fuel corrected)."""
        s = self.stint_clean(car, t)
        if len(s) < 2:
            s = self.clean(car, t)
        s = s.tail(n)
        return float(s.median()) if len(s) >= 2 else None

    def stop_laps(self, car: str, t: int) -> list[int]:
        col = self.pit_in[car]
        return [int(l) for l in col.index[(col.index <= t) & col.astype(bool)]]

    def tyre(self, car: str, t: int) -> tuple[str, int]:
        """(compound, age) on lap t+1, the lap being driven when a call is made at t."""
        if self.pit_in.at[t, car]:
            return "?", 1
        return str(self.compound.at[t, car]), int(self.age.at[t, car]) + 1

    def compounds_used(self, car: str, t: int) -> set[str]:
        c = self.compound.loc[self.compound.index <= t, car].dropna()
        return set(c) & set(DRY)

    # -- pairs and field ---------------------------------------------------------------
    def gap(self, us: str, them: str, t: int) -> float:
        return float(self.line.at[t, us] - self.line.at[t, them])

    def order(self, t: int) -> list[str]:
        row = self.line.loc[t].dropna().sort_values()
        return list(row.index)

    def running(self, t: int) -> list[str]:
        return [c for c in self.cars if self.has(c, t)]


@lru_cache(maxsize=128)
def load_race(year: int, circuit: str) -> Race:
    r = all_laps().query("year == @year and circuit == @circuit").copy()
    if r.empty:
        raise ValueError(f"race not bundled: {year} {circuit}. Try `python -m pitwall.run --list`")
    r["line"] = r["start"] + r["time"]
    r = r.sort_values(["acronym", "lap"])
    # A lap with no recorded time still ends when the next one starts.
    nxt = r.groupby("acronym")["start"].shift(-1)
    r["line"] = r["line"].fillna(nxt)
    # Some races list one lap more than were timed: the race is as long as the last timed lap.
    T = min(int(r["total_laps"].iloc[0]), int(r.loc[r["line"].notna(), "lap"].max()))
    r = r[r["lap"] <= T].copy()
    r["y"] = r["time"] - FUEL_S_PER_LAP * (T - r["lap"])
    piv = lambda col: r.pivot(index="lap", columns="acronym", values=col).sort_index()
    pit_in = piv("pit_in").fillna(False).astype(bool)
    pit_out = piv("pit_out").fillna(False).astype(bool)
    neutral = piv("neutral").fillna(False).astype(bool).any(axis=1)
    return Race(year, circuit, T, piv("line"), piv("y"), piv("age"), piv("compound"),
                pit_in, pit_out, neutral)


@lru_cache(maxsize=1)
def forms() -> dict:
    return json.loads(FORM.read_text()) if FORM.exists() else {}


def find_race(year: int, name: str) -> tuple[int, str]:
    """Match a circuit by case-insensitive prefix, e.g. 'monza', 'spa', 'yas'."""
    for y, c in list_races():
        if y == year and c.lower().startswith(name.lower()):
            return y, c
    raise ValueError(f"no bundled {year} race matching {name!r}. Try `python -m pitwall.run --list`")
