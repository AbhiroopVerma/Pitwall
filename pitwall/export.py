"""Build the dashboard as a static website: no server, the engine runs in the browser.

    python -m pitwall.export                 # writes site/
    python -m pitwall.export --out _site     # what the GitHub Pages workflow runs

Output:
    index.html, app.js, engine.js              the dashboard and the JavaScript engine (pitwall/web)
    style.css, dashboard.css                   the look shared by every page, and the dashboard's own
    *.jpg, saira.woff2                         the photo and the font, with PHOTO.md and saira-LICENSE.txt
    traffic.js, field-worker.js                the whole-field engine, run in a background worker
    drive.js                                   our own race when we log different stops
    report.html, report.js                     the Report tab: the plain-words manual
    data/index.json                            races, fitted parameters, quadrature nodes
    data/eval.json                             test scores (from evaluate.py), shown in the report
    data/races/<year>-<circuit>.json           one file per race: lap-by-car tables
    CNAME, .nojekyll                           for GitHub Pages on the custom domain

engine.js is a line-by-line port of model.py, and traffic.js of traffic.py; test_pitwall.py checks
they agree on real races. Python stays the source of truth: fit.py and evaluate.py are unchanged.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
from pathlib import Path

import numpy as np

from .model import Params
from .race import is_dry, list_races, load_race

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
DOMAIN = "pitwall.abhiroopverma.com"


def slug(year: int, circuit: str) -> str:
    return f"{year}-{re.sub(r'[^a-z0-9]+', '-', circuit.lower()).strip('-')}"


def _num(x, nd: int | None = None):
    if x is None:
        return None
    x = float(x)
    if not math.isfinite(x):
        return None
    return x if nd is None else round(x, nd)


def race_json(year: int, circuit: str) -> dict:
    """Lap-by-car tables, aligned to the race's lap index, at full precision: the engine has
    hard thresholds (a car 1.5 s ahead on the road is traffic), so rounding here could flip a
    call in the browser that Python would not make."""
    r = load_race(year, circuit)
    laps = [int(l) for l in r.line.index]
    col = lambda df, car, f: [f(v) for v in df[car].reindex(r.line.index).tolist()]
    out = {"year": year, "circuit": circuit, "laps_total": r.laps_total, "laps": laps,
           "cars": r.cars, "neutral": [int(bool(v)) for v in r.neutral.reindex(r.line.index).fillna(False)],
           "line": {}, "y": {}, "age": {}, "compound": {}, "pit_in": {}, "pit_out": {}}
    for car in r.cars:
        out["line"][car] = col(r.line, car, _num)
        out["y"][car] = col(r.y, car, _num)
        out["age"][car] = col(r.age, car, lambda v: _num(v, 1))
        out["compound"][car] = col(r.compound, car, lambda v: v if isinstance(v, str) else None)
        out["pit_in"][car] = col(r.pit_in, car, lambda v: int(bool(v)))
        out["pit_out"][car] = col(r.pit_out, car, lambda v: int(bool(v)))
    return out


def build(out: Path, domain: str | None = DOMAIN, verbose: bool = True) -> Path:
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    (out / "data" / "races").mkdir(parents=True)
    for f in WEB.iterdir():
        if f.is_file():
            shutil.copy2(f, out / f.name)
    p = Params.load()
    x, w = np.polynomial.hermite_e.hermegauss(7)
    races = []
    for year, circuit in list_races():
        s = slug(year, circuit)
        (out / "data" / "races" / f"{s}.json").write_text(
            json.dumps(race_json(year, circuit), separators=(",", ":")))
        races.append({"year": year, "circuit": circuit, "dry": is_dry(year, circuit), "file": f"{s}.json"})
    from dataclasses import asdict
    index = {"races": races, "params": asdict(p),
             "gh": [[float(a), float(b)] for a, b in zip(x, w / w.sum())]}
    (out / "data" / "index.json").write_text(json.dumps(index, separators=(",", ":")))
    scores = ROOT / "assets" / "eval.json"  # test scores shown in the report tab
    if scores.exists():
        shutil.copy2(scores, out / "data" / "eval.json")
    (out / ".nojekyll").write_text("")
    if domain:
        (out / "CNAME").write_text(domain + "\n")
    if verbose:
        size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
        print(f"built {out}/: {len(races)} races, {size / 1e6:.1f} MB")
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Build the static dashboard site")
    ap.add_argument("--out", default="site")
    ap.add_argument("--domain", default=DOMAIN, help="custom domain for the CNAME file ('' for none)")
    a = ap.parse_args(argv)
    build(Path(a.out), a.domain or None)


if __name__ == "__main__":
    main()
