# PITWALL

**One F1 car against one rival: when to box, from public timing data.**

In free air a 1v1 race is separable. Each car's best stop just minimises its own race time,
and the rival's timing does not matter. The rival matters only through **track position**:
who comes out of the pit cycle in front, and whether the car behind can pass. So PITWALL is
built around one pit cycle, and every call reduces to a few numbers you can say on the radio:

```
LAP 20/50  PIA vs LEC  [CYCLE]
  1.6s behind LEC, pace +0.06s/lap (slower), pit loss 22.1s
  Undercut: box this lap and we lead if LEC stays out 2+ laps after us (new set worth 1.26s/lap).
  Chance they do: 58%.

  OPTION                             P(AHEAD AT FLAG)  P(AHEAD AFTER CYCLE)  TRAFFIC
> box this lap                                    51%                   61%  clear
  box end of lap 22                               48%                   56%  clear
  stay out, respond to their stop                 38%                   37%
  CALL: BOX THIS LAP
```
*2025 Las Vegas, real data. PIA boxed at the end of lap 21, LEC answered 3 laps later, and PIA
came out ahead and won the pair by 3.0 s.*

## Dashboard

**Live at [pitwall.abhiroopverma.com](https://pitwall.abhiroopverma.com).** The **Report** tab there is
the full manual in plain words: what Pitwall uses, every step and formula, a real race worked
through, and the test scores. To preview it on your own computer:

```bash
python -m pitwall.dashboard        # builds the site, opens http://127.0.0.1:8050
```

![PITWALL dashboard](docs/dashboard.jpg)

It plays any bundled race lap by lap like a live feed: play/pause, 1-5 s per lap or real race
pace, scrub with the slider or the arrow keys, space to pause. Every lap it shows:

- **The call** (box this lap / plan a stop / stay out) and P(ahead at the flag) for each option
- **Gap, pace and pit loss**, and where we would rejoin if we boxed now
- **N\*** with the chance the rival stays out that long, or their undercut threat when we lead
- **Both cars:** tyre, stint length against the normal stint here, pace, the gain from a new set
- **The rival's stop odds** for each coming lap, if we stay out and if we box (their cover)
- **Charts** of P(ahead) and the gap so far, with both cars' real stops marked
- **Running order** with tyres, the timeline of every call so far, and the race log

The engine answers from laps up to the one shown, and the page draws nothing past it.

**How it is hosted.** The dashboard is a static site, so there is no server. `pitwall/web/engine.js`
is a line-by-line JavaScript port of `model.py`, which runs in the visitor's browser (a whole race in
about 0.1 s). `python -m pitwall.export` writes the page, the engine, the fitted parameters and
every race as a small JSON file. On each push to `main`, the GitHub Actions workflow
(`.github/workflows/pages.yml`) runs the tests, including one that checks `engine.js` makes the
same calls as `model.py` on real races, then builds and publishes the site to GitHub Pages. Python
stays the source of truth: refit with `python -m pitwall.fit`, push, and the site updates.

## Run it

```bash
pip install -e ".[dev]"
python -m pitwall.run --list                          # 89 bundled races, 2023-26
python -m pitwall.run 2025 las PIA LEC                # replay every lap, real stops alongside
python -m pitwall.run 2025 las PIA LEC --lap 20       # full breakdown of one call
python -m pitwall.fit                                 # refit every parameter on 2023-24 (~2 min)
python -m pitwall.evaluate                            # score on 2025-26 (~6 min)
pytest test_pitwall.py                                # parity tests need Node.js; skipped without it
```

Each call uses only laps up to that point (a test scrambles the future and checks nothing
changes). The cars then do what they really did, so the replay shows the real stops next to
the calls.

## The model

**Pace.** All measured from 2023-24 lap times (fuel-corrected at an assumed 0.04 s/lap):

- On the current set: `P + w·laps`, with tyre ageing `w` ≈ 0.044 s/lap.
- A new set is faster than carrying on with the old one by `D = 1.13 + 0.013·age` s/lap, which
  fades by 0.13 s/lap after the second lap. Lap times within a stint show almost no wear
  because drivers manage the tyres, but the step at a stop is large.
- The pace difference between the two cars `π` is the median of same-lap differences over the
  last 5 laps both ran clean, which cancels fuel and track evolution.

**The pit cycle.** If we box at the end of lap `s` and they box at the end of `q`, the gap at
the end of the later out-lap `E` is

```
G = g + π·(E − t) − gain_us + gain_them + (L_us − L_them) + traffic
```

where `g` is the gap now and `gain` is `D` times the laps each car has done on its new set by
`E`. Tyre ageing and fuel cancel between the two cars.

**N\*, the undercut in one number.** Boxing next lap, we lead after the cycle if the rival
stays out at least `N*` laps after us, the smallest `m` with `g + π·(m+2) − D·m < 0`.
Roughly, the gap divided by the new-set gain minus our pace deficit.

**The rival.** P(they box on each coming lap) is a stop hazard on `age / normal stint`. The
normal stint is learned live from the field (every car's tyre age is public), and the hazard's
level is recalibrated live from how many stops the field has made against how many it
expected. After we box, they cover the next lap with a fitted probability (real rate 11–16%).
If they box first, we answer with our best stop.

**After the cycle.** The car behind passes on a lap started within 1 s with a hazard that
depends on the circuit and its tyre advantage: 7% per lap on equal tyres, 35% per lap with
10 laps fresher, from 1.2% at Monaco to over 20% at the easiest tracks. Every lap a car
follows without passing lowers its hazard, as `h·κ/(κ + laps followed)` with κ ≈ 9: some
pairs just cannot pass. Pace after the cycle is the race-so-far difference on equal tyres,
with its measured error (0.31 s/lap) averaged over.

**Traffic.** Every other car is projected at its recent pace. If one is up to 1.5 s ahead of
our rejoin point on the road and slower than our new-set pace, it holds us until we pass, lap
by lap, at the pass hazard for our tyre advantage.

**The call.** The option with the highest P(ahead at the flag). A stop must beat waiting by 2
points, because waiting keeps every option open and a stop cannot be undone.

**Uncertainty.** The cycle gap is normal with sd `√(1.2² + (0.76·n)²)` over the `n` laps from
the first stop to the end of the cycle. Before anyone stops the gap is watched and the call
is redone every lap, so that time adds no uncertainty. 8% of real cycles are decided by
something lap times cannot see (a slow stop, damage, a penalty), and those count as a coin
flip.

## Results on unseen seasons

Every parameter is fitted on 41 dry races from 2023-24 (`python -m pitwall.fit`) and scored on
39 dry races from 2025-26 (`python -m pitwall.evaluate`). Lower Brier and log loss are better.

**1. Pit cycles.** 992 real cycles between cars within 5 s before the first stop. Given when
both really stopped, who leads after the cycle?

| Predictor | Brier | Log loss |
|---|---:|---:|
| **PITWALL cycle model** | **0.144** | **0.452** |
| Logistic on gap, laps between stops, and their product | 0.154 | 0.471 |
| Logistic on gap only | 0.162 | 0.494 |

| Laps between the stops | 1 | 2 | 3-4 | 5-8 | 9-20 |
|---|---:|---:|---:|---:|---:|
| First stopper ahead, real | 43% | 59% | 75% | 82% | 74% |
| Model | 51% | 67% | 73% | 78% | 72% |

**2. Passing.** 7,872 laps started within 1 s: Brier 0.0897 vs 0.1063 for a constant rate.

**3. Rival stop hazard and cover.** Stop hazard: Brier 0.0281 vs 0.0289 for a constant rate. It
was worse than constant (0.0295) until it was recalibrated live, because 2025-26 stints run
much longer than 2023-24. Cover next lap: 0.0950 vs 0.1020.

**4. Live calls.** 2,792 decisions over 112 pairs, scoring P(ahead at the flag) for the option
the team really took: Brier 0.169 vs 0.187 for a fitted gap/√(laps left) baseline.

**Where it falls short:**
- **It loses to the baseline in the last 10 laps** (0.103 vs 0.082). Near the flag, trust the gap.
- **It is overconfident at the top:** calls of 90% or more came true 86% of the time, and 70-90% came true 63% of the time.
- **It overrates the undercut when the rival covers next lap** (51% vs 43% real).
- **Calls themselves are not scored.** The other options never happened, so only forecasts
  for the action really taken can be checked.

## Assumptions and limits

- **Assumed, not measured:** fuel effect 0.04 s/lap; safety car and VSC stop cost at 67% and 81% of green, carried over from the earlier version's 2023-24 measurement; 1 s counts as racing distance and 1.5 s as traffic.
- **One cycle at a time.** A two-stop race is two cycles, decided in turn. The next compound
  is unknown, so new-set gain is an average.
- **Dry races only.**
- **No future safety cars.** A safety car that is out now makes a stop cheaper; that is all.
- **Public data only.** A team would replace the pace and tyre estimates with telemetry, and
  could make "how long can our tyres last" exact.

## Code

| File | Lines | Role |
|---|---:|---|
| `pitwall/race.py` | ~150 | Bundled races as lap-by-car tables, read only up to the lap of a call |
| `pitwall/model.py` | ~650 | Parameters, pit-cycle maths, pass hazard, rival response, traffic, the engine |
| `pitwall/fit.py` | ~380 | Learns every parameter from 2023-24 |
| `pitwall/evaluate.py` | ~210 | Scores each part on 2025-26 against baselines |
| `pitwall/run.py` | ~140 | Replays a race in the terminal |
| `pitwall/web/` | ~1.3k | The dashboard: page, styles, and `engine.js` (the engine, ported to JavaScript) |
| `pitwall/export.py` | ~110 | Builds the dashboard as a static site for GitHub Pages |
| `pitwall/dashboard.py` | ~60 | Builds and previews the site locally |
| `pitwall/openf1.py` | ~190 | Refetches the bundled data from OpenF1 |

## Licence

Code: [MIT](LICENSE). Race data and files derived from it: CC BY-NC-SA 4.0 from
[OpenF1](https://openf1.org), non-commercial only. See [`DATA_LICENSE.md`](DATA_LICENSE.md).
OpenF1 is unofficial, and neither it nor PITWALL is associated with Formula 1, the FIA or
Formula One Management.
