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

It plays any bundled race lap by lap like a live feed, and it is built around one loop:

1. **The call.** A pit board says BOX, STAY OUT or YOUR CALL (when the two are within 0.1 expected places), with the reason next to it.
2. **Your choice.** When Pitwall wants a stop, the race holds. Box and Stay out sit side by side with the
   expected finish of each, where we would come out, and the tyres to fit. You can also box on any other lap.
3. **What it did.** The race carries on from your choice: where we came out against where we expected to, with an undo.
   If you stayed out, it says when it will ask again. At the flag it compares you with what the real car did.

Around that are the running order, the road where we would rejoin, and a race strip that is also the lap
slider: each lap's call and each car's sets of tyres. Keys: space plays and pauses, the arrows step a lap,
B and S answer while the race is holding. **Watch the real race** follows the real stops instead, and you can take over at any lap.

After your first stop that differs from the real one, `web/drive.js` simulates our laps:
our real pace, corrected for tyre age, plus the pit loss, time stuck behind cars and safety cars. The
other cars keep their real laps, except rivals that would have changed their stop because of ours
(see "Rivals answer us" below). Tyre compound does not change our pace, and laps
beyond a normal stint are a guess. Dry races only: wet ones can be watched, without calls. Made to simulate 415 real 2025-26 drives from the
first stop on, with the real stop laps, it finished a median 0.6 s from the truth, 80% of them between
-6 and +9 s (this reuses the car's real pace, so it checks the simulation, not a prediction).
Places are as cars crossed the line, before penalties, and special rules such as Monaco 2025's two stops are not modelled.

**Show the working** opens the rest:

- **The 1v1 call** (box this lap / plan a stop / stay out) and the chance of finishing ahead for each option
- **Gap, pace and pit loss**, and where we would rejoin if we boxed now
- **N\*** with the chance the rival stays out that long, or their undercut threat when we lead
- **Both cars:** tyre, stint length against the normal stint here, pace, the gain from a new set
- **The rival's stop odds** for each coming lap, if we stay out and if we box (their cover)
- **Charts** of the chance of finishing ahead and the gap so far, with both cars' stops marked
- **The whole field:** expected finishing place lap by lap, and the cars we are really racing

The background photo is by Wyatt Simpson on Unsplash ([credit and licence](pitwall/web/PHOTO.md)); the font is Saira, under the SIL Open Font License.

The engine answers from laps up to the one shown, and the page draws nothing past it.

### Track

The **Track** tab plays the same races on the real circuit, second by second. Every car moves round the
track; a close-up of the pit straight shows who is in the lane, a running clock for each stop, and the
traffic going past; and each stop is listed with its time, the places it cost and who the car came out
behind. An orange outline shows where our car would be after a stop made now. **Box this lap** and
**Skip the lap N stop** try another strategy (dry races, using `drive.js`), and the real car stays on the
map as an outline to race against.

What is recorded and what is worked out: line crossings, sector times and time in the pit lane are
recorded. Time stationary is recorded for most stops since 2025 and estimated from the lane time
otherwise (shown as "about"). Between recorded moments `web/simcore.js` moves a car at the circuit's
usual speeds, scaled to arrive on time. Against real GPS (one car, Abu Dhabi 2025, 19,098 samples) the
position is a median 5 m off, 90% within 15 m. The orange outline gives
the right place at the pit exit for 70% of 1,705 green-flag stops in 2023-26 and is within one place for
94%. Under a safety car that drops to 36% and 66% of 375 stops. (Dry races, no slow stops over 5 s.) Pit lanes are traced from the GPS of three
cars per circuit; which garage each team uses is not known, so they are in alphabetical order.
`python -m pitwall.simdata` rebuilds this data from public sources.

**How it is hosted.** The dashboard is a static site, so there is no server. `pitwall/web/engine.js`
is a line-by-line JavaScript port of `model.py`, which runs in the visitor's browser (a whole race in
about 0.1 s). `traffic.js` is a port of `traffic.py`. It takes several seconds a race, so it runs in a
background worker, the lap on screen first. `python -m pitwall.export` writes the page, the engine, the fitted parameters and
every race as a small JSON file. On each push to `main`, the GitHub Actions workflow
(`.github/workflows/pages.yml`) runs the tests, including ones that check the JavaScript makes the
same calls as the Python on real races, then builds and publishes the site to GitHub Pages. Python
stays the source of truth: refit with `python -m pitwall.fit`, push, and the site updates.

## Run it

```bash
pip install -e ".[dev]"
python -m pitwall.run --list                          # 89 bundled races, 2023-26
python -m pitwall.run 2025 las PIA LEC                # replay every lap, real stops alongside
python -m pitwall.run 2025 las PIA LEC --lap 20       # full breakdown of one call
python -m pitwall.run 2025 monza LEC                  # no rival given: play the whole field
python -m pitwall.run 2025 monza LEC --max-jumped 4   # never box if more than 4 cars jump us
python -m pitwall.fit                                 # refit every parameter on 2023-24 (~4 min)
python -m pitwall.evaluate                            # score on 2025-26 (~15 min; --field, --replay for one part)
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

## Traffic and the whole field

`pitwall/traffic.py` answers the same question against everybody at once. It keeps the pit-cycle
maths above for every pair of cars. The 1v1 engine does not use it. The dashboard shows both calls.

**The queue.** Project every car to the moment we rejoin. We clear the cars within 8 s ahead one
at a time: run free until we reach one, lose the pace difference each lap until we pass it (the
pass hazard above) or it boxes, then go on to the next. The result is averaged over the error in
where we rejoin (2.0 s) and scaled by a fitted price, because only 0.27 s is really lost per
second this predicts.

**What we maximise.** Expected places: the sum of P(ahead at the flag) over every car within 15 s
once all owed stops are paid.

**The rivals.** Each car picks its stop lap `q` with

```
P(q)  ~  hazard(q) · exp( β · γ^(laps ahead) · (its expected places if it boxes at q − its average) )
```

`hazard` is how real cars stop: a logistic on tyre wear, this race's stop rate so far, whether the set
can reach the flag, a second compound still owed, a safety car's first two laps, and a car within 5 s
that just boxed (×4 on the odds if it was behind, ×1.6 if ahead). A car no rule makes stop also has a
fitted chance of nursing worn tyres to the flag. `β` is how hard cars optimise: 0 is the hazard alone, and a very
large β is a perfectly rational player. `γ` discounts laps further ahead. Every car's choice
depends on the others', so the choices are iterated until they stop changing. That fixed point is
a quantal response equilibrium, a Nash equilibrium between players who make mistakes.

**Car form.** Both pace gaps of a pair are pulled towards what the two cars showed in earlier races of
the season (`assets/form.json`, written by `fit.py`), which counts like 10 laps of evidence.

**Rivals answer us.** When we log different stops, `web/drive.js` asks which rivals had a different
reason to box. A rival's real stop says how far along its odds it was. We keep that point and read its
stop lap off the odds our stops give it, then simulate its laps too. This is a counterfactual, so it
cannot be scored.

**The call.** Our best stop lap against that, where rivals can react once they have seen us box.
It also gives the **break-even train**: the longest line of cars we could rejoin behind with
boxing now still the better call. `--max-jumped N` adds a fixed limit on top.

**An extra stop costs time.** Boxing early leaves more laps than one set lasts, so each stop lap
pays a pit loss times the fitted chance of needing another stop.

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

**3. Rival stop hazard and cover (1v1 engine).** Stop hazard: Brier 0.0282 vs 0.0290 for a constant
rate. It was worse than constant (0.0297) until it was recalibrated live, because 2025-26 stints run
much longer than 2023-24. Cover next lap: 0.0952 vs 0.1021.

**4. Live calls.** 2,865 decisions over 116 pairs, scoring P(ahead at the flag) for the option
the team really took: Brier 0.166 vs 0.193 for a fitted gap/√(laps left) baseline.

**5. Traffic and the field** (`python -m pitwall.evaluate --field`)

| Question | Field model | Compared with |
|---|---:|---:|
| Cars that jump us at a stop (632 stops), mean error | **0.76 cars** | 2.36, always guessing the average |
| Seconds lost in the 6 laps after a stop, rms error | **4.29** | 4.43 worst single car, 4.45 no traffic |
| P(ahead at flag) at real stops (2,245 stop-rival pairs), Brier | **0.193** | 0.207 1v1 engine |
| The same, with traffic free | 0.188 | |
| P(ahead at flag) on the 2,865 decisions of part 4, Brier | **0.137** | 0.166 1v1 engine |

| Cars within 8 s ahead when we rejoin | 0 | 1 | 2 | 3 | 4-6 |
|---|---:|---:|---:|---:|---:|
| Seconds really lost against a clear road, 2023-26 | 0 | 0.2 | 0.5 | 0.6 | 1.4 |

**6. Lap-by-lap replay** (`python -m pitwall.evaluate --replay`). Every 5 laps of 39 races, from laps so
far only: where does each finisher finish (7,627 forecasts), and who beats whom among cars within 15 s
once owed stops are paid (25,598 pairs)? "Before" is the version without reactions, form and the chance
of nursing worn tyres.

| | Now | Before | Finish where you run now |
|---|---:|---:|---:|
| Places off, mean | **1.34** | 1.48 | 1.50 |
| Within one place | 57% | 53% | **65%** |
| Who beats whom, Brier | **0.129** | 0.136 | 0.196 |
| Places off, 46+ / 26-45 / 11-25 / 1-10 laps left | **1.88 / 1.45 / 1.17** / 0.71 | 1.93 / 1.55 / 1.35 / 0.95 | 2.05 / 1.78 / 1.29 / **0.52** |
| Boxes next lap (28,554 car-laps), log loss | **0.137** | 0.144 | |
| The same on the first safety car lap: really 21% | 23% | 6% | |

The gain over "before" is 0.08 to 0.21 places and 0.003 to 0.011 Brier (95%, resampling races).

| A car that just boxed was | 0-2 s behind | 2-5 s behind | 0-2 s ahead | 2-5 s ahead |
|---|---:|---:|---:|---:|
| Rival boxes next lap | 14% | 19% | 5% | 8% |
| Same tyre wear, nobody boxing near | 3% | 3% | 3% | 3% |

What these do and do not show:
- **Better at seeing the race coming, not clearly better at the stop itself.** On the same 2,230 pairs at
  real stops, Brier went from 0.186 to 0.181, and the 95% interval of that gain includes zero.
- **The gain is mostly in 2025.** Who beats whom: 0.143 to 0.133 in 2025, 0.124 to 0.123 in 2026.
- **The last 10 laps belong to the running order.** It beats the model there.
- **2025-26 was scored twice while building this.** The first look led to one more term (laps left, in the
  chance of an extra stop), chosen on 2023-24 but prompted by the test. Read the gain as slightly flattering.
- **Tyre compounds have no measurable pace of their own.** Over race stints soft and hard sit within 0.05
  s/lap of medium, and the sign changes from race to race. Separate curves did not predict better, so
  compound only sets stint length.
- **Traffic is real but small.** Pricing it predicts lost seconds better, but does not improve the
  forecast of who finishes ahead.
- **Real rivals react, but barely optimise.** The fitted β is 0.25, and on 2025-26 it is no better than 0.
  Rational rivals fit far worse (log loss 0.208 at β = 3, 0.119 at 0).
- **Neighbours stopping together is not all reaction.** Cars 5-8 s apart, too far to undercut, also
  tend to stop around the same laps.
- **Part of 0.166 to 0.137 is one assumption.** The 1v1 engine's "stay out" number assumes we then stop
  at our best lap. The field forecast assumes we stop like a normal car. Given the engine's assumption,
  the field model scores 0.162. The comparison at real stops does not have this problem.

**Where the 1v1 engine falls short:**
- **It loses to the baseline in the last 10 laps** (0.100 vs 0.083). Near the flag, trust the gap.
- **It is overconfident at the top:** calls of 90% or more came true 87% of the time, and 70-90% came true 64% of the time.
- **It overrates the undercut when the rival covers next lap** (51% vs 43% real).
- **Calls themselves are not scored.** The other options never happened, so only forecasts
  for the action really taken can be checked.

## Assumptions and limits

- **Assumed, not measured:** fuel effect 0.04 s/lap; safety car and VSC stop cost at 67% and 81% of green, carried over from the earlier version's 2023-24 measurement; 1 s counts as racing distance and 1.5 s as traffic.
- **One cycle at a time.** A two-stop race is two cycles, decided in turn. The next compound
  is unknown, so new-set gain is an average. The field model only adds the expected cost of a
  further stop, at a full pit loss (assumed).
- **The field model plans one lap for our stop.** It cannot value waiting to see what rivals do,
  beyond redoing the call every lap.
- **Dry races only.**
- **No future safety cars.** A safety car that is out now makes a stop cheaper; that is all.
- **Public data only.** A team would replace the pace and tyre estimates with telemetry, and
  could make "how long can our tyres last" exact.

## Code

| File | Lines | Role |
|---|---:|---|
| `pitwall/race.py` | ~150 | Bundled races as lap-by-car tables, read only up to the lap of a call |
| `pitwall/model.py` | ~650 | Parameters, pit-cycle maths, pass hazard, rival response, traffic, the engine |
| `pitwall/traffic.py` | ~700 | The whole field: rejoin queue, rival game, break-even train |
| `pitwall/fit.py` | ~610 | Learns every parameter from 2023-24 |
| `pitwall/evaluate.py` | ~510 | Scores each part on 2025-26 against baselines |
| `pitwall/run.py` | ~190 | Replays a race in the terminal |
| `pitwall/web/` | ~3k | The dashboard: page, styles, `engine.js` and `traffic.js` (the engines, ported to JavaScript), and `drive.js` (our own logged stops) |
| `pitwall/export.py` | ~110 | Builds the dashboard as a static site for GitHub Pages |
| `pitwall/dashboard.py` | ~60 | Builds and previews the site locally |
| `pitwall/openf1.py` | ~190 | Refetches the bundled data from OpenF1 |

## Licence

Code: [MIT](LICENSE). Race data and files derived from it: CC BY-NC-SA 4.0 from
[OpenF1](https://openf1.org), non-commercial only. See [`DATA_LICENSE.md`](DATA_LICENSE.md).
OpenF1 is unofficial, and neither it nor PITWALL is associated with Formula 1, the FIA or
Formula One Management.
