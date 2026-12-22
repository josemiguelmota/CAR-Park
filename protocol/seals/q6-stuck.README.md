# Seal: q6 stuck-slot thresholds (sensitivity of the abstention)

Sealed value announced in `protocol/protocol-v1.es.md` §2 (row "q6 y criterio de plaza atascada")
and in its section "Registro" (later seals, before 2027-01-08, without looking at any CAR-Park
result). The registered files `protocol/protocol-v1*` are not modified by this seal.

## What is sealed

- `results/seals/q6_stuck/q6_stuck.json`: one threshold per street/PMR series of the main analysis
  (12 series: 3 street, 9 PMR) × band (active / quiet of the series' `quiet_8h` window) × state
  (free / occupied), 48 cells, with the number of streaks, the own p99, whether the pooled p99 of
  the type was used (fewer than 20 streaks; 14 cells, all PMR quiet band) and the threshold
  (p99 + 30 min). It also carries a descriptive share (below).
- `results/seals/q6_stuck/manifest.json`: code commit `7c8778f`, `git_dirty: false`, database
  sha256 `b3fc1fa4…`, data cut 2026-12-18T22:59:02Z (the registered development cut).
- `src/carpark/protocol/q6_stuck.py`: the code that produced them (`make seal-q6-stuck`). It
  refuses to run if its inputs do not match `protocol/protocol-v1.sha256` or if the cut is not
  the registered one.

Check: `cd CAR-Park && shasum -a 256 -c protocol/seals/q6-stuck.sha256`.

## Role in the study

In the **main analysis** q6 is the fraction of sensors in state 2 and enters only the abstention,
through the term max_j q_j of the risk score ρ_t. q6 does not enter the degradation index D, has no
vulnerability profile, and does not enter the selector score or the switch rule, so it does not
change the point predictions; H2 is scored without abstention and abstention is evaluated in H4
(protocol-v1 §6, "Estimando y agregación"). These thresholds are used **only** in the registered
**sensitivity analysis of the abstention** (q6 = state 2 + stuck slots).

## Precisions (the registered text fixes them; written down here before use)

1. **Band.** By the Madrid hour only, using the series' `quiet_8h` window in
   `horario_actividad.json`; holidays are **not** treated as quiet, when estimating and when
   applying. A streak gets the band of its start; at application time a slot is compared with the
   threshold of the band of t.
2. **Age of a slot still in its first streak** (application). Measured from the sensor's first
   datum in the study dataset (emission view), the same in replay and live. It is a lower bound.
3. **State 2.** A change to or from state 2 is an event and closes the previous streak; state-2
   streaks have no threshold and are never marked stuck. One state-2 event in the whole
   development period.
4. **"Exceeds"** is strictly greater (>).
5. **Pooled p99 of the type** includes the streaks of the cell itself.
6. **Event instant.** The `Last-Modified` of the first on-time observation (emission view) that
   shows the change; streaks spanning the 16-Dec outage are dated accordingly.
7. **Abstention weights.** β1, β2, β3 (and η) are those chosen once, 8–10 Jan 2027, in the nested
   validation of protocol-v1 §5 with the main q6 (state 2); they are not re-chosen for this
   sensitivity, where only q6 inside max_j q_j changes; θ is swept for the risk–coverage curve. If
   β2 = 0 is selected, the sensitivity is identical to the main analysis and is reported as such.

## Known limitation (descriptive; the rule is not adjusted)

With this rule, **39.95 %** of the (sensor, emission instant) pairs between 08:00 and 22:00 Madrid
in the development period are marked stuck (252 179 / 631 176). Of those, **83 %** (209 528) come
from the **105 sensors without any eligible streak** (no change, or a single change, in 13 days);
among the other sensors the share is **10.6 %**; **246 of 289** sensors are marked at some point.
Excluding pairs still in the sensor's first streak the share is 7.96 %. Two reasons: the rule
excludes first and open streaks, which are the longest ones (censoring biases the p99 down), and
the p99 is counted per streak while the share is counted per instant (length-biased sampling).

Consequence for the study: in the sensitivity analysis, q6 of street and PMR series will be high
and almost constant and will dominate max_j q_j in ρ_t. That sensitivity will mostly measure a
shift of the abstention level in street and PMR series, not the detection of stuck-slot episodes.
It does not affect the main analysis (q6 = state 2), the vulnerability profiles, D, the selector,
or the confirmatory contrasts; H4 (AURC) is confirmatory with the main q6.
