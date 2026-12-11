# Experiment Readout Memo: New Ad Variant vs PSA Control

**To:** Growth & Marketing leadership | **From:** Mansi Jha, Data Analyst | **Date:** 11 December 2026

> **Recommendation: SHIP**, and plan revenue on the steady-state lift (~+0.5 pp), not the headline average (+0.75 pp).

*Data note: runs on a simulated replica of the Kaggle "Marketing A/B Testing" dataset (588,101 users); exact figures will shift slightly on the real file.*

## 1. Hypothesis
H0: ad and PSA convert at the same rate. H1: they differ. Two-sided two-proportion Z-test, alpha = 0.05.

## 2. Can we trust the experiment?
- Assignment integrity (SQL): 0 missing, 0 duplicate users, 0 users in both groups.
- SRM: planned 96/4, observed 96.01/3.99 (chi-square 0.13, p = 0.72). Pass.
- Power: a 20% relative lift needs ~12,261 Control users; we had 23,470 (detects >=14% relative). Adequately powered.

## 3. Results
| | Control (PSA) | Treatment (Ad) |
|---|---|---|
| Users | 23,470 | 564,631 |
| Conversion | 1.79% | 2.54% |

Absolute lift **+0.75 pp** (95% CI +0.56 to +0.91) · Relative lift **+41.5%** (95% CI +28% to +56%) · Z = 7.15 · p = 8.5e-13.

## 4. The catch: novelty
Days 1-4 lift +1.27 pp vs days 8-14 lift +0.51 pp (95% CI +0.25 to +0.74, p = 0.0003). The lift keeps ~40% of its early size, then flattens from about day 9.

## 5. Who responds
Relative lift is similar across ad-frequency quartiles (~+30% to +45%); heavy viewers (28+ ads) deliver most of the absolute gain (~+1.9 pp). Day and hour cuts are exploratory.

## 6. Projected impact per 1M users
| Scenario | Extra conversions | 95% range |
|---|---|---|
| Headline | +7,452 | 5,628-9,125 |
| **Steady state (plan on this)** | **+5,095** | **2,451-7,435** |

## 7. Decision and next steps
**SHIP.** Forecast with the steady-state range; keep a 5-10% holdout to confirm the lift holds near +0.5 pp; consider frequency targeting; re-test against a no-ad holdout (Control saw a PSA).
Rollback trigger: post-launch lift below +0.25 pp for two consecutive weeks.
