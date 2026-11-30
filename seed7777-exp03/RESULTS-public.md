# Topic 10 Exp03: a third seed, with a new prompt order and successive-policy KL

Run on 16 November 2026, 124M model, one A100 40 GB per arm. Trainer, generator and prompt order all used seed 7777.

Arm B trains with 16 fixed (midtraining) rows per update, arm C with 64. Both publish a new policy every 64 updates, so the training data is up to 64 updates stale. The question is the same as in the first two experiments: does a larger share of fixed data slow the policy's drift under staleness, or does it only dilute the stale gradient?

## Rule outcome

**Held-out check: REPLICATES.** Arm B again forgot more held-out text than arm C. At update 128, B's held-out loss was 2.3% above the starting model (interval 0.8% to 3.8%) and C's was 0.2% below it (minus 1.7% to 1.4%). The gap is 2.5 points (1.4 to 3.6), against a pre-registered bar of 1.0 point. All three seeds now pass that bar at update 128, with gaps of 2.8, 4.0 and 2.5 points.

**Drift: DOES_NOT_SLOW_DRIFT.** Drift was measured as the KL between successive published policies. Arm C drifted as fast as arm B: S = 1 - K_C / K_B is minus 1.1%, interval minus 22.6% to plus 16.2%. The upper bound is under the 20% bar, so a slowing of 20% or more is ruled out. All readability conditions passed. This is the third seed in which fixed data does not slow drift.

**Full-length reading: UNMEASURED.** The cloud provider preempted arm C at update 185, and arm B reached its time limit at update 287. Neither arm has weights at 300, so the pre-registered late reading could not be made.

The rule was hashed before any job ran. One amendment, hashed while arm B was still training and before any result existed, moved arm C's evaluation to a separate job after the preemption. It changed no threshold.

## Held-out loss

The held-out set is 250 midtraining rows that neither arm trained on. Intervals are a paired bootstrap over rows.

| Update | Arm B change | Arm C change | Gap, B minus C |
| - | - | - | - |
| 64 | +1.3% (0.2 to 2.4) | 0.0% (minus 1.2 to 1.1) | 1.3 points (0.7 to 1.9) |
| 128 | +2.3% (0.8 to 3.8) | minus 0.2% (minus 1.7 to 1.4) | **2.5 points (1.4 to 3.6)** |
| 160 | +2.5% (0.6 to 4.4) | +0.4% (minus 1.5 to 2.4) | 2.1 points (0.5 to 3.6) |
| 192 | +4.6% (2.6 to 6.6) | no weights | |
| 224 | +6.8% (4.4 to 9.1) | no weights | |
| 256 | +7.2% (4.7 to 9.6) | no weights | |

Arm B kept forgetting for as long as it ran, reaching 7.2% above start at update 256. Whether arm C would have stayed flat over the same stretch is still unknown.

## Drift between successive policies

K is the KL from the older policy to the newer one per response token, on 2,048 rows sampled from the older policy.

| Pair | Arm B | Arm C |
| - | - | - |
| 0 to 64 | 0.00506 | 0.00482 |
| 64 to 128 | 0.00355 | 0.00389 |
| 128 to 192 | 0.00384 | no weights |
| 192 to 256 | 0.00335 | no weights |

These values agree within 15% with the lag KL that the trainer logged at age 63, so both measures read the same drift. Arm C's rows for the pair 64 to 128 were sampled again after the run, because the original rows were lost in the preemption. The same procedure applied to arm B gave 0.00350 against 0.00355 on its original rows.

## What was not checked

- Updates past 160 for arm C, and update 300 for either arm, in any of the three seeds.
- pass@k on the test set.
- A fresh, no-reuse arm and a second learning rate.

## Next test

The same question at a higher learning rate (3e-5). At 1e-5, drift is small, and a stabilizing effect might only show when the policy moves faster. Arms B and C would run to update 128 under the same held-out and drift rules, saving resume points so that a preemption does not end an arm.

## Files

Rule, amendment and hashes: `decision_rule.json`, `decision_rule_amendment_1.json` and their `.sha256.txt` files. Code: `exp03_modal.py`, `exp03_eval.py`, `analyze.py`, `patches/`. Results: `results/rule_outcome.json`. Code, weights, puzzle data and demonstration rows are the same Apache-2.0 pinned revisions as the earlier experiments. No token was used and no paid LLM was called.
