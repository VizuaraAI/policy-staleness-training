# Policy staleness, experiment 4: fixed data at a higher learning rate, with resumable runs

A 124M-parameter model, one A100 40 GB GPU per arm, seed 7777 for the trainer, the generator and the prompt order, 128 updates per arm.

## The question

Earlier experiments at learning rate 1e-5, over three seeds, found two things. An arm with 16 fixed (non-RL) rows per update forgets held-out text, while an arm with 64 does not. And the extra fixed data does not slow how fast the policy drifts. Drift at 1e-5 is small, so one doubt remained: a stabilizing effect might appear only when the policy moves faster. This experiment repeats the design at 3e-5 with the same pre-registered statistics. Those are the held-out gap D at update 128 against a 1-point bar, and S = 1 - K_C / K_B against a 20% bar, where K is the KL between successive published policies.

## Outcome

**Held-out gap: REPLICATES, and larger than at 1e-5.** At update 128 the 16-row arm's held-out loss was 17.7% above the starting model (95% interval 14.9 to 20.6) and the 64-row arm's 8.3% above it (5.7 to 10.8). D = 9.5 points (7.1 to 11.8), against 2.5 points (1.4 to 3.6) at 1e-5. Unlike at 1e-5, the 64-row arm also forgets; it forgets about half as much.

**Drift: DOES_NOT_SLOW_DRIFT.** S = plus 8.7% (minus 2.8 to plus 19.0). A slowing of 20% or more is ruled out, though the upper bound is close to the bar. The policy did move faster than at 1e-5: K for the 16-row arm was 0.0112 nats per token per 64-update cycle, 2.6 times the 1e-5 value. All four readability checks passed, including agreement within about 20% between the successive-policy KL and the in-run lag KL.

| Update | 16-row arm | 64-row arm | D |
| - | - | - | - |
| 32 | +14.8% (12.7 to 17.0) | +8.4% (6.2 to 10.5) | 6.5 (4.8 to 8.2) |
| 64 | +8.3% (6.2 to 10.4) | +3.6% (1.7 to 5.6) | 4.7 (3.6 to 5.7) |
| 96 | +13.1% (10.5 to 15.8) | +5.8% (3.4 to 8.2) | 7.2 (5.1 to 9.4) |
| 128 | +17.7% (14.9 to 20.6) | +8.3% (5.7 to 10.8) | 9.5 (7.1 to 11.8) |

Intervals resample the 252 held-out rows only; this is one seed. Both arms dip at update 64, where the first new policy is published, and the run does not explain the dip.

## Making runs resumable

In the previous experiment one arm was preempted and the other ran out of time, and neither could continue. Here the trainer saves a resumable (weights, optimizer) pair every 32 updates. A small generator patch keeps the published policy on its 64-update schedule. After each save, the pair, every rollout round, the generator's position and the trainer's bookkeeping are copied to persistent storage, and a restarted run rebuilds itself from the newest copy.

Before the main run, a short run was stopped on purpose and restarted on a new machine. The first update after the restart used the same rows and gave the same loss to the last digit, and the weights after it matched the uninterrupted run to 0.12% of the update. The first such test failed its pre-registered row check only because the rows came in a different order inside the batch: the recipe's without-replacement permutation depends on a counter that no restart restores. The check was amended, with the reason recorded and hashed, and a second test passed. In the main run nothing was preempted, so no resume was needed.

## Notes

- Rollout accuracy did not rise over the run at either learning rate.
- A rule written before any GPU job capped the projected cost. It first stopped the main run, because one short test ran slowly (31 seconds per update against 20 in the other). It was then amended, before any GPU job of the main run, to change only the budget, the cut line and the per-call time limit.

## Data and licences

The base model's pretraining data is 75% ClimbMix (CC BY-NC 4.0) and 25% Dolmino (ODC-By). This study did not download either dataset. It used the pretrained weights and the training repository's Apache-2.0 puzzle and demonstration data, for training and evaluation only, and redistributes none of it. The dependency lock was audited against OSV: no malicious packages, six with published advisories, kept for parity with the repository's pins.
