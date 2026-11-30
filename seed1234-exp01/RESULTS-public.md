# Topic 10 Exp01: does fixed data reduce policy lag or only dilute it?

Run on 6 November 2026, 124M model, A100 40 GB, one seed.

## Rule outcome

**ONLY_DILUTES.** Staleness is visible at this learning rate (G1 passes), and fixed data does not slow drift by the required amount (G2 fails). Arm C has 9.4% lower lag KL than arm B, 95% bootstrap interval 4.3% to 14.4%, against a gate of 20%. By the review's rule, RQ2 becomes "does fixed data only dilute?", and the paper drops the stabilizer claim.

The 9.4% is itself fragile. Without arm B's measurement at update 175, it falls to 1.0% (post hoc). The cycles give 3.0%, minus 11.5% and 29.5%. The interval covers prompt sampling only, because there is one seed.

The result does not prove pure dilution. It says that this run gives no support for a stabilizing effect.

## Gates

| Gate | Measure | Result | Status |
| - | - | - | - |
| G0 age, B | median age, bounds used 28 to 96 | 32.0 (30.5 over its first 240 updates) | pass |
| G0 age, C | same | 30.0 | pass under the amended bound, **fail under the review's 32 to 96** |
| G0 reuse | at most 1.2 | B 1.0, C 1.0 | pass |
| G0 noise floor | at least 0.3 | minus 0.011 at update 128, 0.076 at update 192 | **fail**, so the gradient cosine is unmeasured |
| G1 part a | lag KL at k=64 minus k=1, update 128 | 0.00339, interval 0.00307 to 0.00373 | pass |
| G1 part b | ESS at k=64 below 0.5 | 0.149 | pass, by ESS alone |
| G2 | R at least 0.20, lower bound above zero | R 0.094, interval 0.043 to 0.144 | **fail** |

The age bound was changed before any output existed, because an interval of 64 gives a median near 30 by arithmetic. Under the review's bound as written, arm C fails G0 and the outcome is UNMEASURED. The reader should keep both readings in mind.

## Key numbers

Lag KL in nats per response token, mean over cycles 0 to 2 of the training log:

| Age in updates | Arm B | Arm C |
| - | - | - |
| 15 | 0.00189 | 0.00178 |
| 31 | 0.00257 | 0.00250 |
| 47 | 0.00380 | 0.00305 |
| 63 | 0.00378 | 0.00358 |

Probe from arm B's saved policies:

| Update | k | Lag KL | ESS |
| - | - | - | - |
| 128 | 1 | 0.00007 | 0.94 |
| 128 | 4 | 0.00057 | 0.62 |
| 128 | 16 | 0.00320 | 0.16 |
| 128 | 64 | 0.00346 | 0.15 |
| 192 | 64 | 0.00345 | 0.15 |
| 192 | 128 | 0.00646 | 0.12 |

**P1 is not supported.** Lag KL was not linear in k times learning rate. At update 128 it rose 45 times from k=1 to k=16 and then barely moved to k=64. A line through the origin has R squared 0.43. ESS falls below one half between k=4 and k=16, a product of 4e-5 to 1.6e-4. The range of the 0.76B setting after converting to the same product, 1.2e-5 to 4.4e-5, ends just above k=4 here.

**P2 depends on the measure.** At update 128, 16 fixed rows are 2.6% of the tokens, 7.7% of the summed gradient norm and 1.0% of the update by projection. At 128 rows the figures are 17.3%, 24.1% and 9.5%. The fixed and RL gradients are nearly orthogonal, with cosine about 0.01. Update 192 agrees.

**P3 is the same as G2** and fails.

Learning, first 256 Base test questions, 16 samples per question. Held-out loss is on 256 midtraining rows the runs did not draw; the starting model scores 0.01498.

| Arm | Update | pass@1 | pass@16 | Held-out nats | Change from start |
| - | - | - | - | - | - |
| B | 128 | 0.0188 | 0.152 | 0.01538 | +2.7% |
| B | 192 | 0.0200 | 0.148 | 0.01564 | +4.4% |
| C | 128 | 0.0210 | 0.176 | 0.01496 | minus 0.1% |
| C | 192 | 0.0237 | 0.199 | 0.01496 | minus 0.1% |

Retention is the clearest difference between the arms: B forgets and C does not. This is not gated, has one seed and had no significance test. It fits the review's correction 13 and its fallback recipe, which chooses the share for retention.

Arm A, 19 updates: lag KL 0.00008 and ESS 0.94 at age 1, in agreement with the probe's k=1. It trained on rows used 4.0 times each on average, which is how the recipe behaves with one generator. The 15 seconds per update in the repository's README appears to rest on this; arm A's own updates took 15.4 seconds. Arm A is not a clean 512-row reference.

Figure: `figure_lag_kl.png`.

## Departures from the design

The rule, its hash and three amendments are in this folder, each hashed before the outputs it concerns were opened.

- B and C ran 251 and 240 updates, not 300. G2 uses 3 complete cycles, not 4. Amendment 2 set 256; then my per-arm deadline stopped them short. That deadline was my error.
- Each stale round was 512 rows and the trainer waited for it. The design did not state this, and without it the code reuses rows.
- The save interval, milestones and age filter of the recipe were changed for B and C, since each would have published extra policies or repeated rows.
- Probe points were 128 and 192, not 150 and 300, because no weights were saved at the end of the shortened runs. G1 was decided on update 128 alone. Update 192 has only k=64 and 128.
- Arm A ran 19 updates of a planned 300. It has no checkpoint, so there is no fresh arm in the learning table.
- Evaluation used 16 samples per question, not 32, and updates 128 and 192, not 150 and 300.

## What failed

- The gradient probe is uninformative at this batch count. The cosine between two independent means of 8 batches is near zero, so no statement about gradient direction can be made.
- Arms B and C hit the deadline, as above. Finishing was not worth it: C's state at 240 was not saved, and B's save at 251 published an off-cycle policy.
- The first probe attempt at update 192 could not start its generator because GPU memory was still held. It was rerun in a fresh container, and update 128 was not repeated.
- Modal preempted one short test. The arms were not preempted.
- A network drop ended the session after arms B and C. No paid stage was repeated.
- The first version of the watchdog used `os._exit`, which another run found Modal restarts. It never fired here. It was replaced before the second probe attempt, the evaluation and arm A, which ran with `retries=0`. The guard stayed alive and was hardened during the run.

## What was not checked

- Run to run variation. There is one seed, so a 9% gap may be noise or may hide a real effect.
- The numerical gap between the trainer (float32 weights under bfloat16 autocast) and vLLM (bfloat16). Lag KL is computed in the trainer only.
- Whether disabling the FlashInfer sampler in evaluation changes anything. Training did not set this.
- The rebuilt test file does not match the recorded md5, though its first qids do, and its contents were not compared in full. Prompts, demonstration rows, anchor index and weights did match their recorded checksums.
- Pretraining-text retention, because ClimbMix was not downloaded.
- The kill rule, which needs a follow-up and does not arise while G1 passes.

## Licences

Code, weights, puzzle data and demonstration rows are Apache-2.0 at pinned revisions and ungated. Repository commit `5b3eaa0f3c`, weights revision `be76db59fd`. No token was used and no paid LLM was called.

Audit: 206 pinned packages, none flagged malicious by OSV. Five have advisories (diskcache, setuptools, torch, transformers, vllm), kept because the repository pins them for parity. The containers hold no secrets. See `audit_osv.json`.

## Files

Rule: `decision_rule.json`, three amendments and their `.sha256.txt` files. Results: `results/rule_outcome.json`, `results/posthoc.json`, `results/updates.parquet` (age and use count of every consumed row), `results/lag.parquet`, `results/grad_probe.parquet`, `results/grad_shares.parquet`, `results/evals.parquet`.
