# Policy staleness: training code

This is the training code behind the policy-staleness study in the Vizuara Inference Research Bootcamp (topic 10). It is shared so that every comparison in the study can run on one script with the same pinned versions.

The study trains a 124M-parameter model with RL on logic puzzles, using the trainer from [unified-training](https://github.com/yudasong/unified-training) at commit `5b3eaa0f3ce39f695beb5d27a0bb0f92368b3118`, starting from the checkpoint `controlled/mixed-2.14B`. The generator publishes a new policy every 64 updates, so most rollouts come from a policy that is out of date. The arms differ in how many fixed (non-RL) demonstration rows go into each update:

| Arm | Fixed rows per update | Policy published every |
| - | - | - |
| A (first seed only) | 16 | 1 update (fresh policy) |
| B | 16 | 64 updates |
| C | 64 | 64 updates |

## Folders

Each folder is one experiment and runs on its own. Each holds the Modal script, the patches applied to the trainer, the hashed dependency lock and the decision rule that was frozen before the run.

| Folder | Seed (trainer, generator) | Learning rate | Updates | Arms |
| - | - | - | - | - |
| `seed1234-exp01` | 1234 | 1e-5 | planned 300; B and C ran 251 and 240, A ran 19 | A, B, C |
| `seed4321-exp02` | 4321 | 1e-5 | 160 | B, C |
| `seed7777-exp03` | 7777 (also the prompt order) | 1e-5 | 300 | B, C |
| `lr3e-5-exp04` | 7777 | 3e-5 | 128, with resume points | B, C |

`seed1234-exp01` also prepares the inputs. Its `data` stage downloads the pinned public weights and data from Hugging Face (no token is needed) and checks them against the repository's checksums. The later experiments read those inputs from that run's Modal volume, `irb10-exp01`.

`patches/exp01.patch` is the change to the trainer, and `exp01_hooks.py` records the lag and KL measurements. The later folders add small patches for the generator seed, the prompt order and, in `lr3e-5-exp04`, resumable runs. `RESULTS-public.md`, where present, is the write-up of that run.

## Running it

You need your own [Modal](https://modal.com) account and an A100. Each script lists its stages in its first lines. For example:

```bash
cd seed1234-exp01
modal run exp01_modal.py::data
```

The scripts contain no tokens or keys. They mention a `ctl.py` that we used to launch them with our cost guards; it is not included, so run the stages directly.

## Licences

The trainer is Apache-2.0; see `seed1234-exp01/upstream_pins/NOTICE` for its third-party code and data. The base model's pretraining data is 75% ClimbMix (CC BY-NC 4.0) and 25% Dolmino (ODC-By). The study uses the pretrained weights and the repository's Apache-2.0 puzzle and demonstration data for training and evaluation only, and this repository redistributes none of it.

Written by the Vizuara research team, [Vizuara AI Labs](https://vizuara.ai).
