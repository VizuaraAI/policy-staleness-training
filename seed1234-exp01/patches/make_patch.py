"""Applies the Exp01 edits to a clean clone at the pinned commit and writes the diff to exp01.patch.

    python3 make_patch.py REPO_DIR
"""
import subprocess
import sys
from pathlib import Path

repo = Path(sys.argv[1])
HERE = Path(__file__).resolve().parent
SHA = "5b3eaa0f3ce39f695beb5d27a0bb0f92368b3118"


def git(*a):
    return subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True, text=True).stdout


assert git("rev-parse", "HEAD").strip() == SHA
git("checkout", "--", ".")


def edit(path, old, new):
    p = repo / path
    s = p.read_text()
    assert s.count(old) == 1, (path, old, s.count(old))
    p.write_text(s.replace(old, new))


edit("src/unified_training/dataset.py",
     '''        "source_policy_version": torch.tensor(int(_row["policy_version"]), dtype=torch.int64),
''',
     '''        "source_policy_version": torch.tensor(int(_row["policy_version"]), dtype=torch.int64),
        # exp01: row identity and prompt group, for the per-update consumption log.
        "source_row_id": torch.tensor(int(round_i) * 1_000_000 + int(ep_i), dtype=torch.int64),
        "source_group_id": torch.tensor(int(_row["group_id"]), dtype=torch.int64),
''')
edit("src/unified_training/hf_trainer.py",
     '''        if k == "source_policy_version":
            continue  # CPU provenance, not a model input or loss tensor.
''',
     '''        if k.startswith("source_"):
            continue  # CPU provenance, not a model input or loss tensor.
''')
edit("src/unified_training/hf_trainer.py",
     '''from unified_training.freshness_batch import fetch_fresh_batch
''',
     '''from unified_training.exp01_hooks import Exp01Hooks
from unified_training.freshness_batch import fetch_fresh_batch
''')
edit("src/unified_training/hf_trainer.py",
     '''    t_log = time.monotonic()
    paused = False
''',
     '''    t_log = time.monotonic()
    paused = False
    exp01 = Exp01Hooks.from_env(run_dir) if is_rank0 else None
''')
edit("src/unified_training/hf_trainer.py",
     '''        base = step * gbs
        if max_policy_age_steps and not strict_policy_age:
''',
     '''        base = step * gbs
        if exp01 is not None:
            exp01.pace(primary_stream, step, gbs, stop_file, deadline_epoch)
        if max_policy_age_steps and not strict_policy_age:
''')
edit("src/unified_training/hf_trainer.py",
     '''        n_add_micro, n_pretrain_micro = len(add_micro), len(pretrain_micro)
''',
     '''        n_add_micro, n_pretrain_micro = len(add_micro), len(pretrain_micro)
        if exp01 is not None:
            exp01.before_update(step, rl_micro, add_micro, model, device, _stack)
''')
edit("src/unified_training/hf_trainer.py",
     '''        opt.step()
        step += 1
''',
     '''        opt.step()
        step += 1
        if exp01 is not None:
            exp01.after_update(step, model, tokenizer, float(grad_norm), float(num_acc), float(local_den))
''')
(HERE / "exp01.patch").write_text(git("diff"))
print((HERE / "exp01.patch").read_text())
