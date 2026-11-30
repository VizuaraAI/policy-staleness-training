"""Exp01 instrumentation of the unified trainer, with exp04's resume support. Installed as src/unified_training/exp01_hooks.py at
image build (exp01.patch imports it under that name); rank 0 only.

What it does, all behind environment variables, off by default:
  - logs, for every update, the policy version, row id, prompt group and use count of every consumed RL row
  - every EXP01_LAG_INTERVAL updates, measures on the rows just consumed the token KL from the generating policy to
    the current (pre-update) policy, and each response's summed log ratio for the effective sample size
  - EXP01_PACE_ROUNDS: the trainer waits for that many new generator rounds before each update, so that a non-strict
    run is stale but does not reuse rows
  - EXP01_SNAPSHOTS: writes weights at the named updates outside policies/, so generators never see them

exp04 additions (unchanged behaviour when unset):
  - EXP04_RESUME_INTERVAL=k: at the start of every update whose index is a positive multiple of k (right after the trainer
    saved its resumable pair at that update), writes RUN_DIR/exp04_requests/req_<step>.json: the finalized rounds the trainer
    sees, its per-row use counts and pacing counter. The Modal function copies the resume point to the volume from it.
  - EXP04_RESUME_STATE=path: a resumed run restores the use counts and pacing counter, so its first update proceeds at once on
    the restored newest round. Once that update has taken its rows, UNIFIED_GEN_HOLD_FILE is removed so the generator goes on.
  - after every update it also overwrites RUN_DIR/exp04_requests/req_latest.json, so that a resume point can be written from the
    pair the trainer saves when it stops at its deadline.
  - a snapshot that already exists from a dead segment is replaced.
"""
from __future__ import annotations

import json
import os
import shutil
import time
from collections import Counter
from pathlib import Path

import torch


def row_kl_stats(cur_logits, gen_logits, labels, denom_mask, chunk=2048):
    """Per row: response tokens, sum over them of KL(gen || cur), sum of log cur(token) - log gen(token)."""
    pos = denom_mask.ne(0)
    n_rows = labels.shape[0]
    idx = pos.nonzero()[:, 0]
    cur, gen, lab = cur_logits[pos].float(), gen_logits[pos].float(), labels[pos]
    kl = torch.zeros(n_rows, device=labels.device, dtype=torch.float64)
    ratio = torch.zeros(n_rows, device=labels.device, dtype=torch.float64)
    for s in range(0, cur.shape[0], chunk):
        c = torch.log_softmax(cur[s : s + chunk], dim=-1)
        g = torch.log_softmax(gen[s : s + chunk], dim=-1)
        k = (g.exp() * (g - c)).sum(-1).double()
        la = lab[s : s + chunk].unsqueeze(-1)
        r = (c.gather(-1, la) - g.gather(-1, la)).squeeze(-1).double()
        kl.index_add_(0, idx[s : s + chunk], k)
        ratio.index_add_(0, idx[s : s + chunk], r)
    n = torch.zeros(n_rows, device=labels.device, dtype=torch.float64)
    n.index_add_(0, idx, torch.ones_like(idx, dtype=torch.float64))
    return n.cpu().tolist(), kl.cpu().tolist(), ratio.cpu().tolist()


def load_policy(path, device):
    from transformers import AutoModelForCausalLM

    m = AutoModelForCausalLM.from_pretrained(str(path), torch_dtype=torch.float32, attn_implementation="sdpa")
    return m.to(device).eval().requires_grad_(False)


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp-{os.getpid()}"
    tmp.write_text(json.dumps(payload))
    os.replace(tmp, path)


class Exp01Hooks:
    def __init__(self, run_dir: Path):
        self.run_dir = Path(run_dir)
        self.log_dir = Path(os.environ["EXP01_LOG_DIR"])
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.lag_interval = int(os.environ.get("EXP01_LAG_INTERVAL", "0"))
        self.pace_rounds = int(os.environ.get("EXP01_PACE_ROUNDS", "0"))
        self.snapshots = {int(x) for x in os.environ.get("EXP01_SNAPSHOTS", "").split(",") if x}
        self.snap_dir = Path(os.environ.get("EXP01_SNAPSHOT_DIR", self.run_dir / "snapshots"))
        self.seg = int(os.environ.get("EXP01_SEGMENT", "0"))  # attempt number; the analysis keeps the latest segment per update
        self.resume_interval = int(os.environ.get("EXP04_RESUME_INTERVAL", "0") or 0)
        self.req_dir = self.run_dir / "exp04_requests"
        self.hold_file = os.environ.get("UNIFIED_GEN_HOLD_FILE", "")
        self.uses: Counter = Counter()
        self.rounds_at_last = 0
        self.resume_step: int | None = None
        self.expected_ri: int | None = None
        self.stream = None
        state = os.environ.get("EXP04_RESUME_STATE", "")
        if state:
            st = json.loads(Path(state).read_text())
            self.uses = Counter({int(i): int(c) for i, c in st["uses"]})
            self.rounds_at_last = int(st["rounds_at_last"])
            self.resume_step = int(st["step"])
            # the first update proceeds at once on the newest restored round only if it is newer than the last one paced
            self.expected_ri = int(st["n_rounds"]) - 1 if int(st["n_rounds"]) > self.rounds_at_last else None
        self.wait_s = 0.0
        self.pending: dict | None = None
        self.gen_cache: dict[int, torch.nn.Module] = {}
        self.updates = open(self.log_dir / "updates.jsonl", "a", buffering=1)
        self.lag = open(self.log_dir / "lag.jsonl", "a", buffering=1)

    @classmethod
    def from_env(cls, run_dir):
        return cls(run_dir) if os.environ.get("EXP01_LOG_DIR") else None

    def pace(self, stream, step, gbs, stop_file, deadline_epoch):
        """Hold the update until EXP01_PACE_ROUNDS new rounds exist and the window holds a full batch."""
        if not self.pace_rounds or stream is None:
            self.wait_s = 0.0
            return
        self.stream = stream
        t0 = time.monotonic()
        ready = False
        while True:
            stream.rescan()
            n = len(stream._rounds)
            if n - self.rounds_at_last >= self.pace_rounds and len(stream._eligible_refs) >= gbs:
                self.rounds_at_last = n
                ready = True
                break
            if Path(stop_file).exists() or (deadline_epoch > 0 and time.time() >= deadline_epoch):
                break
            if time.monotonic() - t0 > 900:
                raise RuntimeError(f"exp01 pacing: no {self.pace_rounds} new rounds within 900 s at update {step + 1}")
            time.sleep(0.25)
        self.wait_s = time.monotonic() - t0
        if ready and self.resume_interval and step > 0 and step % self.resume_interval == 0 and step != self.resume_step:
            self.request_resume_point(stream, step)

    def request_resume_point(self, stream, step):
        """Uses cover updates 0 to step-1; the newest round is the one update `step` will consume."""
        names = [Path(r.round_dir).name for r in stream._rounds]
        _atomic_json(self.req_dir / f"req_{step:07d}.json",
                     dict(step=step, seg=self.seg, t=time.time(), rounds=names, n_rounds=len(names), rounds_at_last=len(names) - 1,
                          newest_round=names[-1] if names else None, uses=[[int(i), int(c)] for i, c in self.uses.items()]))

    def before_update(self, step, rl_micro, add_micro, model, device, stack):
        rows = [r for micro in rl_micro for r in micro]
        ids = [int(r["source_row_id"]) for r in rows]
        versions = [int(r["source_policy_version"]) for r in rows]
        groups = [int(r["source_group_id"]) for r in rows]
        for i in ids:
            self.uses[i] += 1
        self.pending = dict(
            u=step, seg=self.seg, t0=time.time(), wait_s=round(self.wait_s, 3), id=ids, v=versions, g=groups,
            use=[self.uses[i] for i in ids], n_anchor=sum(len(m) for m in add_micro),
            # exp02: ids of the fixed (anchor) rows consumed, so the held-out set can exclude them
            aid=[int(r["source_row_id"]) if "source_row_id" in r else -1 for m in add_micro for r in m],
        )
        if self.resume_step is not None and step == self.resume_step:
            # exp04: the first update after a resume must use the restored newest round
            self.pending["resumed_at"] = step
            self.pending["resume_round_ok"] = (bool(ids) and all(i // 1_000_000 == self.expected_ri for i in ids)) if self.expected_ri is not None else None
            if self.hold_file:
                try:
                    os.remove(self.hold_file)
                except FileNotFoundError:
                    pass
        if self.lag_interval and (step + 1) % self.lag_interval == 0:
            self._measure_lag(step, rl_micro, model, device, stack)

    def _gen_model(self, version, device):
        if version not in self.gen_cache:
            while len(self.gen_cache) >= 2:
                self.gen_cache.pop(next(iter(self.gen_cache)))
            torch.cuda.empty_cache()
            self.gen_cache[version] = load_policy(self.run_dir / "policies" / f"v{version:07d}", device)
        return self.gen_cache[version]

    def _measure_lag(self, step, rl_micro, model, device, stack):
        t0 = time.monotonic()
        rows = [r for micro in rl_micro for r in micro]
        by_version: dict[int, list] = {}
        for r in rows:
            by_version.setdefault(int(r["source_policy_version"]), []).append(r)
        out = dict(u=step, seg=self.seg, row=[], errors=[])
        for version, vrows in sorted(by_version.items()):
            try:
                gen = self._gen_model(version, device)
            except Exception as exc:  # a pruned policy is recorded, never silently treated as fresh
                out["errors"].append(f"v{version}: {type(exc).__name__}: {exc}")
                continue
            for i in range(0, len(vrows), 8):
                part = vrows[i : i + 8]
                b = stack(part, device, trim=True)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    cur_logits = model(input_ids=b["tokens"]).logits
                    gen_logits = gen(input_ids=b["tokens"]).logits
                n, kl, ratio = row_kl_stats(cur_logits, gen_logits, b["labels"], b["denom_mask"])
                for r, nn, k, q in zip(part, n, kl, ratio):
                    out["row"].append([int(r["source_row_id"]), version, int(r["source_group_id"]), int(nn), k, q])
                del cur_logits, gen_logits
        out["seconds"] = round(time.monotonic() - t0, 2)
        self.lag.write(json.dumps(out) + "\n")

    def after_update(self, step, model, tokenizer, grad_norm, num, den):
        p = self.pending or {}
        p.update(grad_norm=grad_norm, loss=num / max(den, 1.0), tokens=den, t1=time.time())
        self.updates.write(json.dumps(p) + "\n")
        self.pending = None
        if self.resume_interval and self.stream is not None:
            # exp04: state after `step` updates, for a resume point at a stop or deadline save (not at the planned points)
            names = [Path(r.round_dir).name for r in self.stream._rounds]
            _atomic_json(self.req_dir / "req_latest.json",
                         dict(step=step, seg=self.seg, t=time.time(), rounds=names, n_rounds=len(names), rounds_at_last=self.rounds_at_last,
                              newest_round=names[-1] if names else None, uses=[[int(i), int(c)] for i, c in self.uses.items()], kind="latest"))
        if step in self.snapshots:
            target = self.snap_dir / f"v{step:07d}"
            staged = self.snap_dir / f".v{step:07d}.tmp"
            if staged.exists():
                shutil.rmtree(staged)
            staged.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(staged, safe_serialization=True)
            tokenizer.save_pretrained(staged)
            (staged / "DONE").touch()
            if target.exists():  # exp04: written by a segment that died after this update; this segment redid it
                shutil.rmtree(target)
            os.replace(staged, target)
