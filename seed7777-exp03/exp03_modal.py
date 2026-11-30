"""Topic 10 Exp03 on Modal: third seed (trainer, generator and prompt order all 7777) of arms B and C, 300 updates each, then
per-row held-out loss and the KL between successive published policies. Deployed by ctl.py, then each arm is spawned.

    arm    A100-40GB: one arm of the trainer, then held-out loss per row on its snapshots, then successive-policy KL

Inputs (weights, prompts, anchors) are read from volume irb10-exp01, mounted read only. Records go to volume irb10-exp02
(reused) under exp03/. No token, key or secret is used anywhere in this file. No os._exit: a stage ends by returning.
"""
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import modal

APP = "irb10-exp03"
app = modal.App(APP)
vol = modal.Volume.from_name("irb10-exp02")
src_vol = modal.Volume.from_name("irb10-exp01").read_only()
VOL, SRC = "/vol", "/src"
ROOT_ON_VOL = f"{VOL}/exp03"
HERE = Path(__file__).resolve().parent
REPO = "/opt/repo"
REPO_SHA = "5b3eaa0f3ce39f695beb5d27a0bb0f92368b3118"
INIT = "controlled/mixed-2.14B"
SEED = 7777

GPU_RATE, CPU_RATE, MEM_RATE = 0.000583, 0.0000131, 0.00000222
HARD_USD, RESERVE_USD = 11.60, 0.10
CAP_S = 8150
POST_RESERVE_S, SAVE_RESERVE_S = 270, 180
ENVS = {"PYTHONUNBUFFERED": "1", "HF_HUB_DISABLE_TELEMETRY": "1", "DO_NOT_TRACK": "1", "VLLM_NO_USAGE_STATS": "1",
        "TOKENIZERS_PARALLELISM": "false", "PYTHONPATH": f"{REPO}/src", "HF_HUB_OFFLINE": "1"}

# Same layers as exp01 and exp02 up to the hashed pip install, so that layer is reused; then the repository, exp01's patch,
# the hooks, exp02's generator seed patch and exp03's prompt order patch.
image = (modal.Image.debian_slim(python_version="3.12").apt_install("git", "procps", "gcc", "g++")
         .add_local_file(HERE / "requirements.lock.txt", "/opt/requirements.lock.txt", copy=True)
         .run_commands("python -m pip install --no-deps --require-hashes -r /opt/requirements.lock.txt")
         .add_local_file(HERE / "patches" / "exp01.patch", "/opt/exp01.patch", copy=True)
         .add_local_file(HERE / "patches" / "exp01_hooks.py", "/opt/exp01_hooks.py", copy=True)
         .add_local_file(HERE / "patches" / "gen_seed_patch.py", "/opt/gen_seed_patch.py", copy=True)
         .add_local_file(HERE / "patches" / "prompt_seed_patch.py", "/opt/prompt_seed_patch.py", copy=True)
         .run_commands(
             f"git init -q {REPO}",
             f"git -C {REPO} fetch -q --depth 1 https://github.com/yudasong/unified-training.git {REPO_SHA}",
             f"git -C {REPO} checkout -q FETCH_HEAD",
             f"test $(git -C {REPO} rev-parse HEAD) = {REPO_SHA}",
             f"git -C {REPO} apply /opt/exp01.patch",
             f"cp /opt/exp01_hooks.py {REPO}/src/unified_training/exp01_hooks.py",
             "python /opt/gen_seed_patch.py",
             "python /opt/prompt_seed_patch.py")
         .env(ENVS))


# ------------------------------------------------------------------------------------------- cost guard

STOP = threading.Event()     # set by the watchdog; the stage ends by returning, never by a crash Modal could restart


class Ledger:
    """One JSON per stage on the volume: seconds so far, estimated dollars, and the seconds it was allowed."""

    def __init__(self, stage, gpu, cpu, mem, allowed):
        self.t0 = time.time()
        self.rec = dict(stage=stage, gpu=gpu, cpu=cpu, mem_gib=mem, start=self.t0, seconds=0.0, usd_est=0.0,
                        allowed_s=allowed, closed=False)
        self.rate = (GPU_RATE if gpu else 0.0) + cpu * CPU_RATE + mem * MEM_RATE
        os.makedirs(f"{ROOT_ON_VOL}/costlog", exist_ok=True)
        self.path = f"{ROOT_ON_VOL}/costlog/{stage}_{int(self.t0)}.json"
        self.lock = threading.Lock()
        self.beat()

    def beat(self, closed=False):
        with self.lock:
            s = time.time() - self.t0
            self.rec.update(seconds=round(s, 1), usd_est=round(s * self.rate, 4), closed=closed or self.rec["closed"])
            with open(self.path, "w") as f:
                json.dump(self.rec, f)
            try:
                vol.commit()
            except Exception as exc:  # a failed commit is retried at the next beat
                print("ledger commit failed:", type(exc).__name__, flush=True)


def spent_and_committed():
    """Dollars spent by all exp03 stages, and dollars still committed by stages that have not closed."""
    usd, committed = 0.0, 0.0
    d = Path(f"{ROOT_ON_VOL}/costlog")
    for p in d.glob("*.json") if d.is_dir() else []:
        r = json.loads(p.read_text())
        usd += r["usd_est"]
        if not r.get("closed"):
            rate = (GPU_RATE if r["gpu"] else 0.0) + r["cpu"] * CPU_RATE + r["mem_gib"] * MEM_RATE
            committed += max(r.get("allowed_s", 0) - r["seconds"], 0) * rate
    return usd, committed


def guarded(stage, gpu, cpu, mem, cap_s):
    """Refuses to start past the stop, and shortens the stage to what the stop leaves after other open stages."""
    vol.reload()
    usd, committed = spent_and_committed()
    rate = (GPU_RATE if gpu else 0.0) + cpu * CPU_RATE + mem * MEM_RATE
    room = (HARD_USD - RESERVE_USD - usd - committed) / rate
    allowed = min(cap_s, room)
    print(f"guard: {stage}: spent ${usd:.2f}, committed ${committed:.2f}, allowed {allowed:.0f} s of cap {cap_s} s", flush=True)
    if allowed < 1200:
        print(f"guard: refusing {stage}", flush=True)
        return None, 0
    led = Ledger(stage, gpu, cpu, mem, allowed)

    def beat():
        while True:
            time.sleep(60)
            led.beat()

    def stop_watch():
        time.sleep(allowed)
        print(f"watchdog: {allowed:.0f} s passed in {stage}, stopping child processes; the stage returns", flush=True)
        STOP.set()
        led.beat()
        subprocess.run(["pkill", "-KILL", "-f", "unified_training|train_unified"], check=False)

    threading.Thread(target=beat, daemon=True).start()
    threading.Thread(target=stop_watch, daemon=True).start()
    return led, allowed


# ------------------------------------------------------------------------------------------- one arm

ARMS = {
    "B": dict(m=16, publish=64, chunk=32, window=1, pace=1),
    "C": dict(m=64, publish=64, chunk=32, window=1, pace=1),
}
SNAPSHOTS = (64, 128, 160, 192, 224, 256, 288, 300)
PUBLISHED = (0, 64, 128, 192, 256)        # policy versions that generate rows; 300 closes the last, partial cycle
KL_ROUNDS_PER_VERSION = 4                  # 4 rounds of 512 rows sampled from each published policy


def local_inputs():
    """Copies inputs from exp01's volume to the container's disk."""
    t0 = time.time()
    root = Path("/tmp/in")
    (root / "nl_tower/unified_data/anchors").mkdir(parents=True)
    shutil.copytree(f"{SRC}/ckpt", root / "ckpt")
    shutil.copy(f"{SRC}/nl_tower/unified_data/nltw_m_train.json", root / "nl_tower/unified_data/nltw_m_train.json")
    shutil.copytree(f"{SRC}/nl_tower/unified_data/anchors/demos_tw1X_resp", root / "nl_tower/unified_data/anchors/demos_tw1X_resp")
    shutil.copytree(f"{SRC}/nl_tower/data", root / "nl_tower/data")
    print(f"inputs on local disk in {time.time() - t0:.0f} s", flush=True)
    return root


ROUND_KEYS = ("policy_version", "n_episodes", "pass_at_1", "pass_at_16", "pass_at_g", "mean_response_len", "generation_seconds",
              "verification_seconds", "n_truncated", "local_batch", "pass_num", "chunk_in_pass", "selected_indices", "n_prompt_rows",
              "prompt_seed")


def run_trainer(tag, spec, updates, deadline, root, log_dir, run):
    run.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, RUN_DIR=str(run), DATA_DIR=str(root), CKPT_DIR=str(root / "ckpt"), NL_TOWER_WORKDIR=str(root / "nl_tower"),
               EXP01_LOG_DIR=str(log_dir), EXP01_LAG_INTERVAL="16", EXP01_SNAPSHOTS=",".join(map(str, SNAPSHOTS)),
               EXP01_SNAPSHOT_DIR=str(log_dir.parent / "snapshots" / tag), PYTHON=sys.executable, GEN_STOP_GRACE="120",
               WANDB_MODE="disabled", EXP01_SEGMENT="0", EXP01_PACE_ROUNDS=str(spec["pace"]))
    C = f"{REPO}/experiments/controlled/configs"
    cfg = [f"{C}/common.env", f"{C}/base.env", f"{C}/init/mixed-2.14B.env", f"{C}/mix/m{spec['m']}.env", f"{C}/recipe/unified.env",
           f"{C}/layout/colocated1.env"]
    over = [f"UNIFIED_TRAIN_ITERS={updates}", "UNIFIED_EVAL_INTERVAL=0", "UNIFIED_EVAL_MILESTONE_INTERVAL=0", f"UNIFIED_DEADLINE_EPOCH={deadline:.0f}",
            f"UNIFIED_CHUNK={spec['chunk']}", f"UNIFIED_RECENCY_WINDOW={spec['window']}", f"UNIFIED_PUBLISH_INTERVAL={spec['publish']}",
            f"UNIFIED_SAVE_INTERVAL={spec['publish']}", "UNIFIED_STRICT_POLICY_AGE=0", "UNIFIED_MAX_POLICY_AGE_STEPS=0",
            "UNIFIED_REFRESH_ROUNDS_EVERY_STEP=1", "UNIFIED_RESCAN_EVERY=1000000000",
            f"UNIFIED_SPLIT_SEED={SEED}", f"UNIFIED_GEN_SEED={SEED}", f"UNIFIED_PROMPT_SEED={SEED}"]
    log_dir.mkdir(parents=True, exist_ok=True)
    with open(log_dir / "launcher.log", "a") as f:
        rc = subprocess.run(["bash", f"{REPO}/scripts/train_unified.sh", *cfg, *over], env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    if (run / "logs").is_dir():
        shutil.copytree(run / "logs", log_dir / "logs_seg0", dirs_exist_ok=True)
    for name in ("launch.env", "launch-resolved.env"):
        if (run / name).exists():
            shutil.copy(run / name, log_dir / name)
    with open(log_dir / "rounds.jsonl", "a") as f:
        for d in sorted((run / "rounds").glob("g*")):
            try:
                m = json.loads((d / "manifest.json").read_text())
                f.write(json.dumps({"seg": 0, "dir": d.name, **{k: m.get(k) for k in ROUND_KEYS}}) + "\n")
            except Exception as exc:
                f.write(json.dumps({"error": str(exc), "dir": d.name}) + "\n")
    vol.commit()
    return rc


def heldout_rows(ckpt, root, n_rows=256):
    """exp01's held-out pass (same rows, micro-batches and numerics), kept per row: [row id, nats, response tokens]."""
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM
    from unified_training.dataset import _episode_row
    from unified_training.episodes import load_round
    from unified_training.hf_trainer import _stack, group_rows_by_length, weighted_ce_sums

    device = torch.device("cuda")
    anchor = load_round(f"{root}/nl_tower/unified_data/anchors/demos_tw1X_resp")
    perm = np.random.default_rng((1235, 0)).permutation(len(anchor.index))
    ids = perm[-n_rows:]
    rows = []
    for e in ids:
        r = dict(_episode_row([anchor], (0, int(e)), seq_length=2048, pad_token_id=50256))
        r["sampling_filter"] = torch.tensor(False)
        r["heldout_id"] = int(e)
        rows.append(r)
    model = AutoModelForCausalLM.from_pretrained(str(ckpt), torch_dtype=torch.float32, attn_implementation="sdpa").to(device).eval()
    per_row, num_t, den_t = [], 0.0, 0.0
    with torch.no_grad():
        for micro in group_rows_by_length(rows, 8):
            b = _stack([{k: v for k, v in r.items() if k != "heldout_id"} for r in micro], device, trim=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=b["tokens"]).logits
            dm = b.get("denom_mask")
            for j, r in enumerate(micro):
                n, d = weighted_ce_sums(logits[j:j + 1], b["labels"][j:j + 1], b["loss_mask"][j:j + 1], None if dm is None else dm[j:j + 1],
                                        norm="response_tokens", top_k=-1, top_p=1.0, temperature=1.0,
                                        sampling_filter=b["sampling_filter"][j:j + 1], logprob_chunk_size=64)
                per_row.append([r["heldout_id"], float(n), float(d)])
                num_t += float(n)
                den_t += float(d)
            del logits
    del model
    torch.cuda.empty_cache()
    return dict(nats_per_token=num_t / max(den_t, 1.0), tokens=den_t, rows=len(per_row), first_row=int(ids[0]), per_row=per_row)


def rounds_by_version(run):
    """Round directories of this run, in generation order, grouped by the policy version that sampled them."""
    out = {}
    dirs = []
    for d in (run / "rounds").glob("g*"):
        try:
            m = json.loads((d / "manifest.json").read_text())
            dirs.append((int(m.get("local_batch", 0)), d.name, d, int(m["policy_version"])))
        except Exception:
            continue
    for _, _, d, v in sorted(dirs):
        out.setdefault(v, []).append(d)
    return out


def successive_kl(pairs, by_version, out_dir):
    """For each (v_old, v_new, path_old, path_new): token KL(pi_old || pi_new), full vocabulary, on response tokens of the first
    KL_ROUNDS_PER_VERSION rounds sampled from pi_old. Per row: [round, group, episode, tokens, kl_sum]. Same numerics as the lag hook."""
    import torch
    from unified_training.dataset import _episode_row
    from unified_training.episodes import load_round
    from unified_training.exp01_hooks import load_policy, row_kl_stats
    from unified_training.hf_trainer import _stack, group_rows_by_length

    device = torch.device("cuda")
    results = []
    for v_old, v_new, p_old, p_new in pairs:
        if STOP.is_set():
            break
        t1 = time.time()
        rdirs = by_version.get(v_old, [])[:KL_ROUNDS_PER_VERSION]
        if not rdirs or not (Path(p_old) / "model.safetensors").exists() or not (Path(p_new) / "model.safetensors").exists():
            results.append(dict(pair=[v_old, v_new], missing=True, rounds=[d.name for d in rdirs]))
            continue
        for d in rdirs:  # keep the rows on the volume for the record
            target = out_dir / "rounds" / d.name
            if not target.exists():
                shutil.copytree(d, target)
        rows = []
        for ri, d in enumerate(rdirs):
            rnd = load_round(d)
            for e in range(len(rnd.index)):
                r = dict(_episode_row([rnd], (0, e), seq_length=2048, pad_token_id=50256))
                r["kl_key"] = (ri, int(r["source_group_id"]), e)
                rows.append(r)
        old, new = load_policy(p_old, device), load_policy(p_new, device)
        per_row = []
        with torch.no_grad():
            for micro in group_rows_by_length(rows, 8):
                b = _stack([{k: v for k, v in r.items() if k != "kl_key"} for r in micro], device, trim=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    new_logits = new(input_ids=b["tokens"]).logits
                    old_logits = old(input_ids=b["tokens"]).logits
                n, kl, _ = row_kl_stats(new_logits, old_logits, b["labels"], b["denom_mask"])
                for r, nn, k in zip(micro, n, kl):
                    per_row.append([*r["kl_key"], int(nn), float(k)])
                del new_logits, old_logits
        del old, new
        torch.cuda.empty_cache()
        tok = sum(x[3] for x in per_row)
        rec = dict(pair=[v_old, v_new], rounds=[d.name for d in rdirs], rows=len(per_row), tokens=tok,
                   kl_per_token=sum(x[4] for x in per_row) / max(tok, 1), per_row=per_row, seconds=round(time.time() - t1, 1))
        (out_dir / f"kl_{v_old}_{v_new}.json").write_text(json.dumps(rec))
        vol.commit()
        results.append({k: rec[k] for k in ("pair", "rows", "tokens", "kl_per_token", "seconds")})
        print("successive KL", rec["pair"], rec["rows"], "rows", f"{rec['kl_per_token']:.6f}", rec["seconds"], "s", flush=True)
    return results


@app.function(image=image, gpu="A100-40GB", cpu=(4.0, 4.0), memory=(32768, 32768), timeout=CAP_S + 300,
              volumes={VOL: vol, SRC: src_vol}, scaledown_window=2, retries=0)
def arm(name: str, updates: int = 300, cap_s: int = CAP_S):
    home = Path(f"{ROOT_ON_VOL}/arms/{name}")
    vol.reload()
    if home.is_dir() and any(home.glob("started_*")):
        # each input runs once: a restart after a preemption is recorded and does nothing else
        (home / f"restart_refused_{int(time.time())}").write_text("")
        (Path(ROOT_ON_VOL) / f"done_{name}.json").write_text(json.dumps(dict(arm=name, restart_refused=True)))
        vol.commit()
        print(f"arm {name} already started once; not running again", flush=True)
        return dict(arm=name, skipped="already started once")
    led, allowed = guarded(f"arm{name}", "A100-40GB", 4, 32, min(cap_s, CAP_S))
    if led is None:
        Path(ROOT_ON_VOL).mkdir(parents=True, exist_ok=True)
        (Path(ROOT_ON_VOL) / f"done_{name}.json").write_text(json.dumps(dict(arm=name, refused=True)))
        vol.commit()
        return dict(arm=name, refused=True)
    home.mkdir(parents=True, exist_ok=True)
    (home / "started_0").write_text(str(time.time()))
    vol.commit()
    subprocess.run("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv", shell=True, check=False)
    t_start = led.t0
    root = local_inputs()
    log_dir = home / "log"
    run = Path(f"/tmp/runs/{name}")
    deadline = t_start + allowed - SAVE_RESERVE_S - POST_RESERVE_S
    rc = run_trainer(name, ARMS[name], updates, deadline, root, log_dir, run)
    seen = {json.loads(x)["u"] for x in open(log_dir / "updates.jsonl")} if (log_dir / "updates.jsonl").exists() else set()
    res = dict(arm=name, rc=rc, updates_done=len(seen), train_wall_s=time.time() - t_start)
    (home / "train_done.json").write_text(json.dumps(res))
    vol.commit()
    led.beat()
    print(json.dumps(res), flush=True)

    # held-out loss per row: init and every snapshot this arm has
    out = Path(f"{ROOT_ON_VOL}/heldout")
    out.mkdir(parents=True, exist_ok=True)
    snap = home / "snapshots" / name
    targets = [(f"{name}_init", root / "ckpt" / INIT)] + [(f"s{SEED}_{name}_{u}", snap / f"v{u:07d}") for u in SNAPSHOTS]
    done = []
    for label, ckpt in targets:
        if STOP.is_set() or time.time() - t_start > allowed - 90:
            print("held-out: out of time before", label, flush=True)
            break
        if not (Path(ckpt) / "model.safetensors").exists():
            print("held-out: no weights for", label, ckpt, flush=True)
            continue
        t1 = time.time()
        r = heldout_rows(ckpt, root)
        r.update(label=label, ckpt=str(ckpt), seconds=round(time.time() - t1, 1))
        (out / f"{label}.json").write_text(json.dumps(r))
        vol.commit()
        done.append(label)
        print(f"held-out {label}: {r['seconds']} s", flush=True)
    res["heldout_done"] = done

    # KL between successive published policies, on rows sampled from the older one
    by_version = rounds_by_version(run)
    res["rounds_per_version"] = {str(k): len(v) for k, v in sorted(by_version.items())}
    paths = {0: root / "ckpt" / INIT, **{u: snap / f"v{u:07d}" for u in SNAPSHOTS}}
    pairs = [(a, b, paths[a], paths[b]) for a, b in ((0, 64), (64, 128), (128, 192), (192, 256), (256, 300))]
    kl_dir = home / "succ_kl"
    kl_dir.mkdir(parents=True, exist_ok=True)
    if time.time() - t_start < allowed - 60:
        try:
            res["successive_kl"] = successive_kl(pairs, by_version, kl_dir)
        except Exception as exc:
            res["successive_kl_error"] = f"{type(exc).__name__}: {exc}"
            print("successive KL failed:", res["successive_kl_error"], flush=True)
    res["total_wall_s"] = time.time() - t_start
    (home / "done.json").write_text(json.dumps(res))
    (Path(ROOT_ON_VOL) / f"done_{name}.json").write_text(json.dumps(res))
    led.beat(closed=True)
    print(json.dumps(res), flush=True)
    return res
