"""Topic 10 Exp04 on Modal: arms B and C of Exp03 at learning rate 3e-5, seed 7777, to update 128, with resume points on the volume.

    arm_smoke(name, launch_no)   A100-40GB, 8 updates, resume points every 4; attempt 1 stops itself after update index 5, the
                                 controller relaunches it, attempt 2 resumes from 4 and checks the resumed update against attempt 1
    arm_full(name, launch_no)    A100-40GB, 128 updates, resume points at 32, 64 and 96, then held-out loss per row and the KL
                                 between successive published policies

Every call resumes from the newest COMPLETE resume point of its arm. Inputs (weights, prompts, anchors) are read from volume
irb10-exp01, mounted read only. Records go to volume irb10-exp02 under exp04/<mode>/. No token, key or secret is used anywhere
in this file. No os._exit: a call ends by returning.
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

APP = "irb10-exp04"
app = modal.App(APP)
vol = modal.Volume.from_name("irb10-exp02")
spend = modal.Dict.from_name("irb10-exp04-spend", create_if_missing=True)   # live mirror of the ledger, readable across containers
src_vol = modal.Volume.from_name("irb10-exp01").read_only()
VOL, SRC = "/vol", "/src"
ROOT_ON_VOL = f"{VOL}/exp04"
HERE = Path(__file__).resolve().parent
REPO = "/opt/repo"
REPO_SHA = "5b3eaa0f3ce39f695beb5d27a0bb0f92368b3118"
INIT = "controlled/mixed-2.14B"
SEED = 7777
LR = "3e-5"
GPU = "A100-40GB"

GPU_RATE, CPU_RATE, MEM_RATE = 0.000583, 0.0000131, 0.00000222
RATE = GPU_RATE + 4 * CPU_RATE + 32 * MEM_RATE            # 0.0007064 USD per container second
LIMIT_USD, RESERVE_USD = 6.80, 0.10                        # in-app limit over every exp04 call, smoke included (amendment 2: 6.40 -> 6.80)
MAX_ATTEMPTS = 6
LEASE_STALE_S = 150
MODES = {
    "smoke": dict(updates=8, save=4, publish=4, resume=4, lag=4, snapshots=(4, 5, 8), cap=900, timeout=1100, min_start=300,
                  save_reserve=60, post_reserve=150, stop_after_u=5),
    "full": dict(updates=128, save=32, publish=64, resume=32, lag=16, snapshots=(32, 64, 96, 128), cap=4700, timeout=5000, min_start=600,
                 save_reserve=120, post_reserve=240, stop_after_u=None),
}
ENVS = {"PYTHONUNBUFFERED": "1", "HF_HUB_DISABLE_TELEMETRY": "1", "DO_NOT_TRACK": "1", "VLLM_NO_USAGE_STATS": "1",
        "TOKENIZERS_PARALLELISM": "false", "PYTHONPATH": f"{REPO}/src", "HF_HUB_OFFLINE": "1"}

# Same layers as exp01 to exp03 up to the hashed pip install, so that layer is reused; then the repository, exp01's patch, the hooks
# (exp04 version, installed under the name exp01.patch imports), exp02's generator seed patch, exp03's prompt order patch and
# exp04's resume patch.
image = (modal.Image.debian_slim(python_version="3.12").apt_install("git", "procps", "gcc", "g++")
         .add_local_file(HERE / "requirements.lock.txt", "/opt/requirements.lock.txt", copy=True)
         .run_commands("python -m pip install --no-deps --require-hashes -r /opt/requirements.lock.txt")
         .add_local_file(HERE / "patches" / "exp01.patch", "/opt/exp01.patch", copy=True)
         .add_local_file(HERE / "patches" / "exp04_hooks.py", "/opt/exp04_hooks.py", copy=True)
         .add_local_file(HERE / "patches" / "gen_seed_patch.py", "/opt/gen_seed_patch.py", copy=True)
         .add_local_file(HERE / "patches" / "prompt_seed_patch.py", "/opt/prompt_seed_patch.py", copy=True)
         .add_local_file(HERE / "patches" / "resume_patch.py", "/opt/resume_patch.py", copy=True)
         .run_commands(
             f"git init -q {REPO}",
             f"git -C {REPO} fetch -q --depth 1 https://github.com/yudasong/unified-training.git {REPO_SHA}",
             f"git -C {REPO} checkout -q FETCH_HEAD",
             f"test $(git -C {REPO} rev-parse HEAD) = {REPO_SHA}",
             f"git -C {REPO} apply /opt/exp01.patch",
             f"cp /opt/exp04_hooks.py {REPO}/src/unified_training/exp01_hooks.py",
             "python /opt/gen_seed_patch.py",
             "python /opt/prompt_seed_patch.py",
             "python /opt/resume_patch.py")
         .env(ENVS))


def commit():
    try:
        vol.commit()
    except Exception as exc:  # retried at the next beat
        print("volume commit failed:", type(exc).__name__, flush=True)


# ------------------------------------------------------------------------------------------- cost ledger and guard

STOP = threading.Event()     # set by a watchdog; the call ends by returning, never by a crash Modal could restart
MONEY = threading.Event()    # set when all exp04 calls together reach the in-app limit


def dict_put(key, usd):
    try:
        spend.put(key, float(usd))
        return True
    except Exception as exc:
        print("spend mirror write failed:", type(exc).__name__, flush=True)
        return False


def dict_total():
    try:
        return sum(float(v) for _, v in spend.items())
    except Exception as exc:
        print("spend mirror read failed:", type(exc).__name__, flush=True)
        return None


class Ledger:
    """One JSON per call attempt on the volume: seconds so far, estimated dollars, the seconds it was allowed, and why it started."""

    def __init__(self, stage, allowed, extra):
        self.t0 = time.time()
        self.rec = dict(stage=stage, gpu=GPU, cpu=4, mem_gib=32, start=self.t0, seconds=0.0, usd_est=0.0, allowed_s=allowed, closed=False,
                        **extra)
        os.makedirs(f"{ROOT_ON_VOL}/costlog", exist_ok=True)
        self.path = f"{ROOT_ON_VOL}/costlog/{stage}_{int(self.t0)}.json"
        self.lock = threading.Lock()
        self.beat()

    def beat(self, closed=False, **upd):
        with self.lock:
            s = time.time() - self.t0
            self.rec.update(seconds=round(s, 1), usd_est=round(s * RATE, 4), closed=closed or self.rec["closed"], **upd)
            with open(self.path, "w") as f:
                json.dump(self.rec, f)
            dict_put(self.rec["stage"] + f"_{int(self.t0)}", self.rec["usd_est"])
        commit()


def costlogs():
    d = Path(f"{ROOT_ON_VOL}/costlog")
    out = []
    for p in sorted(d.glob("*.json")) if d.is_dir() else []:
        try:
            out.append((p, json.loads(p.read_text())))
        except Exception:
            continue
    return out


def spent_now():
    """Dollars spent by all exp04 calls: the larger of the volume ledger (as of the last reload) and its live mirror."""
    usd = sum(r["usd_est"] for _, r in costlogs())
    live = dict_total()
    return max(usd, live or 0.0), usd, live


def close_dead_attempts(prefix, attempt):
    """A new attempt of an arm means earlier attempts are dead (preempted, timed out, stopped): their time is no longer committed."""
    for p, r in costlogs():
        if r["stage"].startswith(prefix) and not r.get("closed"):
            r.update(closed=True, superseded_by_attempt=attempt)
            p.write_text(json.dumps(r))
    commit()


def guarded(stage, cap_s, min_s, extra):
    """Refuses to start past the in-app limit and caps the call at what the limit leaves. While the call runs, a watchdog reads the
    live spend of every exp04 call each minute and stops work when the total reaches the limit; a second one kills the trainer at
    the call's own time cap (the trainer's own deadline, 240 s earlier, normally ends it first with a resumable save)."""
    vol.reload()
    usd, vol_usd, live = spent_now()
    room = (LIMIT_USD - RESERVE_USD - usd) / RATE
    allowed = min(cap_s, room)
    print(f"guard: {stage}: spent ${usd:.2f} (volume ${vol_usd:.2f}, live {live}), allowed {allowed:.0f} s of cap {cap_s} s", flush=True)
    if allowed < min_s:
        print(f"guard: refusing {stage}", flush=True)
        return None, 0
    led = Ledger(stage, allowed, extra)

    def beat():
        while True:
            time.sleep(60)
            led.beat()
            tot = dict_total()
            if tot is not None and tot >= LIMIT_USD - RESERVE_USD and not MONEY.is_set():
                print(f"money watchdog: all exp04 calls at ${tot:.2f}, limit ${LIMIT_USD - RESERVE_USD:.2f}; stopping work", flush=True)
                MONEY.set()
                STOP.set()
                led.beat(money_stop=True, live_total=tot)
                subprocess.run(["pkill", "-KILL", "-f", "unified_training|train_unified"], check=False)

    def stop_watch():
        time.sleep(allowed)
        print(f"watchdog: {allowed:.0f} s passed in {stage}, stopping child processes; the call returns", flush=True)
        STOP.set()
        led.beat(watchdog_fired=True)
        subprocess.run(["pkill", "-KILL", "-f", "unified_training|train_unified"], check=False)

    threading.Thread(target=beat, daemon=True).start()
    threading.Thread(target=stop_watch, daemon=True).start()
    return led, allowed


# ------------------------------------------------------------------------------------------- inputs

ARMS = {
    "B": dict(m=16, chunk=32, window=1, pace=1),
    "C": dict(m=64, chunk=32, window=1, pace=1),
}
KL_ROUNDS_PER_VERSION = 4
ROUND_KEYS = ("policy_version", "n_episodes", "pass_at_1", "pass_at_16", "pass_at_g", "mean_response_len", "generation_seconds",
              "verification_seconds", "n_truncated", "local_batch", "pass_num", "chunk_in_pass", "selected_indices", "n_prompt_rows",
              "prompt_seed")


def local_inputs():
    t0 = time.time()
    root = Path("/tmp/in")
    if root.exists():
        shutil.rmtree(root)
    (root / "nl_tower/unified_data/anchors").mkdir(parents=True)
    shutil.copytree(f"{SRC}/ckpt", root / "ckpt")
    shutil.copy(f"{SRC}/nl_tower/unified_data/nltw_m_train.json", root / "nl_tower/unified_data/nltw_m_train.json")
    shutil.copytree(f"{SRC}/nl_tower/unified_data/anchors/demos_tw1X_resp", root / "nl_tower/unified_data/anchors/demos_tw1X_resp")
    shutil.copytree(f"{SRC}/nl_tower/data", root / "nl_tower/data")
    print(f"inputs on local disk in {time.time() - t0:.0f} s", flush=True)
    return root


# ------------------------------------------------------------------------------------------- resume points

def batch_of(name):
    """gr00-b0000065-q000000065 -> 65"""
    return int(name.split("-b")[1].split("-")[0])


def copy_dir(src, dst):
    """Copies a directory file by file, with DONE last, so a partial copy never looks finished."""
    src, dst = Path(src), Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    last = []
    for f in sorted(src.iterdir()):
        if f.name == "DONE":
            last.append(f)
        elif f.is_dir():
            copy_dir(f, dst / f.name)
        else:
            shutil.copy2(f, dst / f.name)   # follows symlinks
    for f in last:
        shutil.copy2(f, dst / f.name)


def point_dirs(home):
    d = home / "resume"
    return sorted((p for p in d.glob("s*") if p.is_dir() and (p / "COMPLETE").exists()), key=lambda p: int(p.name[1:])) if d.is_dir() else []


def make_point(run, home, s, req, P, attempt, round_src, commit_fn=commit, keep=2):
    """Writes resume point s from the run directory: the (weights, optimizer) pair of update s, the latest published policy,
    every round listed in the request (new ones into this attempt's folder), the generator cursor, run-root files, hook state."""
    t0 = time.time()
    pt = home / "resume" / f"s{s:07d}"
    if (pt / "COMPLETE").exists():
        return None
    if pt.exists():
        shutil.rmtree(pt)
    names = list(req["rounds"])
    rdst = home / "resume" / "rounds" / f"a{attempt}"
    src_map = {}
    for nm in names:
        if nm not in round_src:
            copy_dir(run / "rounds" / nm, rdst / nm)
            round_src[nm] = str((rdst / nm).relative_to(home))
        src_map[nm] = round_src[nm]
    pub = (s // P["publish"]) * P["publish"]
    for v in sorted({s, pub} - {0}):
        copy_dir(run / "policies" / f"v{v:07d}", pt / "policies" / f"v{v:07d}")
    th = pt / "trainer_hf"
    th.mkdir(parents=True, exist_ok=True)
    shutil.copy2(run / "trainer_hf" / f"opt_{s:07d}.pt", th / f"opt_{s:07d}.pt")
    for f in (run / "trainer_hf").iterdir():
        if f.is_file() and not f.name.startswith((".", "opt_")) and f.name != "latest_step.txt" and f.stat().st_size < 50e6:
            shutil.copy2(f, th / f.name)
    (th / "latest_step.txt").write_text(str(s))
    last_batch = max(batch_of(n) for n in names)
    gp = run / "generator_progress"
    for tag in sorted(d for d in gp.iterdir() if d.is_dir()) if gp.is_dir() else []:
        out = pt / "generator_progress" / tag.name
        out.mkdir(parents=True, exist_ok=True)
        for f in tag.iterdir():
            if f.name == "cursor.json":
                c = json.loads(f.read_text())
                c["next_local_batch"] = last_batch + 1
                (out / "cursor.json").write_text(json.dumps(c))
            elif f.name.startswith("skip-b") and batch_of(f.name.replace("skip-", "x-")) <= last_batch:
                shutil.copy2(f, out / f.name)
    (pt / "root").mkdir(parents=True, exist_ok=True)
    for f in run.iterdir():
        if f.is_file() and not f.name.startswith(".") and f.name not in ("STOP_TRAINER", "STOP_GENERATOR", "GEN_HOLD") and f.stat().st_size < 50e6:
            shutil.copy2(f, pt / "root" / f.name)
    state = dict(req, rounds_src=src_map, step=s, pub=pub, attempt=attempt, last_batch=last_batch, copy_s=round(time.time() - t0, 1))
    (pt / "state.json").write_text(json.dumps(state))
    (pt / "COMPLETE").write_text(json.dumps(dict(at=time.time(), copy_s=state["copy_s"])))
    commit_fn()
    for old in point_dirs(home)[:-keep]:
        shutil.rmtree(old)
    commit_fn()
    print(f"resume point {s}: {len(names)} rounds, copied in {state['copy_s']} s", flush=True)
    return state


def restore(pt, run, home):
    """Rebuilds the run directory from a resume point; the trainer then resumes with the repository's own RESUME=1."""
    t0 = time.time()
    st = json.loads((pt / "state.json").read_text())
    if run.exists():
        shutil.rmtree(run)
    (run / "rounds").mkdir(parents=True)
    for nm, rel in st["rounds_src"].items():
        copy_dir(home / rel, run / "rounds" / nm)
    for d in (pt / "policies").iterdir():
        copy_dir(d, run / "policies" / d.name)
    copy_dir(pt / "trainer_hf", run / "trainer_hf")
    if (pt / "generator_progress").is_dir():
        copy_dir(pt / "generator_progress", run / "generator_progress")
    for f in (pt / "root").iterdir():
        shutil.copy2(f, run / f.name)
    (run / "exp04_resume_state.json").write_text(json.dumps(dict(step=st["step"], uses=st["uses"], rounds_at_last=st["rounds_at_last"],
                                                                 n_rounds=st["n_rounds"], newest_round=st["newest_round"])))
    if st["n_rounds"] > st["rounds_at_last"]:   # the first update will use the newest restored round; hold the generator until it has
        (run / "GEN_HOLD").write_text("")
    print(f"restored resume point {st['step']} ({len(st['rounds_src'])} rounds) in {time.time() - t0:.0f} s", flush=True)
    return st, dict(st["rounds_src"]), round(time.time() - t0, 1)


class Copier(threading.Thread):
    """Watches the trainer's resume requests and writes each resume point once its (weights, optimizer) pair is committed."""

    def __init__(self, run, home, P, attempt, round_src):
        super().__init__(daemon=True)
        self.run_dir, self.home, self.P, self.attempt, self.round_src = run, home, P, attempt, round_src
        self.halt = threading.Event()
        self.busy = threading.Lock()
        self.done = set()
        self.made = []

    def ready(self, s):
        th = self.run_dir / "trainer_hf"
        try:
            latest = int((th / "latest_step.txt").read_text().strip())
        except Exception:
            return False
        pub = (s // self.P["publish"]) * self.P["publish"]
        return (latest >= s and (th / f"opt_{s:07d}.pt").exists() and (self.run_dir / "policies" / f"v{s:07d}" / "DONE").exists()
                and (pub == 0 or (self.run_dir / "policies" / f"v{pub:07d}" / "DONE").exists()))

    def scan(self):
        rd = self.run_dir / "exp04_requests"
        for req in sorted(rd.glob("req_*.json")) if rd.is_dir() else []:
            if not req.stem.split("_")[1].isdigit():
                continue
            s = int(req.stem.split("_")[1])
            if s in self.done or not self.ready(s):
                continue
            with self.busy:
                try:
                    st = make_point(self.run_dir, self.home, s, json.loads(req.read_text()), self.P, self.attempt, self.round_src)
                    if st:
                        self.made.append(dict(step=s, copy_s=st["copy_s"]))
                except Exception as exc:
                    print(f"resume point {s} failed: {type(exc).__name__}: {exc}", flush=True)
                    self.made.append(dict(step=s, error=f"{type(exc).__name__}: {exc}"))
            self.done.add(s)

    def final_point(self, latest):
        """After the trainer stopped at its deadline: a resume point from the pair it saved there and the hook's latest state."""
        if not latest or (self.home / "resume" / f"s{latest:07d}" / "COMPLETE").exists():
            return None
        req = self.run_dir / "exp04_requests" / "req_latest.json"
        if not req.exists():
            return None
        r = json.loads(req.read_text())
        if r["step"] != latest or not self.ready(latest):
            return None
        with self.busy:
            st = make_point(self.run_dir, self.home, latest, r, self.P, self.attempt, self.round_src)
        if st:
            self.made.append(dict(step=latest, copy_s=st["copy_s"], kind="deadline"))
        return st

    def run(self):
        while not self.halt.is_set():
            self.scan()
            self.halt.wait(5)

    def stop(self):
        self.halt.set()
        with self.busy:     # lets a copy in flight finish
            pass


# ------------------------------------------------------------------------------------------- one training segment

def run_trainer(tag, spec, P, deadline, root, log_dir, run, snap_dir, attempt, resumed):
    run.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, RUN_DIR=str(run), DATA_DIR=str(root), CKPT_DIR=str(root / "ckpt"), NL_TOWER_WORKDIR=str(root / "nl_tower"),
               EXP01_LOG_DIR=str(log_dir), EXP01_LAG_INTERVAL=str(P["lag"]), EXP01_SNAPSHOTS=",".join(map(str, P["snapshots"])),
               EXP01_SNAPSHOT_DIR=str(snap_dir), PYTHON=sys.executable, GEN_STOP_GRACE="120", WANDB_MODE="disabled",
               EXP01_SEGMENT=str(attempt), EXP01_PACE_ROUNDS=str(spec["pace"]), EXP04_RESUME_INTERVAL=str(P["resume"]),
               UNIFIED_GEN_VERSION_MULTIPLE=str(P["publish"]), RESUME="1" if resumed else "0")
    if resumed:
        env.update(EXP04_RESUME_STATE=str(run / "exp04_resume_state.json"), UNIFIED_GEN_HOLD_FILE=str(run / "GEN_HOLD"))
    C = f"{REPO}/experiments/controlled/configs"
    cfg = [f"{C}/common.env", f"{C}/base.env", f"{C}/init/mixed-2.14B.env", f"{C}/mix/m{spec['m']}.env", f"{C}/recipe/unified.env",
           f"{C}/layout/colocated1.env"]
    over = [f"UNIFIED_TRAIN_ITERS={P['updates']}", f"UNIFIED_LR={LR}", "UNIFIED_EVAL_INTERVAL=0", "UNIFIED_EVAL_MILESTONE_INTERVAL=0",
            f"UNIFIED_DEADLINE_EPOCH={deadline:.0f}", f"UNIFIED_CHUNK={spec['chunk']}", f"UNIFIED_RECENCY_WINDOW={spec['window']}",
            f"UNIFIED_PUBLISH_INTERVAL={P['publish']}", f"UNIFIED_SAVE_INTERVAL={P['save']}", "UNIFIED_STRICT_POLICY_AGE=0",
            "UNIFIED_MAX_POLICY_AGE_STEPS=0", "UNIFIED_REFRESH_ROUNDS_EVERY_STEP=1", "UNIFIED_RESCAN_EVERY=1000000000",
            f"UNIFIED_SPLIT_SEED={SEED}", f"UNIFIED_GEN_SEED={SEED}", f"UNIFIED_PROMPT_SEED={SEED}"]
    log_dir.mkdir(parents=True, exist_ok=True)
    with open(log_dir / "launcher.log", "a") as f:
        f.write(f"# attempt {attempt} resumed={resumed} {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
        f.flush()
        rc = subprocess.run(["bash", f"{REPO}/scripts/train_unified.sh", *cfg, *over], env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    return rc


def copy_run_logs(run, log_dir, attempt):
    if (run / "logs").is_dir():
        shutil.copytree(run / "logs", log_dir / f"logs_a{attempt}", dirs_exist_ok=True)
    for name in ("launch.env", "launch-resolved.env"):
        if (run / name).exists():
            shutil.copy(run / name, log_dir / f"a{attempt}_{name}")


def round_manifests(run):
    out = []
    for d in sorted((run / "rounds").glob("g*"), key=lambda d: batch_of(d.name)) if (run / "rounds").is_dir() else []:
        try:
            m = json.loads((d / "manifest.json").read_text())
            out.append({"dir": d.name, **{k: m.get(k) for k in ROUND_KEYS}})
        except Exception as exc:
            out.append({"error": str(exc), "dir": d.name})
    return out


def logged_updates(log_dir, seg=None):
    p = log_dir / "updates.jsonl"
    out = {}
    if p.exists():
        for line in open(p):
            try:
                r = json.loads(line)
            except Exception:
                continue
            if seg is None or r.get("seg") == seg:
                out[r["u"]] = r
    return out


def smoke_stopper(run, home, log_dir, attempt, P, flag):
    """Smoke attempt 1: once update index stop_after_u is logged and the first resume point is COMPLETE, kill the trainer and
    generator, as a preemption would."""
    first = P["resume"]
    t0 = time.time()
    while not STOP.is_set() and time.time() - t0 < P["cap"]:
        ups = logged_updates(log_dir, seg=attempt)
        if P["stop_after_u"] in ups and (home / "resume" / f"s{first:07d}" / "COMPLETE").exists():
            flag["at"] = time.time()
            flag["last_u"] = max(ups)
            print("smoke: simulated preemption, killing trainer and generator", flush=True)
            subprocess.run(["pkill", "-KILL", "-f", "unified_training|train_unified"], check=False)
            return
        time.sleep(2)


# ------------------------------------------------------------------------------------------- post-training passes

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


def kl_pair(rdirs, p_old, p_new):
    """Exp03's successive-policy KL for one pair: token KL(pi_old || pi_new), full vocabulary, on response tokens of rdirs.
    Per row: [round, group, episode, tokens, kl_sum]."""
    import torch
    from unified_training.dataset import _episode_row
    from unified_training.episodes import load_round
    from unified_training.exp01_hooks import load_policy, row_kl_stats
    from unified_training.hf_trainer import _stack, group_rows_by_length

    device = torch.device("cuda")
    t1 = time.time()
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
    return dict(rounds=[Path(d).name for d in rdirs], rows=len(per_row), tokens=tok, kl_per_token=sum(x[4] for x in per_row) / max(tok, 1),
                per_row=per_row, seconds=round(time.time() - t1, 1))


def rounds_by_version(index, run, home):
    """Round directories of the final lineage, in generation order, grouped by the policy version that sampled them."""
    out = {}
    for nm in sorted(index, key=batch_of):
        d = run / "rounds" / nm
        if not (d / "DONE").exists():
            d = home / index[nm]
        try:
            v = int(json.loads((d / "manifest.json").read_text())["policy_version"])
        except Exception:
            continue
        out.setdefault(v, []).append(d)
    return out


def smoke_check(home, base, attempt_records):
    """Attempt 2's first update after the resume against attempt 1's same update. Tolerances are the pre-registered ones."""
    import numpy as np
    from safetensors.numpy import load_file

    s = MODES["smoke"]["resume"]
    log_dir = home / "log"
    u1, u2 = logged_updates(log_dir, seg=1), logged_updates(log_dir, seg=2)
    out = dict(resume_step=s, compared_update_index=s)
    if s not in u1 or s not in u2:
        out.update(PASS=False, reason="update missing in one attempt", seg1=sorted(u1), seg2=sorted(u2))
        return out
    a, b = u1[s], u2[s]
    # amendment 1: the RL rows are compared as a multiset (the recipe's without-replacement permutation is keyed by the stream's
    # refresh counter, which a restart does not restore, so only their order inside the batch can differ); fixed rows in order
    c1 = sorted(a["id"]) == sorted(b["id"]) and a.get("aid") == b.get("aid")
    out["C1_detail"] = dict(rl_same_order=a["id"] == b["id"], rl_same_multiset=sorted(a["id"]) == sorted(b["id"]), fixed_same_order=a.get("aid") == b.get("aid"),
                            tokens_1=a.get("tokens"), tokens_2=b.get("tokens"))
    c2 = abs(b["loss"] - a["loss"]) <= 0.005 * abs(a["loss"])
    c3 = abs(b["grad_norm"] - a["grad_norm"]) <= 0.01 * a["grad_norm"]
    w1 = load_file(str(home / "snapshots" / "a1" / f"v{s + 1:07d}" / "model.safetensors"))
    w2 = load_file(str(home / "snapshots" / "a2" / f"v{s + 1:07d}" / "model.safetensors"))
    w0 = load_file(str(home / "resume" / f"s{s:07d}" / "policies" / f"v{s:07d}" / "model.safetensors"))
    num = sum(float(np.sum((w2[k].astype(np.float64) - w1[k].astype(np.float64)) ** 2)) for k in w1)
    den = sum(float(np.sum((w1[k].astype(np.float64) - w0[k].astype(np.float64)) ** 2)) for k in w1)
    rel = (num ** 0.5) / max(den ** 0.5, 1e-30)
    c4 = rel <= 0.05
    out.update(C1_same_rows=c1, rl_rows=len(a["id"]), anchor_rows=len(a.get("aid", [])),
               C2_loss=dict(ok=c2, attempt1=a["loss"], attempt2=b["loss"], rel_diff=(b["loss"] - a["loss"]) / a["loss"]),
               C3_grad_norm=dict(ok=c3, attempt1=a["grad_norm"], attempt2=b["grad_norm"], rel_diff=(b["grad_norm"] - a["grad_norm"]) / a["grad_norm"]),
               C4_optimizer=dict(ok=c4, rel_update_diff=rel, update_norm=den ** 0.5, diff_norm=num ** 0.5),
               resume_round_ok=b.get("resume_round_ok"), resumed_at=b.get("resumed_at"))
    if s + 1 in u1 and s + 1 in u2:
        out["next_update_reported"] = dict(loss_1=u1[s + 1]["loss"], loss_2=u2[s + 1]["loss"], grad_1=u1[s + 1]["grad_norm"],
                                           grad_2=u2[s + 1]["grad_norm"], same_rows=u1[s + 1]["id"] == u2[s + 1]["id"])
    out["PASS"] = bool(c1 and c2 and c3 and c4)
    # timing for the projection
    a1 = next((r for r in attempt_records if r["attempt"] == 1), None)
    if a1:
        ups = [u1[k] for k in sorted(u1)]
        gaps = sorted(ups[i + 1]["t1"] - ups[i]["t1"] for i in range(len(ups) - 1))
        out["timing"] = dict(startup_s=ups[0]["t0"] - a1["start"] if ups else None, median_s_per_update=gaps[len(gaps) // 2] if gaps else None,
                             gaps=gaps)
    return out


# ------------------------------------------------------------------------------------------- one arm, any attempt

def run_arm(mode, name, launch_no, tag=None):
    P = MODES[mode]
    tag = tag or mode          # amendment 1: the corrected smoke runs in its own folder, exp04/smoke2
    base = Path(f"{ROOT_ON_VOL}/{tag}")
    home = base / "arms" / name
    vol.reload()
    home.mkdir(parents=True, exist_ok=True)
    if (home / "done.json").exists():
        print(f"{mode} {name}: already done", flush=True)
        return dict(arm=name, skipped="done")
    att_dir = home / "attempts"
    att_dir.mkdir(exist_ok=True)
    prior = sorted((json.loads(p.read_text()) for p in att_dir.glob("a*.json")), key=lambda r: r["attempt"])
    attempt = len(prior) + 1
    cause = "first" if attempt == 1 else ("modal_restart" if any(r["launch_no"] == launch_no for r in prior) else "controller_relaunch")
    arec = dict(attempt=attempt, launch_no=launch_no, cause=cause, start=time.time())
    if attempt > MAX_ATTEMPTS:
        arec["refused"] = "too many attempts"
        (att_dir / f"a{attempt}.json").write_text(json.dumps(arec))
        (home / "done.json").write_text(json.dumps(dict(arm=name, refused="too many attempts")))
        (base / f"done_{name}.json").write_text(json.dumps(dict(arm=name, refused="too many attempts")))
        commit()
        return dict(arm=name, refused="too many attempts")
    # another attempt that wrote a lease recently may still be alive; wait for it to go stale
    t_wait = time.time()
    while time.time() - t_wait < LEASE_STALE_S + 60:
        vol.reload()
        lease = json.loads((home / "lease.json").read_text()) if (home / "lease.json").exists() else None
        if not lease or lease["attempt"] == attempt or time.time() - lease["t"] > LEASE_STALE_S:
            break
        time.sleep(15)
    arec["lease_wait_s"] = round(time.time() - t_wait, 1)
    (att_dir / f"a{attempt}.json").write_text(json.dumps(arec))
    close_dead_attempts(f"{tag}_{name}_a", attempt)
    led, allowed = guarded(f"{tag}_{name}_a{attempt}", P["cap"], P["min_start"],
                           dict(mode=mode, tag=tag, arm=name, attempt=attempt, launch_no=launch_no, cause=cause))
    if led is None:
        arec["refused"] = "money"
        (att_dir / f"a{attempt}.json").write_text(json.dumps(arec))
        (home / "done.json").write_text(json.dumps(dict(arm=name, refused="money")))
        (base / f"done_{name}.json").write_text(json.dumps(dict(arm=name, refused="money")))
        commit()
        return dict(arm=name, refused="money")
    phase = {"p": "start"}

    def lease_and_progress():
        while phase["p"] != "end":
            (home / "lease.json").write_text(json.dumps(dict(attempt=attempt, t=time.time())))
            ups = logged_updates(home / "log", seg=attempt) if phase["p"] == "train" else {}
            (home / "progress.json").write_text(json.dumps(dict(attempt=attempt, phase=phase["p"], last_u=max(ups) if ups else None,
                                                                t=time.time(), elapsed_s=round(time.time() - led.t0))))
            time.sleep(30)

    threading.Thread(target=lease_and_progress, daemon=True).start()

    def release():
        """A call that returns marks its lease stale at once, so a relaunch does not wait for it."""
        phase["p"] = "end"
        time.sleep(0.5)
        (home / "lease.json").write_text(json.dumps(dict(attempt=attempt, t=0, released=time.time())))
    subprocess.run("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv", shell=True, check=False)
    root = local_inputs()
    log_dir = home / "log"
    log_dir.mkdir(parents=True, exist_ok=True)
    run = Path(f"/tmp/runs/{name}")
    snap_dir = home / "snapshots" / (f"a{attempt}" if mode == "smoke" else name)
    res = dict(arm=name, mode=mode, attempt=attempt, cause=cause)

    if not (home / "train_done.json").exists():
        pts = point_dirs(home)
        resumed, round_src = None, {}
        if pts:
            st, round_src, restore_s = restore(pts[-1], run, home)
            resumed = st["step"]
            arec.update(resume_from=resumed, restore_s=restore_s)
        else:
            if run.exists():
                shutil.rmtree(run)
            arec.update(resume_from=0)
        (att_dir / f"a{attempt}.json").write_text(json.dumps(arec))
        led.beat(resume_from=arec["resume_from"])
        copier = Copier(run, home, P, attempt, round_src)
        copier.start()
        flag = {}
        if mode == "smoke" and attempt == 1:
            threading.Thread(target=smoke_stopper, args=(run, home, log_dir, attempt, P, flag), daemon=True).start()
        phase["p"] = "train"
        deadline = led.t0 + allowed - P["save_reserve"] - P["post_reserve"]
        rc = run_trainer(name, ARMS[name], P, deadline, root, log_dir, run, snap_dir, attempt, resumed is not None)
        phase["p"] = "after_train"
        copier.scan()
        try:
            latest = int((run / "trainer_hf" / "latest_step.txt").read_text().strip())
        except Exception:
            latest = None
        if not flag and latest != P["updates"] and not MONEY.is_set():
            try:
                copier.final_point(latest)
            except Exception as exc:
                print(f"deadline resume point failed: {type(exc).__name__}: {exc}", flush=True)
        copier.stop()
        copy_run_logs(run, log_dir, attempt)
        manis = round_manifests(run)
        with open(log_dir / f"rounds_a{attempt}.jsonl", "w") as f:
            for m in manis:
                f.write(json.dumps(m) + "\n")
        arec.update(rc=rc, latest_step=latest, points_made=copier.made, end_train=time.time())
        res.update(rc=rc, latest_step=latest, points_made=copier.made)
        if flag:
            arec["simulated_preemption"] = flag
            (att_dir / f"a{attempt}.json").write_text(json.dumps(arec))
            release()
            led.beat(closed=True, simulated_preemption=True)
            print(json.dumps(res), flush=True)
            return dict(res, simulated_preemption=True)
        if latest != P["updates"] and not MONEY.is_set():
            # stopped at its own deadline, or failed: no done marker; the controller relaunches it from the newest resume point
            arec["unfinished"] = dict(deadline_reached=time.time() >= deadline - 5, watchdog=STOP.is_set())
            (att_dir / f"a{attempt}.json").write_text(json.dumps(arec))
            release()
            led.beat(closed=True, unfinished=True)
            print(json.dumps(res), flush=True)
            return dict(res, unfinished=True)
        out_of_money = MONEY.is_set() and latest != P["updates"]
        # final lineage: every round this run sees goes to the volume, and its manifests become the arm's rounds.jsonl
        rdst = home / "resume" / "rounds" / f"a{attempt}"
        for m in manis:
            nm = m["dir"]
            if nm not in round_src and (run / "rounds" / nm / "DONE").exists():
                copy_dir(run / "rounds" / nm, rdst / nm)
                round_src[nm] = str((rdst / nm).relative_to(home))
        (home / "rounds_index.json").write_text(json.dumps(round_src))
        shutil.copy(log_dir / f"rounds_a{attempt}.jsonl", log_dir / "rounds.jsonl")
        ups = logged_updates(log_dir)
        td = dict(arm=name, attempt=attempt, latest_step=latest, updates_logged=len(ups), out_of_money=out_of_money, at=time.time())
        (home / "train_done.json").write_text(json.dumps(td))
        (att_dir / f"a{attempt}.json").write_text(json.dumps(arec))
        commit()
        res["train_done"] = td

    # held-out loss per row and successive-policy KL; each output is skipped if a previous attempt wrote it
    phase["p"] = "post"
    index = json.loads((home / "rounds_index.json").read_text())
    out = base / "heldout"
    out.mkdir(parents=True, exist_ok=True)
    if mode == "smoke":
        targets = [(f"{name}_init", root / "ckpt" / INIT), (f"smoke_{name}_8", snap_dir / "v0000008")]
        paths = {0: root / "ckpt" / INIT, 4: home / "snapshots" / "a1" / "v0000004"}
        pairs = [(0, 4)]
    else:
        targets = [(f"{name}_init", root / "ckpt" / INIT)] + [(f"s{SEED}_{name}_{u}", snap_dir / f"v{u:07d}") for u in P["snapshots"]]
        paths = {0: root / "ckpt" / INIT, **{u: snap_dir / f"v{u:07d}" for u in P["snapshots"]}}
        pairs = [(0, 64), (64, 128)]
    done_h = []
    for label, ckpt in targets:
        if STOP.is_set():
            break
        if (out / f"{label}.json").exists():
            done_h.append(label)
            continue
        if not (Path(ckpt) / "model.safetensors").exists():
            print("held-out: no weights for", label, ckpt, flush=True)
            continue
        t1 = time.time()
        r = heldout_rows(ckpt, root)
        r.update(label=label, ckpt=str(ckpt), seconds=round(time.time() - t1, 1))
        (out / f"{label}.json").write_text(json.dumps(r))
        commit()
        done_h.append(label)
        print(f"held-out {label}: {r['seconds']} s", flush=True)
    res["heldout_done"] = done_h
    by_version = rounds_by_version(index, run, home)
    res["rounds_per_version"] = {str(k): len(v) for k, v in sorted(by_version.items())}
    kl_dir = home / "succ_kl"
    kl_dir.mkdir(parents=True, exist_ok=True)
    kl = []
    for a, b in pairs:
        if STOP.is_set():
            break
        target = kl_dir / f"kl_{a}_{b}.json"
        if target.exists():
            kl.append(dict(pair=[a, b], existed=True))
            continue
        rdirs = by_version.get(a, [])[:KL_ROUNDS_PER_VERSION]
        if len(rdirs) < KL_ROUNDS_PER_VERSION or not (Path(paths[a]) / "model.safetensors").exists() or not (Path(paths[b]) / "model.safetensors").exists():
            kl.append(dict(pair=[a, b], missing=True, rounds=[d.name for d in rdirs]))
            continue
        rec = kl_pair(rdirs, paths[a], paths[b])
        rec["pair"] = [a, b]
        target.write_text(json.dumps(rec))
        commit()
        kl.append({k: rec[k] for k in ("pair", "rows", "tokens", "kl_per_token", "seconds")})
        print("successive KL", rec["pair"], rec["rows"], "rows", f"{rec['kl_per_token']:.6f}", rec["seconds"], "s", flush=True)
    res["successive_kl"] = kl
    if mode == "smoke":
        recs = sorted((json.loads(p.read_text()) for p in att_dir.glob("a*.json")), key=lambda r: r["attempt"])
        try:
            chk = smoke_check(home, base, recs)
        except Exception as exc:
            chk = dict(PASS=False, reason=f"{type(exc).__name__}: {exc}")
        chk["attempts"] = recs
        (base / "smoke_check.json").write_text(json.dumps(chk, default=str))
        res["smoke_PASS"] = chk.get("PASS")
    complete = STOP.is_set() is False and all(not x.get("missing") for x in kl) and len(done_h) == len(targets)
    res.update(total_wall_s=time.time() - led.t0, post_complete=complete)
    if STOP.is_set() and not MONEY.is_set():
        # out of this call's time during the passes: no done marker, a relaunch does only what is missing
        arec["unfinished"] = dict(post=True)
        (att_dir / f"a{attempt}.json").write_text(json.dumps(arec))
        release()
        led.beat(closed=True, unfinished=True)
        return dict(res, unfinished=True)
    if not complete:
        print("post-training passes incomplete (missing inputs or out of money); done marker written", flush=True)
    (home / "done.json").write_text(json.dumps(res))
    (base / f"done_{name}.json").write_text(json.dumps(res))
    arec["end"] = time.time()
    (att_dir / f"a{attempt}.json").write_text(json.dumps(arec))
    if mode == "full":   # the optimizer states are no longer needed; snapshots, rounds and logs stay
        for p in point_dirs(home):
            shutil.rmtree(p)
    release()
    led.beat(closed=True)
    print(json.dumps(res), flush=True)
    return res


@app.function(image=image, gpu=GPU, cpu=(4.0, 4.0), memory=(32768, 32768), timeout=MODES["smoke"]["timeout"],
              volumes={VOL: vol, SRC: src_vol}, scaledown_window=2, retries=0)
def arm_smoke(name: str, launch_no: int = 0, tag: str = "smoke"):
    return run_arm("smoke", name, launch_no, tag)


@app.function(image=image, gpu=GPU, cpu=(4.0, 4.0), memory=(32768, 32768), timeout=MODES["full"]["timeout"],
              volumes={VOL: vol, SRC: src_vol}, scaledown_window=2, retries=0)
def arm_full(name: str, launch_no: int = 0):
    return run_arm("full", name, launch_no)
