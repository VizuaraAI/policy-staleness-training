"""Topic 10 Exp01 on Modal. Launched through ctl.py, which passes the profile on every command.

    make_lock   CPU: resolve the repository's pins into a hashed lock
    data        CPU: pinned weights and data from public Hugging Face repos, checks against the repository's checksums, anchor round, CPU tests
    arm         A100: one arm of the trainer
    probe       A100: gradient and KL probe from arm B's saved policies
    evaluate    A100: pass@k and held-out midtraining loss from the saved weights
    smoke       A100: short versions of the above, for mechanics and timing

No token, key or secret is used anywhere in this file.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import modal

APP = "irb10-exp01"
app = modal.App(APP)
vol = modal.Volume.from_name("irb10-exp01", create_if_missing=True)
VOL = "/vol"
HERE = Path(__file__).resolve().parent
REPO = "/opt/repo"
REPO_SHA = "5b3eaa0f3ce39f695beb5d27a0bb0f92368b3118"
MODEL_REV = "be76db59fd8725d24fbe572439489b67e7a0aac4"
MIXES_REV = "0c89580fde6c22167a03a96fc6a773388fc0bb98"
ENVDS_REV = "47a58bdfa679fcd0003e91b90cf6e078abeb5fda"
WEIGHTS_SHA256 = "a5e71279a92dc4bcc3d0ab2a0c446a873293fee08398c416383d32f977e73382"
INIT = "controlled/mixed-2.14B"

GPU_RATE, CPU_RATE, MEM_RATE = 0.000583, 0.0000131, 0.00000222
HARD_USD, GPU_SECONDS_MAX = 14.54, 5.0 * 3600
EVAL_GPU_MEM = "0.6"
ENVS = {"PYTHONUNBUFFERED": "1", "HF_HUB_DISABLE_TELEMETRY": "1", "DO_NOT_TRACK": "1", "VLLM_NO_USAGE_STATS": "1",
        "TOKENIZERS_PARALLELISM": "false", "PYTHONPATH": f"{REPO}/src"}

lock_image = modal.Image.debian_slim(python_version="3.12").pip_install("uv==0.9.5")


def _train_image():
    img = modal.Image.debian_slim(python_version="3.12").apt_install("git", "procps", "gcc", "g++")
    lock = HERE / "requirements.lock.txt"
    if lock.exists():
        img = img.add_local_file(lock, "/opt/requirements.lock.txt", copy=True).run_commands(
            "python -m pip install --no-deps --require-hashes -r /opt/requirements.lock.txt")
    return (img.add_local_file(HERE / "patches" / "exp01.patch", "/opt/exp01.patch", copy=True)
            .add_local_file(HERE / "patches" / "exp01_hooks.py", "/opt/exp01_hooks.py", copy=True)
            .run_commands(
                f"git init -q {REPO}",
                f"git -C {REPO} fetch -q --depth 1 https://github.com/yudasong/unified-training.git {REPO_SHA}",
                f"git -C {REPO} checkout -q FETCH_HEAD",
                f"test $(git -C {REPO} rev-parse HEAD) = {REPO_SHA}",
                f"git -C {REPO} apply /opt/exp01.patch",
                f"cp /opt/exp01_hooks.py {REPO}/src/unified_training/exp01_hooks.py")
            .env(ENVS))


image = _train_image()


# ------------------------------------------------------------------------------------------- cost guard

STOP = threading.Event()     # set by the watchdog; the stage ends by returning, never by a crash Modal could restart


class Ledger:
    def __init__(self, stage, gpu, cpu, mem):
        self.t0 = time.time()
        self.rec = dict(stage=stage, gpu=gpu, cpu=cpu, mem_gib=mem, start=self.t0, seconds=0.0, usd_est=0.0)
        self.rate = (GPU_RATE if gpu else 0.0) + cpu * CPU_RATE + mem * MEM_RATE
        os.makedirs(f"{VOL}/costlog", exist_ok=True)
        self.path = f"{VOL}/costlog/{stage}_{int(self.t0)}.json"
        self.beat()

    def beat(self):
        s = time.time() - self.t0
        self.rec.update(seconds=round(s, 1), usd_est=round(s * self.rate, 4))
        with open(self.path, "w") as f:
            json.dump(self.rec, f)
        vol.commit()


def spent():
    usd, gpu_s = 0.0, 0.0
    d = Path(f"{VOL}/costlog")
    for p in d.glob("*.json") if d.is_dir() else []:
        r = json.loads(p.read_text())
        usd += r["usd_est"]
        gpu_s += r["seconds"] if r["gpu"] else 0.0
    return usd, gpu_s


def guarded(stage, gpu, cpu, mem, cap_s):
    """Refuses to start past the stop, and shortens the stage to what the stop leaves. Returns (ledger, seconds allowed)."""
    vol.reload()
    usd, gpu_s = spent()
    rate = (GPU_RATE if gpu else 0.0) + cpu * CPU_RATE + mem * MEM_RATE
    room = (HARD_USD - 0.30 - usd) / rate      # 0.30 kept for billing rounding and the closing CPU work
    if gpu:
        room = min(room, GPU_SECONDS_MAX - gpu_s)
    allowed = min(cap_s, room)
    print(f"guard: {stage}: spent ${usd:.2f}, GPU {gpu_s / 3600:.2f} h, allowed {allowed:.0f} s of cap {cap_s} s", flush=True)
    if allowed < 60:
        print(f"guard: refusing {stage}: spent ${usd:.2f}, GPU {gpu_s / 3600:.2f} h", flush=True)
        return None, 0
    led = Ledger(stage, gpu, cpu, mem)

    def beat():
        while True:
            time.sleep(60)
            led.beat()

    def stop_watch():
        time.sleep(allowed)
        print(f"watchdog: {allowed:.0f} s passed in {stage}, stopping child processes; the stage returns", flush=True)
        STOP.set()
        led.beat()
        subprocess.run(["pkill", "-KILL", "-f", "unified_training|nl_tower.evaluate|train_unified"], check=False)

    threading.Thread(target=beat, daemon=True).start()
    threading.Thread(target=stop_watch, daemon=True).start()
    return led, allowed


def sh(cmd, timeout=None, env=None, check=True, log=None):
    print("+", cmd if isinstance(cmd, str) else " ".join(cmd), flush=True)
    return subprocess.run(cmd, shell=isinstance(cmd, str), timeout=timeout, env=env, check=check,
                          stdout=log, stderr=subprocess.STDOUT if log else None)


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------- lock

@app.function(image=lock_image, cpu=2.0, memory=4096, timeout=900, volumes={VOL: vol}, scaledown_window=2, retries=0)
def make_lock(pyproject: str, overrides: str) -> str:
    led, _ = guarded("lock", "", 2, 4, 600)
    if led is None:
        return dict(refused=True)
    d = Path("/tmp/l")
    d.mkdir()
    (d / "pyproject.toml").write_text(pyproject)
    (d / "overrides.txt").write_text(overrides)
    r = subprocess.run(["uv", "pip", "compile", str(d / "pyproject.toml"), "--extra", "generator", "--extra", "controlled", "--extra", "test",
                        "--override", str(d / "overrides.txt"), "--python-version", "3.12", "--python-platform", "x86_64-manylinux_2_28",
                        "--generate-hashes", "--exclude-newer", "2026-10-30T00:00:00Z", "--no-header", "--no-annotate", "--no-emit-index-url", "-q"],
                       capture_output=True, text=True, cwd=d)
    led.beat()
    if r.returncode:
        raise RuntimeError(r.stderr[-4000:])
    return r.stdout


# ------------------------------------------------------------------------------------------- data

@app.function(image=image, cpu=(4.0, 4.0), memory=(16384, 16384), timeout=3000, volumes={VOL: vol}, scaledown_window=2, retries=0)
def data():
    led, _ = guarded("data", "", 4, 16, 2700)
    if led is None:
        return dict(refused=True)
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    out = {}
    nlt = Path(f"{VOL}/nl_tower")
    ud = nlt / "unified_data"
    ud.mkdir(parents=True, exist_ok=True)
    arts = json.loads(Path(f"{REPO}/src/nl_tower/artifacts.json").read_text())["groups"]
    rec = {a["path"]: a for g in arts.values() for a in g}

    # weights
    ck = Path(f"{VOL}/ckpt")
    for f in ("config.json", "generation_config.json", "merges.txt", "model.safetensors", "provenance.json", "special_tokens_map.json",
              "tokenizer.json", "tokenizer_config.json", "vocab.json"):
        hf_hub_download("sfanm/unified-training", f"{INIT}/{f}", revision=MODEL_REV, token=False, local_dir=ck)
    out["weights_sha256_ok"] = sha256(ck / INIT / "model.safetensors") == WEIGHTS_SHA256
    assert out["weights_sha256_ok"]
    vol.commit()

    # Base prompts
    p = hf_hub_download("sfanm/nltower-rl-mixes", "base/nltw_m_train.json", repo_type="dataset", revision=MIXES_REV, token=False, local_dir="/tmp/hf")
    shutil.copyfile(p, ud / "nltw_m_train.json")
    out["train_md5_ok"] = md5(ud / "nltw_m_train.json") == rec["unified_data/nltw_m_train.json"]["md5"]
    assert out["train_md5_ok"]

    # Base test: rebuilt from the parquet; the md5 against the recorded file is reported, the qids must match
    p = hf_hub_download("sfanm/nltower-env", "tests/nltw_m.parquet", repo_type="dataset", revision=ENVDS_REV, token=False, local_dir="/tmp/hf")
    t = pq.read_table(p)
    out["test_columns"] = t.column_names
    out["test_schema"] = str(t.schema)[:800]
    rows = t.to_pylist()
    tdir = nlt / "data" / "nltw_m" / "corpus_tw1"
    tdir.mkdir(parents=True, exist_ok=True)
    meta = rows[0].get("metadata")
    out["test_meta_type"] = type(meta).__name__
    with open(tdir / "test.jsonl", "w") as f:
        for r in rows:
            if isinstance(r.get("metadata"), str):
                r["metadata"] = json.loads(r["metadata"])
            f.write(json.dumps(r) + "\n")
    rc = rec["data/nltw_m/corpus_tw1/test.jsonl"]
    out["test_md5_ok"] = md5(tdir / "test.jsonl") == rc["md5"]
    out["test_first_qids_ok"] = [r.get("qid") for r in rows[:5]] == rc["first_qids"]
    out["test_rows"] = len(rows)
    vol.commit()
    led.beat()

    # Demonstration rows -> demos JSONL -> anchor round, compared with the recorded checksums
    jsonl = ud / "demos_tw1X.jsonl"
    p = hf_hub_download("sfanm/nltower-rl-mixes", "demos/demo_nltw_m_tw1X.parquet", repo_type="dataset", revision=MIXES_REV, token=False, local_dir="/tmp/hf")
    pf = pq.ParquetFile(p)
    out["demo_schema"] = str(pf.schema_arrow)[:800]
    n = 0
    tmp = "/tmp/demos.jsonl"
    with open(tmp, "w") as f:
        for batch in pf.iter_batches(batch_size=20000, columns=["prompt", "response"]):
            for pr, re in zip(batch.column(0).to_pylist(), batch.column(1).to_pylist()):
                text = pr if isinstance(pr, str) else pr[0]["content"]
                f.write(json.dumps({"prompt": text, "response": re}) + "\n")
                n += 1
    out["demo_rows"] = n
    rd = rec["unified_data/demos_tw1X.jsonl"]
    out["demos_md5_ok"] = md5(tmp) == rd["md5"]
    print(json.dumps(out, indent=1), flush=True)
    assert out["demos_md5_ok"], "demos differ from the recorded file"
    led.beat()
    anchor_tmp = "/tmp/demos_tw1X_resp"
    env = dict(os.environ, ANCHOR_JSONL=tmp, ANCHOR_OUT=anchor_tmp, ANCHOR_TOKENIZER=str(ck / INIT), ANCHOR_MASK="response",
               ANCHOR_MAX_PROMPT="640", ANCHOR_MAX_RESPONSE="1280", ANCHOR_WEIGHT="1.0")
    sh([sys.executable, "-m", "unified_training.tools.build_pair_anchor"], env=env)
    rx = rec["unified_data/anchors/demos_tw1X_resp/index.npy"]
    out["anchor_index_md5_ok"] = md5(f"{anchor_tmp}/index.npy") == rx["md5"]
    assert out["anchor_index_md5_ok"]
    target = ud / "anchors" / "demos_tw1X_resp"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(anchor_tmp, target, dirs_exist_ok=True)
    led.beat()

    # the repository's own CPU tests of the patched files
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/unified_training/test_consumed_policy_age.py",
                        "tests/unified_training/test_strict_policy_age.py", "tests/unified_training/test_hf_trainer.py",
                        "tests/unified_training/test_freshness_batch.py"],
                       cwd=REPO, capture_output=True, text=True, env=dict(os.environ))
    out["pytest_tail"] = r.stdout[-800:]
    out["pytest_rc"] = r.returncode
    Path(f"{VOL}/data_check.json").write_text(json.dumps(out, indent=1))
    led.beat()
    print(json.dumps(out, indent=1), flush=True)
    return out


# ------------------------------------------------------------------------------------------- one arm

ARMS = {
    "A": dict(m=16, publish=1, strict=True, label="fresh"),
    "B": dict(m=16, publish=64, strict=False, label="stale_m16", chunk=32, window=1, pace=1),
    "C": dict(m=64, publish=64, strict=False, label="stale_m64", chunk=32, window=1, pace=1),
}


def local_inputs():
    """Copies inputs from the volume to the container's disk, so that nothing holds the volume open during a run."""
    t0 = time.time()
    root = Path("/tmp/in")
    if not root.exists():
        (root / "nl_tower/unified_data/anchors").mkdir(parents=True)
        shutil.copytree(f"{VOL}/ckpt", root / "ckpt")
        shutil.copy(f"{VOL}/nl_tower/unified_data/nltw_m_train.json", root / "nl_tower/unified_data/nltw_m_train.json")
        shutil.copytree(f"{VOL}/nl_tower/unified_data/anchors/demos_tw1X_resp", root / "nl_tower/unified_data/anchors/demos_tw1X_resp")
        shutil.copytree(f"{VOL}/nl_tower/data", root / "nl_tower/data")
    print(f"inputs on local disk in {time.time() - t0:.0f} s", flush=True)
    return root


def save_resume(run, target):
    """Copies the newest complete (policy, optimizer) pair and what a restart needs to the volume."""
    step = int((run / "trainer_hf" / "latest_step.txt").read_text().strip())
    tmp = Path(str(target) + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    (tmp / "policies").mkdir(parents=True)
    (tmp / "trainer_hf").mkdir()
    shutil.copytree(run / "policies" / f"v{step:07d}", tmp / "policies" / f"v{step:07d}")
    shutil.copy(run / "trainer_hf" / f"opt_{step:07d}.pt", tmp / "trainer_hf")
    shutil.copy(run / "trainer_hf" / "latest_step.txt", tmp / "trainer_hf")
    if (run / "launch-mix-state.json").exists():
        shutil.copy(run / "launch-mix-state.json", tmp)
    if Path(target).exists():
        shutil.rmtree(target)
    tmp.rename(target)
    vol.commit()
    return step


def run_trainer(tag, spec, updates, publish, deadline, lag_interval, snapshots, root, log_dir, resume=None, seg=0):
    run = Path(f"/tmp/runs/{tag}")
    run.parent.mkdir(parents=True, exist_ok=True)
    if resume and Path(resume).is_dir():
        shutil.copytree(resume, run, dirs_exist_ok=True)
    env = dict(os.environ, RUN_DIR=str(run), DATA_DIR=str(root), CKPT_DIR=str(root / "ckpt"), NL_TOWER_WORKDIR=str(root / "nl_tower"),
               EXP01_LOG_DIR=str(log_dir), EXP01_LAG_INTERVAL=str(lag_interval), EXP01_SNAPSHOTS=",".join(map(str, snapshots)),
               EXP01_SNAPSHOT_DIR=str(log_dir.parent / "snapshots" / tag), PYTHON=sys.executable, GEN_STOP_GRACE="120",
               WANDB_MODE="disabled", EXP01_SEGMENT=str(seg))
    if resume and Path(resume).is_dir():
        env["RESUME"] = "1"
    C = f"{REPO}/experiments/controlled/configs"
    cfg = [f"{C}/common.env", f"{C}/base.env", f"{C}/init/mixed-2.14B.env", f"{C}/mix/m{spec['m']}.env", f"{C}/recipe/unified.env",
           f"{C}/seed/s1234.env", f"{C}/layout/colocated1.env"]
    over = [f"UNIFIED_TRAIN_ITERS={updates}", "UNIFIED_EVAL_INTERVAL=0", "UNIFIED_EVAL_MILESTONE_INTERVAL=0", f"UNIFIED_DEADLINE_EPOCH={deadline:.0f}"]
    if spec["strict"]:
        over += [f"UNIFIED_PUBLISH_INTERVAL={publish}"]
    else:
        env["EXP01_PACE_ROUNDS"] = str(spec.get("pace", 4))
        over += [f"UNIFIED_CHUNK={spec.get('chunk', 8)}", f"UNIFIED_RECENCY_WINDOW={spec.get('window', 4)}", f"UNIFIED_PUBLISH_INTERVAL={publish}", f"UNIFIED_SAVE_INTERVAL={publish}", "UNIFIED_STRICT_POLICY_AGE=0", "UNIFIED_MAX_POLICY_AGE_STEPS=0",
                 "UNIFIED_REFRESH_ROUNDS_EVERY_STEP=1", "UNIFIED_RESCAN_EVERY=1000000000"]
    log_dir.mkdir(parents=True, exist_ok=True)
    with open(log_dir / "launcher.log", "a") as f:
        rc = subprocess.run(["bash", f"{REPO}/scripts/train_unified.sh", *cfg, *over], env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    if (run / "logs").is_dir():
        shutil.copytree(run / "logs", log_dir / f"logs_seg{seg}", dirs_exist_ok=True)
    if (run / "launch.env").exists():
        shutil.copy(run / "launch.env", log_dir / "launch.env")
    # one line per generator round: version, pass rates, timing
    with open(log_dir / "rounds.jsonl", "a") as f:
        for d in sorted((run / "rounds").glob("g*")):
            try:
                m = json.loads((d / "manifest.json").read_text())
                f.write(json.dumps({"seg": seg, **{k: m.get(k) for k in ("policy_version", "n_episodes", "pass_at_1", "pass_at_16", "pass_at_g", "mean_response_len",
                                                          "generation_seconds", "verification_seconds", "n_truncated", "local_batch")}}) + "\n")
            except Exception as exc:
                f.write(json.dumps({"error": str(exc), "dir": d.name}) + "\n")
    return rc


def _sync_loop(run, target, stop):
    """Commits logs every five minutes, and copies each new resumable pair so a preemption loses little."""
    last, t = None, time.time()
    while not stop.wait(15):
        try:
            f = run / "trainer_hf" / "latest_step.txt"
            if f.exists() and f.read_text() != last:
                last = f.read_text()
                print("resume state at step", save_resume(run, target), flush=True)
                t = time.time()
            elif time.time() - t > 300:
                vol.commit()
                t = time.time()
        except Exception as exc:
            print("sync loop:", type(exc).__name__, exc, flush=True)


def snapshot_steps(arm, updates):
    half = updates // 2
    pts = [half, updates]
    if arm == "A":
        return [128, updates] if updates > 128 else [updates]
    if arm == "B":
        return sorted({p - k for p in pts for k in (0, 1, 4, 16, 64) if p - k > 0})
    return pts


@app.function(image=image, gpu="A100-40GB", cpu=(4.0, 4.0), memory=(32768, 32768), timeout=7500, volumes={VOL: vol}, scaledown_window=2, retries=0)
def arm(name: str, updates: int = 300, cap_s: int = 6600):
    """Modal restarts this with the same input after a preemption; it then continues from the newest saved pair."""
    home = Path(f"{VOL}/arms/{name}")
    vol.reload()
    if (home / "done.json").exists():
        print(f"arm {name} is finished", flush=True)
        return dict(arm=name, skipped="finished")
    led, allowed = guarded(f"arm{name}", "A100-40GB", 4, 32, cap_s)
    if led is None:
        return dict(refused=True)
    home.mkdir(parents=True, exist_ok=True)
    seg = len(list(home.glob("started_*")))
    (home / f"started_{seg}").write_text(str(time.time()))
    vol.commit()
    sh("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv", check=False)
    root = local_inputs()
    log_dir = home / "log"
    t_start = time.time()
    deadline = t_start + allowed - 180      # time left to save, copy and commit
    stop = threading.Event()
    resume = home / "resume"
    threading.Thread(target=_sync_loop, args=(Path(f"/tmp/runs/{name}"), resume, stop), daemon=True).start()
    rc = run_trainer(name, ARMS[name], updates, ARMS[name]["publish"], deadline, 16, snapshot_steps(name, updates), root, log_dir, resume=resume, seg=seg)
    stop.set()
    seen = {json.loads(x)["u"] for x in open(log_dir / "updates.jsonl")} if (log_dir / "updates.jsonl").exists() else set()
    res = dict(arm=name, rc=rc, updates_done=len(seen), segments=seg + 1, wall_s=time.time() - t_start)
    (home / "done.json").write_text(json.dumps(res))
    vol.commit()
    led.beat()
    print(json.dumps(res), flush=True)
    return res


# ------------------------------------------------------------------------------------------- probe

def generate_rounds(plan, snap_root, root, work, gen_log_copy=None):
    """plan: list of (point, k, label, n_rounds, weights dir). Runs the repository's generator; each plan entry gets a new version number."""
    work = Path(work)
    (work / "policies").mkdir(parents=True, exist_ok=True)
    (work / "logs").mkdir(exist_ok=True)
    first = plan[0]
    os.symlink(first["dir"], work / "policies" / f"v{1:07d}")
    C = f"{REPO}/experiments/controlled/configs"
    script = (f"set -a; export NL_TOWER_WORKDIR={root}/nl_tower DATA_DIR={root}; source {C}/common.env; source {C}/base.env; source {C}/layout/colocated1.env; set +a; "
              f"export UNIFIED_RUN_DIR={work} UNIFIED_CHUNK=32 UNIFIED_GEN_RANK=0 UNIFIED_GEN_WORLD=1 UNIFIED_GEN_TAG=r00 UNIFIED_GPU_MEM_UTIL=0.6 "
              f"VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_SKIP_P2P_CHECK=1 VLLM_CACHE_ROOT=/tmp/vc TRITON_CACHE_DIR=/tmp/tc OMP_NUM_THREADS=4; "
              f"exec {sys.executable} -m unified_training.gen_service")
    logf = open(work / "logs" / "gen.log", "a")
    proc = subprocess.Popen(["bash", "-c", script], stdout=logf, stderr=subprocess.STDOUT)
    table = {}
    try:
        for i, entry in enumerate(plan):
            ver = i + 1
            if i:
                os.symlink(entry["dir"], work / "policies" / f"v{ver:07d}")
            table[ver] = {k: entry[k] for k in ("point", "k", "label", "n_rounds")}
            while True:
                if proc.poll() is not None:
                    raise RuntimeError(f"generator exited {proc.returncode}")
                have = 0
                for d in (work / "rounds").glob("g*") if (work / "rounds").is_dir() else []:
                    if (d / "DONE").exists():
                        if json.loads((d / "manifest.json").read_text()).get("policy_version") == ver:
                            have += 1
                # the generator starts its next round at once, before the next version appears, so that in-flight round counts;
                # the last entry waits for all its rounds
                need = entry["n_rounds"] if (i == len(plan) - 1 or entry["n_rounds"] < 2) else entry["n_rounds"] - 1
                if have >= need:
                    break
                time.sleep(1)
            print(f"probe gen: version {ver} {table[ver]} done at {time.strftime('%H:%M:%S')}", flush=True)
    finally:
        (work / "STOP_GENERATOR").touch()
        try:
            proc.wait(timeout=120)
        except subprocess.TimeoutExpired:
            proc.kill()
        logf.close()
        if gen_log_copy:
            shutil.copy(work / "logs" / "gen.log", gen_log_copy)
            vol.commit()
    return table


def compute_probe(point, entries, table, work, snap_root, root, out_path, n_anchor_batches):
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM
    from unified_training.dataset import _episode_row
    from unified_training.episodes import load_round
    from unified_training.exp01_hooks import load_policy, row_kl_stats
    from unified_training.hf_trainer import _stack, group_rows_by_length, weighted_ce_sums

    device = torch.device("cuda")
    model = AutoModelForCausalLM.from_pretrained(str(snap_root / f"v{point:07d}"), torch_dtype=torch.float32, attn_implementation="sdpa").to(device)
    model.train()
    params = list(model.parameters())

    def flat():
        return torch.cat([p.grad.view(-1) for p in params]).detach()

    def rows_of(rnd, ids, rl=True):
        rows = []
        for e in ids:
            r = dict(_episode_row([rnd], (0, int(e)), seq_length=2048, pad_token_id=50256))
            r["sampling_filter"] = torch.tensor(rl)
            rows.append(r)
        return rows

    def grad_of(rows, gen=None):
        model.zero_grad(set_to_none=True)
        tokens, stats = 0.0, []
        for micro in group_rows_by_length(rows, 8):
            b = _stack(micro, device, trim=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=b["tokens"]).logits
            num, den = weighted_ce_sums(logits, b["labels"], b["loss_mask"], b.get("denom_mask"), norm="response_tokens", top_k=-1, top_p=1.0,
                                        temperature=1.0, sampling_filter=b["sampling_filter"], logprob_chunk_size=64)
            cur = logits.detach()
            num.backward()
            tokens += float(den)
            if gen is not None:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    gl = gen(input_ids=b["tokens"]).logits
                n, kl, q = row_kl_stats(cur, gl, b["labels"], b["denom_mask"])
                for r, nn, k, qq in zip(micro, n, kl, q):
                    stats.append([int(r["source_group_id"]), int(nn), k, qq])
                del gl
            del logits, cur
        return flat(), tokens, stats

    # rounds by plan entry
    by_ver = {}
    for d in sorted((Path(work) / "rounds").glob("g*")):
        if (d / "DONE").exists():
            v = json.loads((d / "manifest.json").read_text()).get("policy_version")
            by_ver.setdefault(v, []).append(d)

    anchor = load_round(f"{root}/nl_tower/unified_data/anchors/demos_tw1X_resp")
    rng = np.random.default_rng(20261106)
    anchor_ids = rng.permutation(len(anchor.index))[-(128 * max(n_anchor_batches, 1)):]

    means, per_batch, result = {}, [], dict(point=point, sets={}, shares=[])
    t0 = time.time()
    for entry in entries:
        ver = entry["ver"]
        label, k = entry["label"], entry["k"]
        gen = load_policy(entry["dir"], device) if k > 0 else None
        acc, count = None, 0
        for bi, d in enumerate(by_ver.get(ver, [])[: entry["n_rounds"]]):
            if STOP.is_set():
                break
            rnd = load_round(d)
            rows = rows_of(rnd, range(len(rnd.index)))
            rewards = rnd.index["reward"].astype(float)
            g, tokens, stats = grad_of(rows, gen)
            gn = g / max(tokens, 1.0)
            acc = gn.clone() if acc is None else acc + gn
            count += 1
            batch = dict(point=point, k=k, label=label, batch=bi, rows=len(rows), tokens=tokens, grad_norm=float(gn.norm()), pass_rate=float(rewards.mean()), row=stats)
            if label == "fresh_A" and bi < n_anchor_batches:
                # same denominators as one pooled update: fixed-data gradient for 16, 32, 64, 128 rows on top of this RL batch
                ids = anchor_ids[bi * 128 : (bi + 1) * 128]
                arows = rows_of(anchor, ids, rl=False)
                g_rl_sum = g
                ta, sum_a, prev = 0.0, None, 0
                for m in (16, 32, 64, 128):
                    ga, tm, _ = grad_of(arows[prev:m])
                    sum_a = ga if sum_a is None else sum_a + ga
                    ta += tm
                    prev = m
                    mix = g_rl_sum + sum_a
                    result["shares"].append(dict(batch=bi, m=m, rl_tokens=tokens, fixed_tokens=ta, token_share=ta / (ta + tokens),
                                                 rl_sum_norm=float(g_rl_sum.norm()), fixed_sum_norm=float(sum_a.norm()),
                                                 cos_fixed_rl=float(torch.nn.functional.cosine_similarity(sum_a, g_rl_sum, dim=0)),
                                                 projection_share=float((sum_a * mix).sum() / (mix * mix).sum())))
                    del mix
            per_batch.append(batch)
        if acc is not None:
            means[label] = acc / max(count, 1)
        del gen
        torch.cuda.empty_cache()
        print(f"probe grad: {point} {label} batches {count} at {time.time() - t0:.0f} s", flush=True)
        Path(out_path).write_text(json.dumps(dict(result, batches=per_batch, partial=True)))
        vol.commit()

    cos = torch.nn.functional.cosine_similarity
    result["noise_floor"] = float(cos(means["fresh_A"], means["fresh_B"], dim=0)) if "fresh_A" in means and "fresh_B" in means else None
    for label, m in means.items():
        result["sets"][label] = dict(
            norm=float(m.norm()),
            cos_A=float(cos(m, means["fresh_A"], dim=0)) if "fresh_A" in means else None,
            cos_B=float(cos(m, means["fresh_B"], dim=0)) if "fresh_B" in means else None,
        )
    result["seconds"] = time.time() - t0
    Path(out_path).write_text(json.dumps(dict(result, batches=per_batch, partial=False)))
    vol.commit()
    del model, means
    torch.cuda.empty_cache()


def make_plan(points, snap_root_for, n_fresh, n_stale, ks=(1, 4, 16, 64)):
    plan = []
    for pt in points:
        root = snap_root_for(pt)
        plan.append(dict(point=pt, k=0, label="fresh_A", n_rounds=n_fresh, dir=str(root / f"v{pt:07d}")))
        for k in ks:
            if (root / f"v{pt - k:07d}").is_dir():
                plan.append(dict(point=pt, k=k, label=f"k{k}", n_rounds=n_stale, dir=str(root / f"v{pt - k:07d}")))
        plan.append(dict(point=pt, k=0, label="fresh_B", n_rounds=n_fresh, dir=str(root / f"v{pt:07d}")))
    for i, e in enumerate(plan):
        e["ver"] = i + 1
    return plan


@app.function(image=image, gpu="A100-40GB", cpu=(4.0, 4.0), memory=(32768, 32768), timeout=3600, volumes={VOL: vol}, scaledown_window=2, retries=0)
def probe(points: str = "128,192", n_fresh: int = 8, n_stale: int = 8, cap_s: int = 3000):
    """One point at a time, so that a finished point survives a preemption and a restart does not repeat it."""
    vol.reload()
    home = Path(f"{VOL}/probe")
    if (home / "done.json").exists():
        print("probe finished", flush=True)
        return dict(skipped="finished")
    led, allowed = guarded("probe", "A100-40GB", 4, 32, cap_s)
    if led is None:
        return dict(refused=True)
    home.mkdir(parents=True, exist_ok=True)
    (home / f"started_{int(time.time())}").write_text("")
    vol.commit()
    sh("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv", check=False)
    root = local_inputs()
    snap = Path("/tmp/snap/B")
    if not snap.exists():
        shutil.copytree(f"{VOL}/arms/B/snapshots/B", snap)
    t0 = time.time()
    timing = {}
    for pt in [int(x) for x in points.split(",")]:
        if STOP.is_set():
            break
        out = home / f"point_{pt}.json"
        if out.exists() and not json.loads(out.read_text()).get("partial", True):
            print("point", pt, "already finished", flush=True)
            continue
        plan = make_plan([pt], lambda p: snap, n_fresh, n_stale, ks=(1, 4, 16, 64, 128))
        (home / f"plan_{pt}.json").write_text(json.dumps(plan, indent=1))
        t1 = time.time()
        try:
            table = generate_rounds(plan, snap, root, f"/tmp/probe_run_{pt}", gen_log_copy=str(home / f"gen_{pt}.log"))
        except RuntimeError as exc:
            print("probe generation stopped:", exc, flush=True)
            led.beat()
            return dict(stopped=str(exc), timing=timing)
        t2 = time.time()
        led.beat()
        compute_probe(pt, plan, table, f"/tmp/probe_run_{pt}", snap, root, str(out), n_anchor_batches=n_fresh)
        timing[pt] = dict(gen_s=t2 - t1, grad_s=time.time() - t2)
        print(pt, timing[pt], flush=True)
        led.beat()
    (home / "done.json").write_text(json.dumps(dict(total_seconds=time.time() - t0, timing=timing, points=points, n_fresh=n_fresh, n_stale=n_stale, stopped_by_watchdog=STOP.is_set())))
    vol.commit()
    led.beat()
    return timing


# ------------------------------------------------------------------------------------------- evaluation

def heldout_loss(ckpt, root, n_rows=256):
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM
    from unified_training.dataset import _episode_row
    from unified_training.episodes import load_round
    from unified_training.hf_trainer import _stack, group_rows_by_length, weighted_ce_sums

    device = torch.device("cuda")
    anchor = load_round(f"{root}/nl_tower/unified_data/anchors/demos_tw1X_resp")
    # the trainer's first-pass order is this permutation (tools/build_midtrain_holdout.py); a run of 300 updates draws at most 19,200 from its start
    perm = np.random.default_rng((1235, 0)).permutation(len(anchor.index))
    ids = perm[-n_rows:]
    rows = []
    for e in ids:
        r = dict(_episode_row([anchor], (0, int(e)), seq_length=2048, pad_token_id=50256))
        r["sampling_filter"] = torch.tensor(False)
        rows.append(r)
    model = AutoModelForCausalLM.from_pretrained(str(ckpt), torch_dtype=torch.float32, attn_implementation="sdpa").to(device).eval()
    num_t, den_t = 0.0, 0.0
    with torch.no_grad():
        for micro in group_rows_by_length(rows, 8):
            b = _stack(micro, device, trim=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=b["tokens"]).logits
            n, d = weighted_ce_sums(logits, b["labels"], b["loss_mask"], b.get("denom_mask"), norm="response_tokens", top_k=-1, top_p=1.0,
                                    temperature=1.0, sampling_filter=b["sampling_filter"], logprob_chunk_size=64)
            num_t += float(n)
            den_t += float(d)
    del model
    torch.cuda.empty_cache()
    return dict(nats_per_token=num_t / max(den_t, 1.0), tokens=den_t, rows=len(rows), first_row=int(ids[0]))


@app.function(image=image, gpu="A100-40GB", cpu=(4.0, 4.0), memory=(32768, 32768), timeout=2000, volumes={VOL: vol}, scaledown_window=2, retries=0)
def evaluate(targets: str = "B:192,C:192,B:128,C:128", n: int = 32, n_questions: int = 256, cap_s: int = 900):
    """targets: arm:update pairs. Held-out loss first, since it is cheap."""
    targets = [(x.split(":")[0], int(x.split(":")[1])) for x in targets.split(",")]

    def weights(a, u):
        for c in (f"{VOL}/arms/{a}/snapshots/{a}/v{u:07d}", f"{VOL}/arms/{a}/resume/policies/v{u:07d}"):
            if Path(c).is_dir():
                return c
        raise FileNotFoundError(f"{a} {u}")

    led, allowed = guarded("eval", "A100-40GB", 4, 32, cap_s)
    if led is None:
        return dict(refused=True)
    root = local_inputs()
    test = Path("/tmp/test_head.jsonl")
    with open(f"{root}/nl_tower/data/nltw_m/corpus_tw1/test.jsonl") as src, open(test, "w") as dst:
        for i, line in enumerate(src):
            if i >= n_questions:
                break
            dst.write(line)
    outdir = Path(f"{VOL}/eval")
    outdir.mkdir(exist_ok=True)
    loss_path = outdir / "heldout.json"
    losses = json.loads(loss_path.read_text()) if loss_path.exists() else {}
    if "init" not in losses:
        losses["init"] = heldout_loss(root / "ckpt" / INIT, root)
    for a, u in targets:
        key = f"{a}_{u}"
        if key not in losses:
            losses[key] = heldout_loss(weights(a, u), root)
        loss_path.write_text(json.dumps(losses, indent=1))
    vol.commit()
    led.beat()
    t0 = time.time()
    for a, u in targets:
        out = outdir / f"{a}_{u}.json"
        if out.exists():
            continue
        if STOP.is_set():
            break
        local = Path(f"/tmp/snap_eval/{a}_{u}")
        shutil.copytree(weights(a, u), local)
        env = dict(os.environ, VLLM_CACHE_ROOT="/tmp/vc", TRITON_CACHE_DIR="/tmp/tc", VLLM_SKIP_P2P_CHECK="1", VLLM_USE_FLASHINFER_SAMPLER="0")
        r = subprocess.run([sys.executable, "-m", "nl_tower.evaluate", "--spec", "nltw_m", "--model", str(local), "--test", str(test), "--out", str(out),
                            "--n", str(n), "--max-tokens", "1280", "--gpu-mem", EVAL_GPU_MEM], env=env, capture_output=True, text=True)
        print(f"eval {a} {u} rc {r.returncode} at {time.time() - t0:.0f} s", flush=True)
        if r.returncode:
            print(r.stdout[-1500:], r.stderr[-1500:], flush=True)
        vol.commit()
        led.beat()
    return dict(seconds=time.time() - t0)


# ------------------------------------------------------------------------------------------- smoke

@app.function(image=image, gpu="A100-40GB", cpu=(4.0, 4.0), memory=(32768, 32768), timeout=1500, volumes={VOL: vol}, scaledown_window=2, retries=0)
def smoke(cap_s: int = 1000, part: str = "all", source: str = ""):
    """Short mechanics test: stale config with a short cycle, then strict, then a small probe, then a small evaluation. Timing is the point."""
    led, allowed = guarded(f"smoke_{part}", "A100-40GB", 4, 32, cap_s)
    if led is None:
        return dict(refused=True)
    root = local_inputs()
    sm = Path(f"{VOL}/smoke/{int(time.time())}")
    sm.mkdir(parents=True)
    timing = {}
    deadline = time.time() + allowed - 150

    def step(name, fn):
        t0 = time.time()
        try:
            r = fn()
        except Exception as exc:
            r = f"failed: {type(exc).__name__}: {exc}"
        timing[name] = dict(seconds=round(time.time() - t0, 1), result=r)
        (sm / "timing.json").write_text(json.dumps(timing, indent=1, default=str))
        vol.commit()
        led.beat()
        print(name, json.dumps(timing[name], default=str), flush=True)

    sh("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv", check=False)
    src = Path(f"{VOL}/smoke/{source}") if source else sm
    spec_b = dict(ARMS["C"])
    if part in ("all", "stale"):
        step("stale", lambda: run_trainer("smokeB", spec_b, 14, 4, min(deadline, time.time() + 420), 4, [4, 8, 12, 13, 14], root, sm / "stale"))
    if part in ("all", "strict"):
        step("strict", lambda: run_trainer("smokeA", ARMS["A"], 8, 1, min(deadline, time.time() + 300), 4, [8], root, sm / "strict"))
    if part == "fast":
        def resume_test():
            t = dict(ARMS["B"])
            rc1 = run_trainer("rt1", t, 5, 4, min(deadline, time.time() + 240), 4, [5], root, sm / "resume_test", seg=0)
            step_saved = save_resume(Path("/tmp/runs/rt1"), sm / "resume_state")
            rc2 = run_trainer("rt2", t, 7, 4, min(deadline, time.time() + 240), 4, [7], root, sm / "resume_test", resume=sm / "resume_state", seg=1)
            return dict(rc1=rc1, step_saved=step_saved, rc2=rc2, updates=[(json.loads(x)["seg"], json.loads(x)["u"], sorted(set(json.loads(x)["v"]))) for x in open(sm / "resume_test" / "updates.jsonl")])
        step("resume_test", resume_test)
    if part in ("all", "fast", "probe"):
        def small_probe():
            snap = Path("/tmp/smoke_snap")
            shutil.copytree(src / "snapshots" / "smokeB", snap)
            plan = make_plan([8], lambda p: snap, 2, 1, ks=(4,))
            print(plan, flush=True)
            t0 = time.time()
            table = generate_rounds(plan, snap, root, "/tmp/smoke_probe", gen_log_copy=str(sm / "probe_gen.log"))
            g = time.time() - t0
            compute_probe(8, plan, table, "/tmp/smoke_probe", snap, root, str(sm / "probe.json"), n_anchor_batches=1)
            return dict(gen_s=g, total_s=time.time() - t0, rounds=sum(e["n_rounds"] for e in plan))
        step("probe", small_probe)
    if part in ("all", "fast", "eval"):
        def small_eval():
            snap = src / "snapshots" / "smokeA" / "v0000008"
            h = heldout_loss(snap, root, n_rows=32)
            test = Path("/tmp/test_head.jsonl")
            with open(f"{root}/nl_tower/data/nltw_m/corpus_tw1/test.jsonl") as src_f, open(test, "w") as dst:
                for i, line in enumerate(src_f):
                    if i >= 16:
                        break
                    dst.write(line)
            local = Path("/tmp/snap_smoke")
            shutil.copytree(snap, local)
            env = dict(os.environ, VLLM_CACHE_ROOT="/tmp/vc", TRITON_CACHE_DIR="/tmp/tc", VLLM_SKIP_P2P_CHECK="1", VLLM_USE_FLASHINFER_SAMPLER="0")
            t0 = time.time()
            sh("nvidia-smi --query-gpu=memory.used,memory.total --format=csv", check=False)
            r = subprocess.run([sys.executable, "-m", "nl_tower.evaluate", "--spec", "nltw_m", "--model", str(local), "--test", str(test), "--out", str(sm / "eval.json"),
                                "--n", "16", "--max-tokens", "1280", "--gpu-mem", EVAL_GPU_MEM], env=env, capture_output=True, text=True)
            (sm / "eval_stderr.txt").write_text(r.stdout[-6000:] + "\n=====\n" + r.stderr[-12000:])
            return dict(heldout_rows=h["rows"], eval_rc=r.returncode, eval_s=time.time() - t0)
        step("eval", small_eval)
    led.beat()
    return timing
