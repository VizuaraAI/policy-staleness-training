"""Topic 10 Exp03, evaluation after arm C's preemption (decision_rule_amendment_1.json). One A100-40GB call:

    1. held-out loss per row for arm C at init, 64, 128, 160 (same code and rows as exp03_modal.heldout_rows)
    2. 4 new rounds sampled from arm C's pi_64 and 4 from arm B's pi_64 with the repository's own generator (gen_service),
       arm B's launch.env, generator and prompt seed 7777, starting at the local batch of arm B's first round at version 64
    3. successive-policy KL for arm C, pairs (0, 64) on arm B's version-0 rounds and (64, 128) on the new C rounds,
       and the check pair (64, 128) for arm B on the new B rounds

Same image as exp03_modal.py (same lock and patches). Records go to volume irb10-exp02 under exp03/. No token, key or secret
is used anywhere in this file. No os._exit: the call ends by returning.
"""
import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

import modal

APP = "irb10-exp03-eval"
app = modal.App(APP)
vol = modal.Volume.from_name("irb10-exp02")
src_vol = modal.Volume.from_name("irb10-exp01").read_only()
VOL, SRC = "/vol", "/src"
R = f"{VOL}/exp03"
HERE = Path(__file__).resolve().parent
REPO = "/opt/repo"
REPO_SHA = "5b3eaa0f3ce39f695beb5d27a0bb0f92368b3118"
INIT = "controlled/mixed-2.14B"
SEED = 7777
GPU_RATE, CPU_RATE, MEM_RATE = 0.000583, 0.0000131, 0.00000222
RATE = GPU_RATE + 4 * CPU_RATE + 32 * MEM_RATE
HARD_USD, CAP_S = 1.20, 1500
ENVS = {"PYTHONUNBUFFERED": "1", "HF_HUB_DISABLE_TELEMETRY": "1", "DO_NOT_TRACK": "1", "VLLM_NO_USAGE_STATS": "1",
        "TOKENIZERS_PARALLELISM": "false", "PYTHONPATH": f"{REPO}/src", "HF_HUB_OFFLINE": "1"}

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

STOP = threading.Event()


class Ledger:
    def __init__(self, allowed):
        self.t0 = time.time()
        self.rec = dict(stage="evalC", gpu="A100-40GB", cpu=4, mem_gib=32, start=self.t0, seconds=0.0, usd_est=0.0, allowed_s=allowed, closed=False)
        os.makedirs(f"{R}/costlog", exist_ok=True)
        self.path = f"{R}/costlog/evalC_{int(self.t0)}.json"
        self.lock = threading.Lock()
        self.beat()

    def beat(self, closed=False):
        with self.lock:
            s = time.time() - self.t0
            self.rec.update(seconds=round(s, 1), usd_est=round(s * RATE, 4), closed=closed or self.rec["closed"])
            with open(self.path, "w") as f:
                json.dump(self.rec, f)
            try:
                vol.commit()
            except Exception as exc:
                print("ledger commit failed:", type(exc).__name__, flush=True)


def local_inputs():
    root = Path("/tmp/in")
    (root / "nl_tower/unified_data/anchors").mkdir(parents=True)
    shutil.copytree(f"{SRC}/ckpt", root / "ckpt")
    shutil.copy(f"{SRC}/nl_tower/unified_data/nltw_m_train.json", root / "nl_tower/unified_data/nltw_m_train.json")
    shutil.copytree(f"{SRC}/nl_tower/unified_data/anchors/demos_tw1X_resp", root / "nl_tower/unified_data/anchors/demos_tw1X_resp")
    shutil.copytree(f"{SRC}/nl_tower/data", root / "nl_tower/data")
    return root


def heldout_rows(ckpt, root, n_rows=256):
    """Identical to exp03_modal.heldout_rows."""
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
    """Same as exp03_modal.successive_kl for one pair: token KL(pi_old || pi_new), full vocabulary, on rows of rdirs."""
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


def regen(tag, policy_dir, start_batch, launch_env, n_batches=4):
    """Samples n_batches rounds from one policy with the repository's generator, starting at start_batch of the seed-7777 prompt order."""
    run = Path(f"/tmp/regen/{tag}")
    pol = run / "policies" / "v0000064"
    shutil.copytree(policy_dir, pol)
    if not (pol / "DONE").exists():
        (pol / "DONE").touch()
    prog = run / "generator_progress" / "r00"
    prog.mkdir(parents=True)
    for b in range(start_batch):  # marks earlier batches as committed, so the cursor starts at start_batch
        (prog / f"skip-b{b:07d}-q{b:09d}.json").write_text("{}")
    (run / "logs").mkdir(parents=True)
    cmd = (f"set -a; source {launch_env}; set +a; export RUN_DIR={run} UNIFIED_RUN_DIR={run} UNIFIED_GEN_TAG=r00 UNIFIED_GEN_RANK=0 "
           f"UNIFIED_GEN_WORLD=1 UNIFIED_MAX_BATCHES={n_batches} UNIFIED_GEN_SEED={SEED} UNIFIED_PROMPT_SEED={SEED} CUDA_VISIBLE_DEVICES=0 "
           f"VLLM_CACHE_ROOT=/tmp/vllm-{tag} TRITON_CACHE_DIR=/tmp/triton-{tag} VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_SKIP_P2P_CHECK=1 "
           f"OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; exec python -m unified_training.gen_service")
    with open(run / "logs" / "generator.log", "w") as f:
        rc = subprocess.run(["bash", "-c", cmd], stdout=f, stderr=subprocess.STDOUT, timeout=900).returncode
    dirs = []
    for d in (run / "rounds").glob("g*") if (run / "rounds").is_dir() else []:
        if (d / "manifest.json").exists():
            m = json.loads((d / "manifest.json").read_text())
            dirs.append((int(m.get("local_batch", 0)), d, m))
    dirs.sort(key=lambda x: x[0])
    return rc, run, [d for _, d, _ in dirs], [{k: m.get(k) for k in ("policy_version", "local_batch", "pass_num", "chunk_in_pass", "n_episodes", "pass_at_1",
                                                                   "mean_response_len", "prompt_seed", "selected_indices")} for _, _, m in dirs]


@app.function(image=image, gpu="A100-40GB", cpu=(4.0, 4.0), memory=(32768, 32768), timeout=CAP_S + 240,
              volumes={VOL: vol, SRC: src_vol}, scaledown_window=2, retries=0)
def evaluate():
    vol.reload()
    marker = Path(f"{R}/eval_started")
    if marker.exists():
        Path(f"{R}/eval_done.json").write_text(json.dumps(dict(restart_refused=True)))
        vol.commit()
        return dict(skipped="already started once")
    marker.write_text(str(time.time()))
    allowed = min(CAP_S, HARD_USD / RATE)
    led = Ledger(allowed)

    def beat():
        while True:
            time.sleep(60)
            led.beat()

    def stop_watch():
        time.sleep(allowed)
        print("watchdog: time cap reached; stopping child processes", flush=True)
        STOP.set()
        subprocess.run(["pkill", "-KILL", "-f", "gen_service"], check=False)

    threading.Thread(target=beat, daemon=True).start()
    threading.Thread(target=stop_watch, daemon=True).start()
    res = dict(started=time.time())
    root = local_inputs()
    csnap = Path(f"{R}/arms/C/snapshots/C")
    bsnap = Path(f"{R}/arms/B/snapshots/B")

    # 1. held-out for arm C
    out = Path(f"{R}/heldout")
    out.mkdir(parents=True, exist_ok=True)
    done = []
    for label, ckpt in [("C_init", root / "ckpt" / INIT)] + [(f"s{SEED}_C_{u}", csnap / f"v{u:07d}") for u in (64, 128, 160)]:
        if STOP.is_set():
            break
        if not (ckpt / "model.safetensors").exists():
            print("no weights for", label, flush=True)
            continue
        t1 = time.time()
        r = heldout_rows(ckpt, root)
        r.update(label=label, ckpt=str(ckpt), seconds=round(time.time() - t1, 1))
        (out / f"{label}.json").write_text(json.dumps(r))
        vol.commit()
        done.append(label)
    res["heldout_done"] = done

    # 2. new rounds from pi_64 of C and of B
    brounds = [json.loads(x) for x in open(f"{R}/arms/B/log/rounds.jsonl") if "policy_version" in x]
    brounds = sorted((x for x in brounds if x.get("policy_version") is not None), key=lambda x: x["local_batch"])
    start = min(x["local_batch"] for x in brounds if x["policy_version"] == 64)
    res["start_batch"] = start
    launch_env = f"{R}/arms/B/log/launch.env"
    regen_out = {}
    for tag, sdir in (("C", csnap / "v0000064"), ("B", bsnap / "v0000064")):
        if STOP.is_set():
            break
        rc, run, rdirs, manis = regen(tag, sdir, start, launch_env)
        keep = Path(f"{R}/arms/{tag}/regen64")
        keep.mkdir(parents=True, exist_ok=True)
        for d in rdirs:
            shutil.copytree(d, keep / "rounds" / d.name, dirs_exist_ok=True)
        shutil.copy(run / "logs" / "generator.log", keep / "generator.log")
        (keep / "manifests.json").write_text(json.dumps(manis))
        vol.commit()
        regen_out[tag] = dict(rc=rc, rounds=len(rdirs), dirs=rdirs)
        print("regen", tag, rc, len(rdirs), flush=True)
    res["regen"] = {k: dict(rc=v["rc"], rounds=v["rounds"]) for k, v in regen_out.items()}

    # 3. KL pairs
    b0 = sorted((Path(f"{R}/arms/B/succ_kl/rounds")).glob("g*"))
    b0 = [d for d in b0 if json.loads((d / "manifest.json").read_text()).get("policy_version") == 0][:4]
    jobs = [("C", "succ_kl", 0, 64, b0, root / "ckpt" / INIT, csnap / "v0000064")]
    if "C" in regen_out and regen_out["C"]["dirs"]:
        jobs.append(("C", "succ_kl", 64, 128, regen_out["C"]["dirs"][:4], csnap / "v0000064", csnap / "v0000128"))
    if "B" in regen_out and regen_out["B"]["dirs"]:
        jobs.append(("B", "succ_kl_regen", 64, 128, regen_out["B"]["dirs"][:4], bsnap / "v0000064", bsnap / "v0000128"))
    kl = []
    for arm, sub, a, b, rdirs, p_old, p_new in jobs:
        if STOP.is_set() or not rdirs:
            continue
        rec = kl_pair(rdirs, p_old, p_new)
        rec["pair"] = [a, b]
        d = Path(f"{R}/arms/{arm}/{sub}")
        d.mkdir(parents=True, exist_ok=True)
        (d / f"kl_{a}_{b}.json").write_text(json.dumps(rec))
        vol.commit()
        kl.append(dict(arm=arm, sub=sub, pair=[a, b], rows=rec["rows"], seconds=rec["seconds"]))
    res["kl"] = kl
    res["wall_s"] = time.time() - led.t0
    Path(f"{R}/eval_done.json").write_text(json.dumps(res))
    led.beat(closed=True)
    print(json.dumps(res), flush=True)
    return res
