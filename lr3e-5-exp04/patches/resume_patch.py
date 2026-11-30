"""exp04: two opt-in generator settings for resumable runs. Unset, gen_service.py behaves as upstream.

UNIFIED_GEN_VERSION_MULTIPLE=M (M > 1): newest_policy() ignores policies whose update is not a multiple of M. The trainer saves
    resumable (weights, optimizer) pairs every 32 updates, and each pair carries the DONE marker generators look for; with M=64
    the generator still sees a new policy only every 64 updates, as in Exp03.
UNIFIED_GEN_HOLD_FILE=path: before each batch, the generator waits while that file exists (at most 600 s, or until a stop). After a
    resume the trainer hook removes it once the first update has taken its rows, so the generator's first new round cannot
    replace the restored round that update must use.

Fails the image build unless every anchor is found exactly once. EXP04_REPO overrides the repository path for local tests.
"""
import os
import pathlib

ROOT = pathlib.Path(os.environ.get("EXP04_REPO", "/opt/repo")) / "src" / "unified_training"
p = ROOT / "gen_service.py"
s = p.read_text()
assert "_EXP04_VER_MULT" not in s, "resume patch already applied"

a1 = 'POLICIES = RUN_DIR / "policies"\n'
assert s.count(a1) == 1, "POLICIES line not found exactly once"
s = s.replace(a1, a1 + '_EXP04_VER_MULT = int(os.environ.get("UNIFIED_GEN_VERSION_MULTIPLE", "0") or 0)\n'
                       '_EXP04_HOLD = os.environ.get("UNIFIED_GEN_HOLD_FILE", "")\n')

a2 = "        ver = int(digits) if digits else 0\n"
assert s.count(a2) == 1, "newest_policy version line not found exactly once"
s = s.replace(a2, a2 + "        if _EXP04_VER_MULT > 1 and ver % _EXP04_VER_MULT:\n            continue\n")

a3 = "    new_dir, new_ver = newest_policy()\n"
assert s.count(a3) == 1, "loop newest_policy call not found exactly once"
s = s.replace(a3, "    if _EXP04_HOLD:\n"
                  "        _exp04_t = time.monotonic()\n"
                  "        while os.path.exists(_EXP04_HOLD) and not STOP_FILE.exists() and time.monotonic() - _exp04_t < 600:\n"
                  "            time.sleep(0.5)\n" + a3)

for need in ("\nimport os\n", "\nimport time\n"):
    assert need in s or s.startswith(need.lstrip("\n")), f"gen_service.py does not import {need.strip()}"
p.write_text(s)
print("gen_service.py: UNIFIED_GEN_VERSION_MULTIPLE and UNIFIED_GEN_HOLD_FILE added")
