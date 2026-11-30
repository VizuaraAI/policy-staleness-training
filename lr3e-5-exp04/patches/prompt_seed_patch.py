"""exp03: let UNIFIED_PROMPT_SEED change the generator's prompt order, and record the chosen prompts in each round's manifest.

Upstream, select_prompt_shard shuffles each pass with default_rng(pass_num), so every seed sees the same prompts in the same
order. With UNIFIED_PROMPT_SEED=s (s > 0) the shuffle becomes default_rng((s, pass_num)); unset or 0 keeps upstream exactly.
Fails the image build unless every anchor is found exactly once.
"""
import pathlib

ROOT = pathlib.Path("/opt/repo/src/unified_training")

p = ROOT / "rollout_common.py"
s = p.read_text()
old_imp = "import math\n"
assert s.count(old_imp) == 1, "import math not found exactly once"
s = s.replace(old_imp, "import math\nimport os\n")
old = ("    perm = np.random.default_rng(pass_num).permutation(n_prompts)\n"
       "    return pass_num, [int(i) for i in perm[start : start + limit]]\n")
assert s.count(old) == 1, "select_prompt_shard shuffle not found exactly once"
new = ("    _prompt_seed = int(os.environ.get(\"UNIFIED_PROMPT_SEED\", \"0\") or 0)\n"
       "    perm = np.random.default_rng((_prompt_seed, pass_num) if _prompt_seed > 0 else pass_num).permutation(n_prompts)\n"
       "    return pass_num, [int(i) for i in perm[start : start + limit]]\n")
s = s.replace(old, new)
p.write_text(s)

g = ROOT / "gen_service.py"
t = g.read_text()
anchor = '            "n_prompts": len(chunk_rows), "n_selected_prompts": len(selected_indices),\n'
assert t.count(anchor) == 1, "manifest anchor not found exactly once"
t = t.replace(anchor, anchor + '            "selected_indices": [int(i) for i in selected_indices], "n_prompt_rows": len(rows),\n'
                              '            "prompt_seed": int(os.environ.get("UNIFIED_PROMPT_SEED", "0") or 0),\n')
g.write_text(t)
print("rollout_common.py: prompt order now read from UNIFIED_PROMPT_SEED; gen_service.py: manifest records selected_indices")
