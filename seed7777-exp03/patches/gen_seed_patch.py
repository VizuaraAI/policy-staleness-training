"""exp02: pass UNIFIED_GEN_SEED to the vLLM engine as its seed. Fails the image build if the line is not found once."""
import pathlib

p = pathlib.Path("/opt/repo/src/unified_training/gen_service.py")
s = p.read_text()
old = "    enforce_eager=True,\n"
assert s.count(old) == 1, "enforce_eager line not found exactly once"
s = s.replace(old, old + '    seed=int(os.environ.get("UNIFIED_GEN_SEED", "0")),\n')
p.write_text(s)
print("gen_service.py: vLLM seed now read from UNIFIED_GEN_SEED")
