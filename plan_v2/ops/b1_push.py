"""Push B1 (GPU RTX) on v1acc5 once. Sources: v1acc5 model assets, data (wheels), splits."""
import json, os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "plan_v1" / "ops"))
import kag
ACC = "v1acc5"
SP = Path(os.environ["QV1_WORK"]) / "b1_state.json"
if SP.exists(): sys.exit(print("already pushed"))
src = (HERE.parent / "kernels" / "b1_kv_ppl.py").read_text()
models = [["Qwen3-1.7B", "qwen3_17b"], ["Llama-3.2-3B", "llama32_3b"], ["Qwen3.5-4B", "qwen35_4b"]]
srcs = [f"{ACC}/{s}" for s in ("qv1-asset-qwen3-17b", "qv1-asset-llama32-3b", "qv1-asset-qwen35-4b", "qv1-asset-data", "qv1-w101-splits")]
c, out = kag.push(ACC, kag.build(ACC, "qv1-b1-kvppl", src, "rtx", kernel_sources=srcs, env={"B1_MODELS": json.dumps(models)}))
print(c, out[-150:])
if c == "ok": SP.write_text("pushed")
