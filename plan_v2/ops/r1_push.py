"""R1 (D-V2-17): push the B1 kernel on Qwen3.5-2B/9B (v1acc5 RTX) once both staging kernels are COMPLETE. Idempotent."""
import json, os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "plan_v1" / "ops"))
import kag
ACC = "v1acc5"; SP = Path(os.environ["QV1_WORK"]) / "r1_state.json"
if SP.exists(): sys.exit(print("r1 already pushed"))
st = {s: kag.status(f"{ACC}/{s}") for s in ("qv1-r1s-qwen35-2b", "qv1-r1s-qwen35-9b")}
if any(v != "COMPLETE" for v in st.values()): sys.exit(print("r1 staging", st))
src = (HERE.parent / "kernels" / "b1_kv_ppl.py").read_text()
srcs = [f"{ACC}/{s}" for s in ("qv1-r1s-qwen35-2b", "qv1-r1s-qwen35-9b", "qv1-asset-data", "qv1-w101-splits")]
c, out = kag.push(ACC, kag.build(ACC, "qv1-b1r-qwen35", src, "rtx", kernel_sources=srcs,
                                 env={"B1_MODELS": json.dumps([["Qwen3.5-2B", "qwen35_2b"], ["Qwen3.5-9B", "qwen35_9b"]])}))
print("r1", c, out[-120:])
if c == "ok": SP.write_text("pushed")
