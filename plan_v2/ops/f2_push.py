"""Idempotent driver for F2 kernels on the GPU account (v1acc1). State in $QV1_WORK/f2_state.json.
  python3 f2_push.py stage   -> push every staging kernel not yet pushed (stops at the CPU-session limit)
  python3 f2_push.py status  -> status of all F2 kernels (respects the 15-min rate-limit block in kag.status)
  python3 f2_push.py eval    -> push the GPU eval kernel once all staging kernels are COMPLETE"""
import json, os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "plan_v1" / "ops"))
import kag
REV = json.load(open(HERE.parent / "f2" / "revisions.json"))
GG = "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF"
def it(name, repo, allow=None): return [name, repo, REV[repo], allow]
def gg(q): return it(f"gguf-{q}", GG, [f"Meta-Llama-3.1-8B-Instruct-{q}.gguf"])
STAGE = {
 "qv1-f2s-bf16": [it("bf16", "unsloth/Meta-Llama-3.1-8B-Instruct")],
 "qv1-f2s-a": [it("gptq-hq", "hugging-quants/Meta-Llama-3.1-8B-Instruct-GPTQ-INT4"), it("awq-hq", "hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4"),
               it("autoround-4b", "kaitchup/Meta-Llama-3.1-8B-Instruct-autoround-gptq-4bit-sym")],
 "qv1-f2s-b": [it("nvfp4-nv", "nvidia/Llama-3.1-8B-Instruct-NVFP4"), it("nvfp4-rh", "RedHatAI/Llama-3.1-8B-Instruct-NVFP4"),
               it("mxfp4-fpq", "ISTA-DASLab/Llama-3.1-8B-Instruct-FPQuant-GPTQ-MXFP4")],
 "qv1-f2s-c": [it("bnb-nf4", "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"), it("bnb-dyn", "unsloth/Llama-3.1-8B-Instruct-unsloth-bnb-4bit"),
               it("hqq-g64", "dropbox-dash/Llama-3.1-8B-Instruct_4bitgs64_hqq_hf")],
 "qv1-f2s-d": [it("aqlm-2x8", "ISTA-DASLab/Meta-Llama-3.1-8B-Instruct-AQLM-PV-2Bit-2x8-hf"), it("aqlm-1x16", "ISTA-DASLab/Meta-Llama-3.1-8B-Instruct-AQLM-PV-2Bit-1x16-hf"),
               it("autoround-2b", "kaitchup/Llama-3.1-8B-Instruct-AutoRoundGPTQ-2bit")],
 "qv1-f2s-e": [gg("Q4_K_M"), gg("Q4_K_S"), gg("IQ4_XS"), gg("Q3_K_M")],
 "qv1-f2s-f": [gg("IQ2_M"), gg("Q2_K"), it("gptq-mc", "ModelCloud/Meta-Llama-3.1-8B-Instruct-gptq-4bit")],
}
CKPTS = [["gptq-hq", "gptq", {}], ["awq-hq", "awq", {}], ["autoround-4b", "gptq", {}], ["gptq-mc", "gptq", {}],
         ["nvfp4-nv", "nvfp4", {}], ["nvfp4-rh", "nvfp4", {}], ["mxfp4-fpq", "mxfp4", {}],
         ["bnb-nf4", "bnb", {}], ["bnb-dyn", "bnb", {}], ["hqq-g64", "hqq", {}],
         ["aqlm-2x8", "aqlm", {}], ["aqlm-1x16", "aqlm", {}], ["autoround-2b", "gptq", {"bits": 2}],
         ["gguf-Q4_K_M", "gguf", {}], ["gguf-Q4_K_S", "gguf", {}], ["gguf-IQ4_XS", "gguf", {}], ["gguf-Q3_K_M", "gguf", {}],
         ["gguf-IQ2_M", "gguf", {}], ["gguf-Q2_K", "gguf", {}]]
ACC = os.environ.get("F2_ACC", "v1acc6")
SP = Path(os.environ["QV1_WORK"]) / f"f2_state_{ACC}.json"
st = json.load(open(SP)) if SP.exists() else {}
def save(): json.dump(st, open(SP, "w"), indent=1)
cmd = sys.argv[1]
if cmd == "stage":
    src = (HERE.parent / "kernels" / "f2_stage.py").read_text()
    for slug, items in STAGE.items():
        if st.get(slug) == "pushed": continue
        env = {"F2_ITEMS": json.dumps(items)}
        if slug == "qv1-f2s-e": env["F2_WHEELS"] = "gguf"
        c, out = kag.push(ACC, kag.build(ACC, slug, src, "cpu", env=env))
        print(slug, c, out[-120:] if c != "ok" else "")
        if c == "ok": st[slug] = "pushed"; save()
        else: break
elif cmd == "status":
    for slug in list(STAGE) + ["qv1-f2-eval"]:
        if slug in st: print(slug, kag.status(f"{ACC}/{slug}"))
elif cmd == "eval":
    src = (HERE.parent / "kernels" / "f2_eval.py").read_text().replace("#<<DEQUANT>>", (HERE.parent / "f2" / "dequant.py").read_text())
    srcs = [f"{ACC}/{s}" for s in STAGE] + [f"{ACC}/qv1-w101-splits"]
    kd = kag.build(ACC, "qv1-f2-eval", src, "rtx", kernel_sources=srcs, env={"F2_CKPTS": json.dumps(CKPTS), "F2_BASE": "bf16"})
    c, out = kag.push(ACC, kd); print(c, out[-160:])
    if c == "ok": st["qv1-f2-eval"] = "pushed"; save()
