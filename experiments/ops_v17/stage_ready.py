# mark staged public model kernels as offline assets (orchestrator re-reads assets.json each loop)
# usage: QLAB_WORK=... python3 stage_ready.py <owner> <slug>...   (slug may carry a "-c" suffix = CPU-staged copy)
import json, os, sys
af = os.path.join(os.environ["QLAB_WORK"], "assets.json")
a = json.load(open(af))
M = {"qlab-m-mistral7b-v03": "unsloth/mistral-7b-v0.3", "qlab-m-qwen25-7b": "Qwen/Qwen2.5-7B",
     "qlab-m-llama31-8b": "unsloth/Meta-Llama-3.1-8B"}   # add new slug -> HF id here
owner = sys.argv[1]
for slug in sys.argv[2:]:
    hf = M[slug.removesuffix("-c")]
    a.setdefault("model_kernels", {})[hf] = {"slug": slug, "ready": [], "public_refs": [f"{owner}/{slug}"], "public_ready": True}
    print("ready", hf)
json.dump(a, open(af + ".tmp", "w"), indent=1); os.replace(af + ".tmp", af)
