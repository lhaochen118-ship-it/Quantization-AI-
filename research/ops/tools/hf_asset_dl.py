import sys, os, json, hashlib, time
from huggingface_hub import snapshot_download
mid, out = sys.argv[1], sys.argv[2]
d = os.path.join(out, mid.replace("/", "__"))
p = snapshot_download(mid, local_dir=d, allow_patterns=["*.json", "*.safetensors", "tokenizer*", "*.model", "*.txt"])
info = __import__("huggingface_hub").model_info(mid)
json.dump({"assets": {mid.replace("/", "__"): {"revision": info.sha, "source": mid}}, "built": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
          open(os.path.join(out, "qlab_assets_manifest.json"), "w"), indent=1)
print(sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(d) for f in fs) / 1e9, "GB", info.sha)
