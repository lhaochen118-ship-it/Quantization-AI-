# CPU+internet asset kernel: pinned HF snapshot -> /kaggle/working/<name>/ + sha256 manifest (HMM-OPS-24, QL-A21).
import hashlib, json, os, subprocess, sys, time
t0 = time.time()
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "huggingface_hub>=0.34", "hf_transfer"], check=False)
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
from huggingface_hub import snapshot_download
repo, rev, name = os.environ["ASSET_REPO"], os.environ["ASSET_REV"], os.environ["ASSET_NAME"]
d = f"/kaggle/working/{name}"
for attempt in range(3):
    try:
        snapshot_download(repo, revision=rev, local_dir=d, max_workers=8,
                          ignore_patterns=["*.pth", "original/*", "*.gguf", "*.onnx", "*.msgpack", "*.h5"])
        break
    except Exception as e:
        print("retry", attempt, e, flush=True); time.sleep(20)
man = {"repo": repo, "revision": rev, "files": {}}
for root, _, fs in os.walk(d):
    for f in fs:
        p = os.path.join(root, f)
        if "/.cache/" in p: continue
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for b in iter(lambda: fh.read(1 << 24), b""): h.update(b)
        man["files"][os.path.relpath(p, d)] = {"bytes": os.path.getsize(p), "sha256": h.hexdigest()}
subprocess.run(["rm", "-rf", f"{d}/.cache"])
man["elapsed_s"] = round(time.time() - t0, 1)
json.dump(man, open(f"{d}/qv1_manifest.json", "w"), indent=1)
print(json.dumps({k: v for k, v in man.items() if k != "files"}), len(man["files"]), "files")
print("] DONE", flush=True)
