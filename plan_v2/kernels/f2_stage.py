# F2/A1 staging kernel (CPU + internet): pinned HF snapshots of several checkpoints -> /kaggle/working/<name>/
# + per-file sha256 manifest. Env F2_ITEMS = JSON [[name, repo, rev, allow_patterns|null], ...]  (<= ~18 GB total)
import hashlib, json, os, subprocess, sys, time
t0 = time.time()
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "huggingface_hub>=0.34", "hf_transfer"], check=False)
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
from huggingface_hub import snapshot_download
IGN = ["*.pth", "original/*", "*.onnx", "*.msgpack", "*.h5", "*.bin", "*.pt"]
for name, repo, rev, allow in json.loads(os.environ["F2_ITEMS"]):
    d = f"/kaggle/working/{name}"
    for attempt in range(3):
        try:
            snapshot_download(repo, revision=rev, local_dir=d, max_workers=8, allow_patterns=allow,
                              ignore_patterns=None if allow else IGN + ["*.gguf"])
            break
        except Exception as e:
            print("retry", name, attempt, repr(e)[:200], flush=True); time.sleep(30)
    subprocess.run(["rm", "-rf", f"{d}/.cache"])
    man = {"repo": repo, "revision": rev, "files": {}}
    for root, _, fs in os.walk(d):
        for f in fs:
            p = os.path.join(root, f)
            h = hashlib.sha256()
            with open(p, "rb") as fh:
                for b in iter(lambda: fh.read(1 << 24), b""): h.update(b)
            man["files"][os.path.relpath(p, d)] = {"bytes": os.path.getsize(p), "sha256": h.hexdigest()}
    json.dump(man, open(f"{d}/qv1_manifest.json", "w"), indent=1)
    print(name, sum(v["bytes"] for v in man["files"].values()) / 1e9, "GB", round(time.time() - t0), "s", flush=True)
if os.environ.get("F2_WHEELS"):
    subprocess.run([sys.executable, "-m", "pip", "download", "-q", "--no-deps", "-d", "/kaggle/working/wheels",
                    *os.environ["F2_WHEELS"].split(",")], check=True)
    print("wheels", os.listdir("/kaggle/working/wheels"), flush=True)
print("] DONE", flush=True)
