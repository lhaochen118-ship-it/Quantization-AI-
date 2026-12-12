# CPU+internet asset kernel: pinned datasets + offline wheels. Outputs are plain jsonl/parquet (no .gz, QL-A24).
import gzip, hashlib, io, json, os, shutil, subprocess, sys, time, zipfile
t0 = time.time()
W = "/kaggle/working/qv1data"; os.makedirs(W, exist_ok=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "huggingface_hub>=0.34"], check=False)
from huggingface_hub import hf_hub_download
REV = json.loads(os.environ["DATA_REVS"])
def get(repo, fn):
    return hf_hub_download(repo, fn, repo_type="dataset", revision=REV[repo], local_dir="/kaggle/tmp/dl")
os.makedirs("/kaggle/tmp/dl", exist_ok=True)
# WikiText-2 raw (parquet, all splits)
for sp in ["train", "validation", "test"]:
    p = get("Salesforce/wikitext", f"wikitext-2-raw-v1/{sp}-00000-of-00001.parquet")
    shutil.copy(p, f"{W}/wikitext2_{sp}.parquet")
# C4 en: one train shard (calibration), one validation shard (held-out eval); decompressed to jsonl
for fn, out in [("en/c4-train.00000-of-01024.json.gz", "c4_train_00000.jsonl"),
                ("en/c4-validation.00000-of-00008.json.gz", "c4_validation_00000.jsonl")]:
    p = get("allenai/c4", fn)
    with gzip.open(p, "rb") as fi, open(f"{W}/{out}", "wb") as fo: shutil.copyfileobj(fi, fo)
# LongBench (english tasks only), extracted to jsonl
p = get("zai-org/LongBench", "data.zip")
os.makedirs(f"{W}/longbench", exist_ok=True)
with zipfile.ZipFile(p) as z:
    for n in z.namelist():
        b = os.path.basename(n)
        if b.endswith(".jsonl") and not b.endswith("_e.jsonl") and not any(t in b for t in ["dureader", "multifieldqa_zh", "vcsum", "lsht", "passage_retrieval_zh"]):
            open(f"{W}/longbench/{b}", "wb").write(z.read(n))
# offline wheels for GPU kernels (internet is off on RTX, QL-A20)
os.makedirs(f"{W}/wheels", exist_ok=True)
r = subprocess.run([sys.executable, "-m", "pip", "download", "-q", "-d", f"{W}/wheels", os.environ["WHEELS"]], capture_output=True, text=True)
print(r.stdout[-2000:], r.stderr[-2000:])
man = {"revisions": REV, "files": {}}
for root, _, fs in os.walk(W):
    for f in fs:
        q = os.path.join(root, f); h = hashlib.sha256()
        with open(q, "rb") as fh:
            for b in iter(lambda: fh.read(1 << 24), b""): h.update(b)
        man["files"][os.path.relpath(q, W)] = {"bytes": os.path.getsize(q), "sha256": h.hexdigest()}
man["elapsed_s"] = round(time.time() - t0, 1)
json.dump(man, open(f"{W}/qv1_data_manifest.json", "w"), indent=1)
print(len(man["files"]), "files", "] DONE", flush=True)
