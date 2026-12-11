# stage_v15.py — push the V15 asset-staging CPU kernels (internet ON, no GPU quota) on the RTX accounts.
# Accounts come ONLY from env QLAB_ACC_ENV ("label token" per line; never written to disk). Usage:
#   QLAB_ACC_ENV=... python3 stage_v15.py push|status [only_users...]
# Licence-restricted weights (Llama, Qwen2.5): private kernels of each account, never published (QL-A21).
import json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.environ.get("QLAB_WORK", "/tmp/qlab_work")
REV = {"unsloth/llama-3-8b": "b0c09b815d8a74b70622c740f108c995c5041a14",
       "Qwen/Qwen2.5-3B": "3aab1f1954e9cc14eb9509a215f9e5ca08227a9b",
       "NousResearch/Meta-Llama-3-70B": "fdbf133d993d2b8157e518bfc8bc4570b2d31c45"}
SMALL = {"qlab-m-llama3-8b": "unsloth/llama-3-8b", "qlab-m-qwen25-3b": "Qwen/Qwen2.5-3B"}
L70_PARTS = 10          # 80 layers -> 8 per part (V14 layout, part 0 also carries top.safetensors)


def accounts():
    out = []
    for line in os.environ["QLAB_ACC_ENV"].strip().splitlines():
        lab, tok = line.split()
        out.append((lab, tok))
    return out


def env_for(tok):
    e = {k: v for k, v in os.environ.items() if k not in ("QLAB_ACC_ENV", "KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY")}
    if tok.startswith("KGAT_"):
        e["KAGGLE_API_TOKEN"] = tok
    else:
        e["KAGGLE_USERNAME"], e["KAGGLE_KEY"] = tok.split(":")
    return e


def kg(tok, *args):
    r = subprocess.run(["kaggle", *args], capture_output=True, text=True, timeout=300, env=env_for(tok))
    time.sleep(1.6)                                   # >= 1.5 s between API calls (rules §7)
    return r.returncode, (r.stdout or "") + (r.stderr or "")


def script(kind, **kw):
    pre = "import os\n" + "".join(f"os.environ[{k!r}] = {v!r}\n" for k, v in kw.items())
    src = open(os.path.join(HERE, "assets_kernel.py" if kind == "asset" else "reshard_kernel.py")).read()
    return pre + src


def write(d, user, slug, code):
    os.makedirs(d, exist_ok=True)
    open(os.path.join(d, "job.py"), "w").write(code)
    json.dump({"id": f"{user}/{slug}", "title": slug, "code_file": "job.py", "language": "python",
               "kernel_type": "script", "is_private": os.environ.get("QLAB_STAGE_PUBLIC") != "1", "enable_gpu": False, "enable_tpu": False,
               "enable_internet": True, "dataset_sources": [], "kernel_sources": [], "competition_sources": [],
               "model_sources": []}, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)


def plan(user, with70):
    ks = [(slug, script("asset", QLAB_ASSET_DATA="0", QLAB_ASSET_MODELS=json.dumps([m])))
          for slug, m in SMALL.items()]
    if os.environ.get("QLAB_STAGE_PL8") == "1":     # V15 E17: per-layer copy of Llama-3-8B for the offload engine
        ks.append(("qlab-pl-llama3-8b", script("reshard", QLAB_RS_REPO="unsloth/llama-3-8b", QLAB_RS_REV=REV["unsloth/llama-3-8b"],
                                               QLAB_RS_PART="0", QLAB_RS_LAYERS="0,32")))
    if with70:
        for p in range(L70_PARTS):
            ks.append((f"qlab-m-llama3-70b-p{p}", script("reshard", QLAB_RS_REPO="NousResearch/Meta-Llama-3-70B",
                                                          QLAB_RS_REV=REV["NousResearch/Meta-Llama-3-70B"],
                                                          QLAB_RS_PART=str(p), QLAB_RS_LAYERS=f"{8 * p},{8 * p + 8}")))
    return ks


def ready():
    """mark, in $QLAB_WORK/assets.json, the accounts whose private model kernels have COMPLETEd (orchestrator routing)"""
    af = os.path.join(WORK, "assets.json")
    a = json.load(open(af))
    mk = a["model_kernels"]
    for lab, tok in accounts():
        rc, out = kg(tok, "config", "view")
        user = next((l.split(":", 1)[1].strip() for l in out.splitlines() if "username:" in l), None)
        if not user:
            continue
        for model, ent in mk.items():
            slugs = ent.get("slugs") or [ent["slug"]]
            ok = True
            for sl in slugs:
                rc, st = kg(tok, "kernels", "status", f"{user}/{sl}")
                if "COMPLETE" not in st:
                    ok = False
                    break
            if ok and user not in ent["ready"]:
                ent["ready"].append(user)
        print("READY?", user, [m for m, e in mk.items() if user in e["ready"]], flush=True)
    json.dump(a, open(af + ".tmp", "w"), indent=1)
    os.replace(af + ".tmp", af)


def main():
    cmd, only = sys.argv[1], set(sys.argv[2:])
    if cmd == "ready":
        return ready()
    l70 = set(os.environ.get("QLAB_L70_ACCS", "").split(","))
    for lab, tok in accounts():
        rc, out = kg(tok, "config", "view")
        user = next((l.split(":", 1)[1].strip() for l in out.splitlines() if "username:" in l), None)
        if only and user not in only:
            continue
        only_slugs = set(filter(None, os.environ.get("QLAB_STAGE_ONLY", "").split(",")))
        for slug, code in plan(user, user in l70):
            if only_slugs and slug not in only_slugs:
                continue
            if cmd == "push":
                rc, st = kg(tok, "kernels", "status", f"{user}/{slug}")
                if any(w in st.lower() for w in ("complete", "running", "queued")):
                    print("SKIP", user, slug, st.strip().splitlines()[-1][-60:], flush=True)
                    continue
                d = os.path.join(WORK, "stage", user, slug)
                write(d, user, slug, code)
                rc, out = kg(tok, "kernels", "push", "-p", d)
                print("PUSH", user, slug, rc, out.strip().splitlines()[-1][:160] if out.strip() else "", flush=True)
            else:
                rc, out = kg(tok, "kernels", "status", f"{user}/{slug}")
                print("STATUS", user, slug, out.strip().splitlines()[-1][-80:] if out.strip() else rc, flush=True)


if __name__ == "__main__":
    main()
