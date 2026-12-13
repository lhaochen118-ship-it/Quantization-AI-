"""GPU launch policy (owner rule, 2026-12-13; supersedes the 35-min/5-try RTX rule and QL "cancel only >120 min").

1. An account that has L4 x4 uses L4 x4 (4 x 24 GB = 96 GB; kernels must use all 4 GPUs, see kernels/multi_gpu.py).
   Queued > 30 min -> cancel, re-push (owner 2026-12-13; was 20). A NO_GPU/T4 fallback (infra) -> re-push. 3 such "no-good-GPU" events on one
   account -> switch account. 3 failed pushes on one account -> switch account.
2. An account without L4 x4 uses RTX PRO 6000, same rules with a 40-min queue limit.
Before any push: preflight() must pass (no errors, nothing left unoptimised).

Accounts' capabilities live outside the repo: $QV1_WORK/account_rules.json
  {"l4x4": ["v1acc1", ...], "rtx": [...], "cpu": [...]}   (aliases only; source: HMM-Develop hmm-core-localization
  research/sched, authoritative). Known accounts without L4: 3 accounts listed by alias in account_rules.json (two of them T4-only).
  A kernel on a no-L4 account with L4 metadata, or one mixing two tier grants (A96), silently runs on T4 x2;
  a transient T4 fallback on an L4-capable account is infra -> re-push, not a permanent demotion (demote_to_rtx).
State: $QV1_WORK/gpu_policy_state.json. Up to GPU_SLOTS (=2, Kaggle limit) distinct GPU jobs per account; never a
  speculative duplicate of the SAME job. Call tick() from a scheduled check-in; never poll or sleep.
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

QUEUE_LIMIT_MIN = {"l4x4": 30, "rtx": 40}
MAX_TIMEOUTS, MAX_PUSH_FAILS = 3, 3     # owner rule: 3 "no-good GPU" events (queue timeout OR NO_GPU) -> switch account
GUARD = {"l4x4": (4, "L4"), "rtx": (1, "RTX PRO 6000")}
GPU_SLOTS = 2                           # Kaggle allows 2 GPU commit sessions per account (HMM D29 / gpu_dispatch.py)
# Per-account capability (which accounts have L4 / RTX / T4-only) is encoded by alias in $QV1_WORK/account_rules.json,
# built from the authoritative HMM-Develop map; routing uses those alias lists, so no real usernames live in this repo.
# A TRANSIENT T4 fallback on an L4-capable account is infra (re-push), not a permanent "no L4" (A96, 2026-12).


def _work() -> Path:
    return Path(os.environ.get("QV1_WORK", "/tmp/qv1_work"))


def _load(p: Path, default):
    return json.loads(p.read_text()) if p.exists() else default


def _save(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(p)


def rules() -> dict:
    return _load(_work() / "account_rules.json", {"l4x4": [], "rtx": []})


def state() -> dict:
    return _load(_work() / "gpu_policy_state.json", {"jobs": {}})


def tier_for(alias: str, r: dict | None = None) -> str | None:
    r = r or rules()
    if alias in r.get("l4x4", []):
        return "l4x4"
    if alias in r.get("rtx", []):
        return "rtx"
    return None


def slot_load(st: dict) -> dict:
    """alias -> number of its GPU sessions currently queued/running (Kaggle cap is GPU_SLOTS per account)."""
    load: dict = {}
    for j in st["jobs"].values():
        if j["phase"] in ("queued", "running") and j["alias"]:
            load[j["alias"]] = load.get(j["alias"], 0) + 1
    return load


def pick_account(st: dict, r: dict, exclude=()) -> str | None:
    """L4x4 accounts first, then RTX-only accounts; skip excluded and accounts at the GPU_SLOTS cap. Up to GPU_SLOTS
    distinct jobs may share one account (no speculative duplicate of the SAME job: submit() guards that)."""
    load = slot_load(st)
    for tier in ("l4x4", "rtx"):
        for a in r.get(tier, []):
            if a not in exclude and load.get(a, 0) < GPU_SLOTS and tier_for(a, r) == tier:
                return a
    return None


# ---------------------------------------------------------------- preflight (no push without it)
def preflight(kd: Path, tier: str, smoke=None) -> list[str]:
    """Static checks on a built kernel dir. Returns a list of problems; empty = OK. `smoke` is an optional
    callable that runs the script's CPU smoke path and raises on error."""
    errs = []
    meta = json.loads((kd / "kernel-metadata.json").read_text())
    code = (kd / meta["code_file"]).read_text()
    try:
        compile(code, meta["code_file"], "exec")
    except SyntaxError as e:
        errs.append(f"syntax: {e}")
    want = {"l4x4": ("NvidiaL4", ["gemma-4-developer-agent"]),
            "rtx": ("NvidiaRtxPro6000", ["generalist-gaming-agent"])}[tier]
    if meta.get("machine_shape") != want[0]:
        errs.append(f"machine_shape {meta.get('machine_shape')} != {want[0]}")
    if meta.get("competition_sources") != want[1]:
        # A96 (HMM 05/12): a kernel carrying another tier's grant too (e.g. gemma-4 on an RTX kernel) is silently
        # downgraded to T4 x2. Exactly the one tier grant, nothing else.
        errs.append(f"competition_sources must be exactly {want[1]} (one grant per tier; A96)")
    if meta.get("enable_internet") is not False:
        errs.append("internet must be off on GPU tiers")
    if not meta.get("enable_gpu"):
        errs.append("enable_gpu false")
    n, name = GUARD[tier]
    if not re.search(rf"guard\(\s*expect\s*=\s*{n}\s*,\s*name\s*=\s*['\"]{re.escape(name)}['\"]", code):
        errs.append(f'missing guard(expect={n}, name="{name}") (first GPU step)')
    if tier == "l4x4" and "run_pool" not in code and "run_sharded" not in code:
        errs.append("L4x4 kernel does not use multi_gpu.run_pool/run_sharded (would leave 3 of 4 GPUs idle)")
    if re.search(r"cuda:\s*[1-9]|device_count\(\)\s*==\s*1", code):
        errs.append("hard-coded device index/count; read the GPU count at run time")
    if re.search(r"hf_[A-Za-z0-9]{20,}|KGAT" + "_", code):
        errs.append("token-like string in script")
    if len(code.encode()) >= 900_000:
        errs.append("script too large (HMM-OPS-09)")
    if smoke and not errs:
        try:
            smoke()
        except Exception as e:
            errs.append(f"cpu smoke failed: {e!r}"[:300])
    return errs


# ---------------------------------------------------------------- state machine
class Backend:
    """Real Kaggle via kag.py. Tests pass a fake with the same 4 methods."""

    def __init__(self):
        import kag
        self.k = kag

    def build(self, alias, job, tier):
        return self.k.build(alias, job["slug"], job["script"], tier, job.get("kernel_sources", ()),
                            job.get("dataset_sources", ()), job.get("env"))

    def push(self, alias, kd):
        return self.k.push(alias, kd)

    def status(self, ref):
        return self.k.sdk_status(ref)

    def cancel(self, ref):
        return self.k.cancel(ref)

    def error_kind(self, ref):
        return self.k.error_kind(ref)


def submit(name: str, job: dict, be=None, now=None) -> dict:
    """Register a job and push it to the best free account. job: {slug, script, smoke?(callable, not stored), ...}."""
    st = state()
    if name in st["jobs"] and st["jobs"][name]["phase"] in ("queued", "running"):
        return st["jobs"][name]   # no duplicate
    smoke = job.pop("smoke", None)
    j = {"name": name, "spec": job, "alias": None, "tier": None, "ref": None, "phase": "pending",
         "tried": [], "timeouts": 0, "push_fails": 0, "pushed_at": None, "log": []}
    st["jobs"][name] = j
    _place(j, st, be or Backend(), time.time() if now is None else now, smoke)
    _save(_work() / "gpu_policy_state.json", st)
    return j


def _place(j, st, be, now, smoke=None):
    r = rules()
    while True:
        a = j["alias"] if j["alias"] and j["alias"] not in j["tried"] else pick_account(st, r, exclude=j["tried"])
        if a is None:
            j["phase"] = "waiting_account"; j["alias"] = None
            j["log"].append([now, "no free account"]); return
        j["alias"], j["tier"] = a, tier_for(a, r)
        kd = be.build(a, j["spec"], j["tier"])
        errs = preflight(Path(kd), j["tier"], smoke)
        if errs:
            j["phase"] = "blocked_preflight"; j["log"].append([now, "preflight", errs]); return
        kind, out = be.push(a, kd)
        if kind == "ok":
            j.update(phase="queued", ref=f"{a}/{j['spec']['slug']}", pushed_at=now)
            j["log"].append([now, "pushed", a, j["tier"]]); return
        j["log"].append([now, "push_fail", a, kind, out[-200:]])
        if kind == "config":
            j["phase"] = "blocked_config"; return   # a code/metadata bug: fix it, never re-push blindly
        if kind in ("gpu_limit", "no_rules", "quota"):
            j["tried"].append(a); j["push_fails"] = 0; continue   # account cannot take it now
        j["push_fails"] += 1
        if j["push_fails"] >= MAX_PUSH_FAILS:
            j["tried"].append(a); j["push_fails"] = 0; j["timeouts"] = 0


def tick(be=None, now=None) -> list:
    """One pass over all jobs; returns a list of (job, event). Cancels only sessions it sees QUEUED."""
    be, now = be or Backend(), (time.time() if now is None else now)
    st, ev = state(), []
    for j in st["jobs"].values():
        if j["phase"] == "waiting_account":
            _place(j, st, be, now); ev.append((j["name"], j["phase"])); continue
        if j["phase"] not in ("queued", "running"):
            continue
        s = be.status(j["ref"])
        if s == "UNKNOWN":
            continue   # never a failure (HMM-OPS-12)
        if s == "RUNNING":
            j["phase"] = "running"
        elif s == "COMPLETE":
            j["phase"] = "complete"
        elif s.startswith("ERROR"):
            kind = be.error_kind(j["ref"])
            if kind == "no_gpu":
                # T4 fallback / guard exit 97 = infra (HMM A96). On an L4-capable account this is transient capacity,
                # so re-push; it counts as one "no-good-GPU" strike, switching account after MAX_TIMEOUTS.
                j["timeouts"] += 1
                j["log"].append([now, "no_gpu_repush", j["alias"], j["tier"], j["timeouts"]])
                if j["timeouts"] >= MAX_TIMEOUTS:
                    j["tried"].append(j["alias"]); j["timeouts"] = 0; j["push_fails"] = 0
                j["phase"] = "pending"; _place(j, st, be, now)
            else:
                # 'code' (traceback / non-zero after GPU_OK) -> stop and report; 'unknown' -> operator review.
                j["phase"] = "error" if kind == "code" else "error_review"
                j["log"].append([now, "error", j["alias"], kind])
        elif s.startswith("CANCEL"):
            j["phase"] = "cancelled_external"
        elif s == "QUEUED" and now - j["pushed_at"] > QUEUE_LIMIT_MIN[j["tier"]] * 60:
            res = be.cancel(j["ref"])
            j["timeouts"] += 1
            j["log"].append([now, "queue_timeout_cancel", j["alias"], j["tier"], j["timeouts"], res])
            if j["timeouts"] >= MAX_TIMEOUTS:
                j["tried"].append(j["alias"]); j["timeouts"] = 0; j["push_fails"] = 0
            j["phase"] = "pending"
            _place(j, st, be, now)
        ev.append((j["name"], j["phase"]))
    _save(_work() / "gpu_policy_state.json", st)
    return ev


def demote_to_rtx(alias: str):
    """Persistently move an account out of the L4x4 list into RTX-only (e.g. the operator confirms it never gets L4
    after repeated NO_GPU across sessions). Transient NO_GPU is handled in tick() by re-push, not by this."""
    r = rules()
    r["l4x4"] = [a for a in r.get("l4x4", []) if a != alias]
    if alias not in r.get("rtx", []):
        r.setdefault("rtx", []).append(alias)
    _save(_work() / "account_rules.json", r)
