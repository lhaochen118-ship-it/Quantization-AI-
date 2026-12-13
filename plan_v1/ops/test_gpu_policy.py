"""Offline tests for gpu_policy (fake backend, temp QV1_WORK). Run: python3 plan_v1/ops/test_gpu_policy.py"""
import json, os, sys, tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))
os.environ["QV1_WORK"] = tempfile.mkdtemp()
import gpu_policy as gp

L4_SCRIPT = 'from gpu_guard import guard\nguard(expect=4, name="L4")\nfrom multi_gpu import run_pool\n'
RTX_SCRIPT = 'from gpu_guard import guard\nguard(expect=1, name="RTX PRO 6000")\nfrom multi_gpu import run_pool\n'
TIER = {"l4x4": ("NvidiaL4", ["gemma-4-developer-agent"]), "rtx": ("NvidiaRtxPro6000", ["generalist-gaming-agent"])}


class Fake:
    def __init__(self, push_results=None, statuses=None, error_kinds=None):
        self.pr, self.st, self.pushes, self.cancels = list(push_results or []), dict(statuses or {}), [], []
        self.ek = dict(error_kinds or {})

    def error_kind(self, ref):
        return self.ek.get(ref, "code")

    def build(self, alias, spec, tier):
        kd = Path(os.environ["QV1_WORK"]) / "k" / f"{alias}_{spec['slug']}"
        kd.mkdir(parents=True, exist_ok=True)
        code = L4_SCRIPT if tier == "l4x4" else RTX_SCRIPT
        (kd / "s.py").write_text(spec.get("override", code))
        ms, cs = TIER[tier]
        (kd / "kernel-metadata.json").write_text(json.dumps({"code_file": "s.py", "machine_shape": ms,
            "competition_sources": cs, "enable_internet": False, "enable_gpu": True}))
        return kd

    def push(self, alias, kd):
        self.pushes.append(alias)
        return (self.pr.pop(0) if self.pr else "ok"), ""

    def status(self, ref):
        return self.st.get(ref, "QUEUED")

    def cancel(self, ref):
        self.cancels.append(ref); return "ok"


def reset(l4, rtx):
    w = Path(os.environ["QV1_WORK"])
    for f in ("gpu_policy_state.json",):
        (w / f).unlink(missing_ok=True)
    (w / "account_rules.json").write_text(json.dumps({"l4x4": l4, "rtx": rtx}))


def test_prefers_l4():
    reset(["a5"], ["a1", "a5"]); be = Fake()
    j = gp.submit("j", {"slug": "s"}, be, now=0)
    assert j["alias"] == "a5" and j["tier"] == "l4x4" and j["phase"] == "queued"


def test_l4_timeout_30min_then_switch_after_3():
    reset(["a5"], ["a1"]); be = Fake()
    gp.submit("j", {"slug": "s"}, be, now=0)
    gp.tick(be, now=29 * 60); assert not be.cancels                     # 29 min: keep waiting (limit is 30)
    t = 0
    for k in range(3):
        t += 31 * 60; gp.tick(be, now=t)
    assert len(be.cancels) == 3
    j = gp.state()["jobs"]["j"]
    assert j["alias"] == "a1" and j["tier"] == "rtx", j                 # 3 timeouts -> other account
    assert be.pushes == ["a5", "a5", "a5", "a1"]


def test_rtx_40min():
    reset([], ["a1"]); be = Fake()
    gp.submit("j", {"slug": "s"}, be, now=0)
    gp.tick(be, now=39 * 60); assert not be.cancels
    gp.tick(be, now=41 * 60); assert len(be.cancels) == 1 and be.pushes == ["a1", "a1"]


def test_three_push_fails_switch():
    reset([], ["a1", "a6"]); be = Fake(["transient", "transient", "transient", "ok"])
    j = gp.submit("j", {"slug": "s"}, be, now=0)
    assert be.pushes == ["a1", "a1", "a1", "a6"] and j["alias"] == "a6"


def test_config_error_blocks():
    reset([], ["a1", "a6"]); be = Fake(["config"])
    j = gp.submit("j", {"slug": "s"}, be, now=0)
    assert j["phase"] == "blocked_config" and be.pushes == ["a1"]


def test_preflight_blocks_single_gpu_l4():
    reset(["a5"], []); be = Fake()
    j = gp.submit("j", {"slug": "s", "override": 'from gpu_guard import guard\nguard(expect=4, name="L4")\n'}, be, 0)
    assert j["phase"] == "blocked_preflight" and not be.pushes


def test_running_not_cancelled_and_one_job_per_account():
    reset([], ["a5", "a1"]); be = Fake(statuses={"a5/s": "RUNNING"})
    gp.submit("j", {"slug": "s"}, be, now=0)
    gp.tick(be, now=3600); assert not be.cancels                        # RUNNING is never cancelled
    j2 = gp.submit("k", {"slug": "t"}, be, now=3600)
    assert j2["alias"] == "a1"                                          # a5 busy (1 job/account) -> next account


def test_unknown_never_cancels():
    reset([], ["a1"]); be = Fake(statuses={"a1/s": "UNKNOWN"})
    gp.submit("j", {"slug": "s"}, be, now=0); gp.tick(be, now=7200); assert not be.cancels


def test_multi_gpu_cpu_pool():
    import importlib.util
    os.environ["MG_OUT"] = tempfile.mkdtemp()
    spec = importlib.util.spec_from_file_location("mg", Path(__file__).parent / "kernels" / "multi_gpu.py")
    mg = importlib.util.module_from_spec(spec); spec.loader.exec_module(mg)
    r = mg.run_pool([{"id": "a", "cost": 1}, {"id": "b", "cost": 3}], lambda t: {"x": t["id"]}, n_gpus=0)
    assert r == {"a": True, "b": True}
    r2 = mg.run_pool([{"id": "a"}, {"id": "b"}], lambda t: 1 / 0, n_gpus=0)
    assert r2 == {}                                                     # resume: finished tasks skipped


def test_no_gpu_repush_then_switch():
    # T4 fallback (infra) on an L4-capable account -> re-push; 3 such strikes -> switch to the other account.
    reset(["a5"], ["a1"]); be = Fake(statuses={"a5/s": "ERROR"}, error_kinds={"a5/s": "no_gpu"})
    gp.submit("j", {"slug": "s"}, be, now=0)
    for t in (60, 120, 180):
        gp.tick(be, now=t)
    j = gp.state()["jobs"]["j"]
    assert j["alias"] == "a1" and j["tier"] == "rtx", j            # 3 NO_GPU on a5 -> switch
    assert be.pushes == ["a5", "a5", "a5", "a1"]


def test_code_error_stops():
    reset(["a5"], ["a1"]); be = Fake(statuses={"a5/s": "ERROR"}, error_kinds={"a5/s": "code"})
    gp.submit("j", {"slug": "s"}, be, now=0); gp.tick(be, now=120)
    assert gp.state()["jobs"]["j"]["phase"] == "error" and be.pushes == ["a5"]   # no blind re-push


def test_one_slot_per_account():
    reset([], ["a5"]); be = Fake()
    gp.submit("j1", {"slug": "s1"}, be, now=0)
    j2 = gp.submit("j2", {"slug": "s2"}, be, now=0)
    assert be.pushes == ["a5"] and gp.GPU_SLOTS == 1               # only 1 job on a5
    assert j2["phase"] == "waiting_account"                        # 2nd waits (1 job/account, no other account)


def test_rtx_only_routing():
    # owner 2026-12-13: L4 cancelled -> account_rules has l4x4=[]; every job must go to RTX
    reset([], ["a1", "a5"]); be = Fake()
    j = gp.submit("j", {"slug": "s"}, be, now=0)
    assert j["tier"] == "rtx" and j["alias"] == "a1"


if __name__ == "__main__":
    n = 0
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); n += 1; print("PASS", k)
    print(f"{n} passed")
