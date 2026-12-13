"""Thin, rule-compliant Kaggle CLI wrapper for plan V1.

Rules applied (quy_tac_van_hanh/01_GPU_CPU_KAGGLE.md, experience_faults/*):
- tokens are read from $QV1_SECRETS (scratchpad, chmod 600) and passed only via the
  environment of each CLI call; never printed, logged or committed (HMMREF-SEC, QL-CHK-8);
- real account names never leave this module: callers use aliases v1accN and every
  CLI output is anonymised before it is returned (QL-A31, QL-A55);
- one shared API gate: >= 1.5 s between calls, 90 s pause after a rate limit (QL-B10, HMM-OPS-32);
- status is parsed only from 'has status "..."' (HMM-OPS-13); push succeeds only on
  'successfully pushed' and is classified (HMM-OPS-30);
- GPU tier (owner rule 2026-12-13 ~15:10Z, see gpu_policy.py): RTX PRO 6000 only (L4 x4 cancelled; its tier
  entry is kept unused); exactly one grant, internet off (QL-A17/18/20).
"""
from __future__ import annotations

import fcntl
import json
import os
import re
import subprocess
import time
from pathlib import Path

WORK = Path(os.environ.get("QV1_WORK", "/tmp/qv1_work"))
WORK.mkdir(parents=True, exist_ok=True)
GATE = WORK / ".kaggle_gate"
MIN_GAP, RATE_PAUSE = 1.5, 90.0

TIERS = {
    "rtx": {"enable_gpu": True, "enable_internet": False, "machine_shape": "NvidiaRtxPro6000",
            "competition_sources": ["generalist-gaming-agent"]},
    # L4 x4 (4 x 24 GB = 96 GB): machine_shape "NvidiaL4" + the gemma grant; "NvidiaL4X4" does not exist (QL-A18).
    "l4x4": {"enable_gpu": True, "enable_internet": False, "machine_shape": "NvidiaL4",
             "competition_sources": ["gemma-4-developer-agent"]},
    "cpu": {"enable_gpu": False, "enable_internet": True, "competition_sources": []},
}


def _accounts() -> dict:
    p = os.environ.get("QV1_SECRETS")
    if not p or not Path(p).exists():
        raise SystemExit("QV1_SECRETS not set / missing: refuse to run with 0 accounts (QL-A57)")
    d = json.load(open(p))
    return {a["alias"]: a for a in d["kaggle"]}


def anon(text: str) -> str:
    for al, a in _accounts().items():
        text = re.sub(re.escape(a["user"]), al, text, flags=re.I)
    return text


def real(ref: str) -> str:
    """alias/slug -> user/slug for the CLI."""
    al, _, slug = ref.partition("/")
    return f"{_accounts()[al]['user']}/{slug}" if slug else _accounts()[al]["user"]


def _gate():
    with open(GATE, "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        try:
            nxt = float(f.read() or 0)
        except ValueError:
            nxt = 0.0
        now = time.time()
        if nxt > now:
            time.sleep(nxt - now)
        f.seek(0), f.truncate(), f.write(str(time.time() + MIN_GAP))


def _pause_all(sec: float):
    with open(GATE, "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0), f.truncate(), f.write(str(time.time() + sec))


def kg(alias: str, *args: str, timeout: int = 300) -> tuple[int, str]:
    a = _accounts()[alias]
    env = dict(os.environ, KAGGLE_USERNAME=a["user"], KAGGLE_API_TOKEN=a["token"])
    env.pop("KAGGLE_KEY", None)
    _gate()
    try:
        r = subprocess.run(["kaggle", *args], env=env, capture_output=True, text=True, timeout=timeout)
        out, rc = (r.stdout or "") + (r.stderr or ""), r.returncode
    except subprocess.TimeoutExpired:
        out, rc = "TIMEOUT", 124
    if re.search(r"429|rate.?limit|Too Many Requests", out, re.I):
        _pause_all(RATE_PAUSE)
    return rc, anon(out)


STATUS_BLOCK = WORK / ".status_block_until"


def status(ref: str) -> str:
    """UNKNOWN never means failure: callers must only re-poll (HMM-OPS-12). After a rate limit the status endpoint
    is not called for 15 min (QL-B10)."""
    if STATUS_BLOCK.exists() and float(STATUS_BLOCK.read_text() or 0) > time.time():
        return "UNKNOWN"
    al = ref.split("/")[0]
    rc, out = kg(al, "kernels", "status", real(ref))
    if re.search(r"rate limit", out, re.I):
        STATUS_BLOCK.write_text(str(time.time() + 900))
        return "UNKNOWN"
    m = re.search(r'has status "(?:KernelWorkerStatus\.)?([A-Za-z_]+)"', out)
    return m.group(1).upper() if m else "UNKNOWN"


def classify_push(out: str) -> str:
    if re.search(r"not valid|invalid .*source", out, re.I):
        return "config"
    if "successfully pushed" in out.lower():
        return "ok"
    if re.search(r"maximum batch gpu session", out, re.I):
        return "gpu_limit"
    if re.search(r"maximum batch cpu session", out, re.I):
        return "cpu_limit"   # slot full, not a failed attempt: retry when a session ends
    if re.search(r"accept.*rules", out, re.I):
        return "no_rules"
    if re.search(r"429|rate.?limit", out, re.I):
        return "rate"
    if re.search(r"quota", out, re.I):
        return "quota"
    return "transient"


def build(alias: str, slug: str, script: str, tier: str, kernel_sources=(), dataset_sources=(),
          env: dict | None = None) -> Path:
    """Write a kernel dir. `script` is python source; `env` is prepended as os.environ settings."""
    assert tier in TIERS
    kd = WORK / "k" / slug
    kd.mkdir(parents=True, exist_ok=True)
    head = "import os\n" + "".join(f"os.environ[{k!r}]={str(v)!r}\n" for k, v in (env or {}).items())
    code = head + script
    assert len(code.encode()) < 900_000, "script too large (HMM-OPS-09)"
    compile(code, slug, "exec")
    (kd / f"{slug}.py").write_text(code)
    meta = {"id": real(f"{alias}/{slug}"), "title": slug, "code_file": f"{slug}.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_tpu": False,
            "dataset_sources": list(dataset_sources),
            "kernel_sources": [real(k) for k in kernel_sources], "model_sources": [], **TIERS[tier]}
    t = TIERS[tier]
    assert meta["competition_sources"] == t["competition_sources"] and meta["enable_internet"] == t["enable_internet"]
    (kd / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    return kd


def push(alias: str, kd: Path) -> tuple[str, str]:
    rc, out = kg(alias, "kernels", "push", "-p", str(kd), timeout=600)
    return classify_push(out), out.strip()[-400:]


def output(ref: str, dest: Path, pattern: str | None = None) -> str:
    dest.mkdir(parents=True, exist_ok=True)
    args = ["kernels", "output", real(ref), "-p", str(dest), "-o"]
    if pattern:
        args += ["--file-pattern", pattern]
    rc, out = kg(ref.split("/")[0], *args, timeout=1800)
    for p in dest.rglob("*"):  # anonymise downloaded text files (QL-A55)
        if p.is_file() and p.suffix in {".log", ".txt", ".json", ".jsonl", ".csv", ".md"} and p.stat().st_size < 50_000_000:
            t = p.read_text(errors="ignore")
            a = anon(t)
            if a != t:
                p.write_text(a)
    return out


if __name__ == "__main__":
    import sys
    if sys.argv[1] == "status":
        print(status(sys.argv[2]))
    elif sys.argv[1] == "raw":
        print(kg(sys.argv[2], *sys.argv[3:])[1])


# ---------------------------------------------------------------- SDK calls (status with session id, cancel)
def _client(alias: str):
    from kagglesdk import KaggleClient
    return KaggleClient(api_token=_accounts()[alias]["token"])


def sdk_status(ref: str) -> str:
    """QUEUED / RUNNING / COMPLETE / ERROR / CANCEL... ; UNKNOWN on any API problem (never destructive)."""
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelSessionStatusRequest
    if STATUS_BLOCK.exists() and float(STATUS_BLOCK.read_text() or 0) > time.time():
        return "UNKNOWN"   # QL-B10: no status call for 15 min after a rate limit
    al, slug = ref.split("/")
    _gate()
    try:
        q = ApiGetKernelSessionStatusRequest(); q.user_name = real(ref).split("/")[0]; q.kernel_slug = slug
        r = _client(al).kernels.kernels_api_client.get_kernel_session_status(q)
        k = str(r.status).split(".")[-1].upper()
        return "QUEUED" if k.startswith("NEW") else k
    except Exception as e:
        if re.search(r"429|rate", str(e), re.I):
            STATUS_BLOCK.write_text(str(time.time() + 900)); _pause_all(RATE_PAUSE)
        return "UNKNOWN"


def session_id(ref: str) -> int | None:
    """Latest session id, read from the DownloadKernelOutput redirect (works while QUEUED; HMM gpu_dispatch)."""
    from kagglesdk.kernels.types.kernels_api_service import ApiDownloadKernelOutputRequest
    al, slug = ref.split("/")
    _gate()
    try:
        c = _client(al)
        q = ApiDownloadKernelOutputRequest(); q.owner_slug = real(ref).split("/")[0]; q.kernel_slug = slug
        http = c._http_client; http._init_session()
        req = http._prepare_request("kernels.KernelsApiService", "DownloadKernelOutput", q)
        r = http._session.send(req, allow_redirects=False, timeout=60)
        m = re.search(r"download_zip/(\d+)", r.headers.get("Location", ""))
        return int(m.group(1)) if m else None
    except Exception:
        return None


def cancel(ref: str) -> str:
    """Cancel the latest session of `ref`. Only gpu_policy calls this, and only for a session it saw QUEUED."""
    from kagglesdk.kernels.types.kernels_api_service import ApiCancelKernelSessionRequest
    sid = session_id(ref)
    if not sid:
        return "no_session_id"
    _gate()
    q = ApiCancelKernelSessionRequest(); q.kernel_session_id = int(sid)
    return _client(ref.split("/")[0]).kernels.kernels_api_client.cancel_kernel_session(q).error_message or "ok"


def wrap_gpu(body_path: str) -> str:
    """Self-contained GPU kernel source: gpu_guard + multi_gpu + body. The body must keep all run-time work under
    `if __name__ == "__main__":` because multi_gpu spawns workers that re-import the main module."""
    kd = Path(__file__).parent / "kernels"
    parts = [(kd / "gpu_guard.py").read_text(), (kd / "multi_gpu.py").read_text(), Path(body_path).read_text()]
    code = "\n\n".join(parts)
    assert 'if __name__ == "__main__":' in parts[2], "GPU body must guard run-time code (spawn re-imports main)"
    return code


def log_tail(ref: str, nbytes: int = 4000) -> str:
    """Persisted session log (tail), via SDK. Empty string on any problem. Anonymised."""
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
    al, slug = ref.split("/")
    _gate()
    try:
        q = ApiListKernelSessionOutputRequest(); q.user_name = real(ref).split("/")[0]; q.kernel_slug = slug
        t = _client(al).kernels.kernels_api_client.list_kernel_session_output(q).log or ""
        return anon(t[-nbytes:])
    except Exception:
        return ""


def error_kind(ref: str) -> str:
    """Classify a terminal ERROR from its log: 'no_gpu' (T4 fallback / guard exit 97 -> infra, re-push),
    'code' (traceback or non-zero after GPU_OK -> stop), or 'unknown' (surface to operator). HMM A-policy."""
    t = log_tail(ref)
    if re.search(r"\bNO_GPU\b", t):
        return "no_gpu"
    if re.search(r"Traceback \(most recent call last\)|\bError\b|non-zero exit", t):
        return "code"
    return "unknown"
