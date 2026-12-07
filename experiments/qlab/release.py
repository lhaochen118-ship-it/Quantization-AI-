# release.py — freeze a tested snapshot of qlab.py + jobs.py for the orchestrator.
# Usage: python3 release.py [dest_dir]   (default: ./release). Runs the full test suite first; on any
# failure nothing is copied. The orchestrator/build_jobs only ever read the release directory.
import hashlib, os, shutil, subprocess, sys, time, ast

HERE = os.path.dirname(os.path.abspath(__file__))
dest = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "release")
for f in ("qlab.py", "jobs.py"):
    ast.parse(open(os.path.join(HERE, f)).read())
r = subprocess.run([sys.executable, os.path.join(HERE, "test_qlab.py")], capture_output=True, text=True)
if r.returncode != 0 or "ALL TESTS PASSED" not in r.stdout:
    print(r.stdout[-3000:], r.stderr[-3000:])
    sys.exit("TESTS FAILED: release not updated")
tmp = dest + ".tmp"
shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
h = hashlib.sha256()
for f in ("qlab.py", "jobs.py"):
    shutil.copy2(os.path.join(HERE, f), os.path.join(tmp, f))
    h.update(open(os.path.join(HERE, f), "rb").read())
# plan gate: every job of plan.json must build into a parseable script whose CFG evaluates to the job's cfg
import json
sys.path.insert(0, HERE)
os.environ["QLAB_SRC_DIR"] = tmp
open(os.path.join(tmp, "RELEASE_OK"), "w").write("candidate\n")
from build_jobs import build_source
plan_f = os.path.join(HERE, "plan.json")
for job in (json.load(open(plan_f)) if os.path.exists(plan_f) else []):
    tree = ast.parse(build_source(job["cfg"]))
    node = [n for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "CFG"]
    got = eval(compile(ast.Expression(node[0].value), "cfg", "eval"), {"json": json})
    if len(node) != 1 or got != job["cfg"]:
        sys.exit(f"PLAN GATE FAILED for {job['id']}: release not updated")
with open(os.path.join(tmp, "RELEASE_OK"), "w") as fh:
    fh.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} sha256={h.hexdigest()}\n")
shutil.rmtree(dest, ignore_errors=True); os.replace(tmp, dest)
print("released", open(os.path.join(dest, "RELEASE_OK")).read().strip())
