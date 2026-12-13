# Multi-GPU task pool for Kaggle kernels (owner rule 2026-12-13: use all 4 L4s / 96 GB, or the single RTX).
# One worker process per visible GPU; each pins itself with CUDA_VISIBLE_DEVICES before any CUDA call, so every
# worker sees one 24 GB L4 as cuda:0 and runs independent (model, config) tasks pulled from a shared queue
# (longest task first = good balance). Models that do not fit one GPU (> ~20 GB bf16 incl. activations) go to
# run_sharded(), which loads once with device_map="auto" across all GPUs.
# Results: worker returns a JSON-able dict per task -> /kaggle/working/mg_results/<task_id>.json (resume-safe:
# tasks whose result file exists are skipped, so a re-push after a cancel never redoes finished work).
import json, multiprocessing as mp, os, sys, time, traceback

OUT = os.environ.get("MG_OUT", "/kaggle/working/mg_results")


def gpu_count() -> int:
    try:
        import torch
        return torch.cuda.device_count()
    except Exception:
        return 0


def _loop(dev, q, worker, res_q):
    if dev is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(dev)   # before the first CUDA call in this process
    while True:
        t = q.get()
        if t is None:
            return
        t0 = time.time()
        try:
            r = worker(t)
            r = {"ok": True, "task": t, "dev": dev, "sec": round(time.time() - t0, 1), **(r or {})}
        except Exception:
            r = {"ok": False, "task": t, "dev": dev, "sec": round(time.time() - t0, 1),
                 "err": traceback.format_exc()[-2000:]}
        p = os.path.join(OUT, f"{t['id']}.json")
        with open(p + ".tmp", "w") as f:
            json.dump(r, f)
        os.replace(p + ".tmp", p)
        res_q.put((t["id"], r["ok"], dev, r["sec"]))
        print("MG_DONE", t["id"], "ok" if r["ok"] else "FAIL", f"dev={dev}", f"{r['sec']}s", flush=True)


def run_pool(tasks, worker, n_gpus=None):
    """tasks: list of dicts with unique 'id' and optional 'cost' (bigger first). worker(task)->dict must be a
    module-level function (spawn pickles it). Returns {id: ok}. n_gpus=0 runs serially in-process (CPU smoke)."""
    os.makedirs(OUT, exist_ok=True)
    ids = [t["id"] for t in tasks]
    assert len(ids) == len(set(ids)), "duplicate task ids"
    todo = [t for t in tasks if not os.path.exists(os.path.join(OUT, f"{t['id']}.json"))]
    todo.sort(key=lambda t: -float(t.get("cost", 1)))
    n = gpu_count() if n_gpus is None else n_gpus
    print("MG_START", f"gpus={n}", f"todo={len(todo)}/{len(tasks)}", flush=True)
    if n == 0:
        q, rq = _ListQ(todo + [None]), _ListQ([])
        _loop(None, q, worker, rq)
        return {i: ok for i, ok, *_ in rq.items}
    ctx = mp.get_context("spawn")
    q, rq = ctx.Queue(), ctx.Queue()
    for t in todo:
        q.put(t)
    for _ in range(n):
        q.put(None)
    ps = [ctx.Process(target=_loop, args=(d, q, worker, rq)) for d in range(n)]
    for p in ps:
        p.start()
    out = {}
    while len(out) < len(todo):
        if not any(p.is_alive() for p in ps) and rq.empty():
            break   # a worker died hard (OOM-kill); remaining tasks are reported missing, not hidden
        try:
            i, ok, *_ = rq.get(timeout=30)
            out[i] = ok
        except Exception:
            pass
    for p in ps:
        p.join()
    miss = [t["id"] for t in todo if t["id"] not in out]
    if miss:
        print("MG_MISSING", miss, flush=True)
    return out


def run_sharded(load_and_run):
    """For a model too big for one 24 GB L4: load_and_run(device_map='auto', max_memory=...) in this process."""
    import torch
    n = torch.cuda.device_count()
    mm = {i: f"{int(torch.cuda.get_device_properties(i).total_memory / 2**30) - 2}GiB" for i in range(n)}
    return load_and_run(device_map="auto", max_memory=mm)


class _ListQ:
    def __init__(self, items):
        self.items = list(items)

    def get(self, timeout=None):
        return self.items.pop(0)

    def put(self, x):
        self.items.append(x)
