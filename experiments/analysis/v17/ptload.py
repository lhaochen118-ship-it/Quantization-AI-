# ptload.py — read torch.save() zip files into numpy WITHOUT torch (for CPU containers where torch is missing).
# Supports tensors (incl. bfloat16 -> float32), dicts, lists, tuples and plain Python values. Read-only.
import pickle
import zipfile

import numpy as np

_DT = {"FloatStorage": np.float32, "DoubleStorage": np.float64, "HalfStorage": np.float16,
       "BFloat16Storage": "bf16", "LongStorage": np.int64, "IntStorage": np.int32, "ShortStorage": np.int16,
       "CharStorage": np.int8, "ByteStorage": np.uint8, "BoolStorage": np.bool_}


class _Storage:
    def __init__(self, kind):
        self.kind = kind


def _rebuild_tensor_v2(storage, offset, size, stride, *args):
    arr, dt = storage
    n = int(np.prod(size)) if len(size) else 1
    if len(size) == 0:
        return arr[offset].item() if dt != "bf16" else float(arr[offset])
    return np.lib.stride_tricks.as_strided(arr[offset:], shape=tuple(size),
                                           strides=tuple(s * arr.itemsize for s in stride)).copy() if n else \
        np.zeros(size, arr.dtype)


def load(path):
    zf = zipfile.ZipFile(path)
    names = zf.namelist()
    pkl = [n for n in names if n.endswith("data.pkl")][0]
    root = pkl[: -len("data.pkl")]
    cache = {}

    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            if name == "_rebuild_tensor_v2":
                return _rebuild_tensor_v2
            if name in _DT:
                return _Storage(name)
            if mod.startswith("torch") and name in ("_rebuild_parameter",):
                return lambda data, *a: data
            if mod == "collections" and name == "OrderedDict":
                import collections
                return collections.OrderedDict
            if mod.startswith("torch"):
                return lambda *a, **k: None
            return super().find_class(mod, name)

        def persistent_load(self, pid):
            _, st, key, _loc, _n = pid
            kind = st.kind if isinstance(st, _Storage) else str(st)
            dt = _DT.get(kind, np.float32)
            if key not in cache:
                raw = zf.read(f"{root}data/{key}")
                if dt == "bf16":
                    u = np.frombuffer(raw, np.uint16).astype(np.uint32) << 16
                    cache[key] = u.view(np.float32)
                else:
                    cache[key] = np.frombuffer(raw, dt)
            return (cache[key], dt)

    with zf.open(pkl) as f:
        return U(f).load()
