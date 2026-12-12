"""Byte ledger (W1-02). Aggregates serialize() rows; effective bpw counts every byte (codes, scales, zeros,
padding, headers, sidecars, unquantized tensors). Comparisons with > 0.01 bpw mismatch are rejected unless
reported as a Pareto curve (plan gate)."""
from __future__ import annotations

import csv

TOL_BPW = 0.01


class ByteLedger:
    def __init__(self, label: str):
        self.label, self.rows = label, []

    def add(self, row: dict):
        self.rows.append(row)

    def add_sidecar(self, name: str, nbytes: int, kind: str):
        """unquantized tensors, high-precision outliers, low-rank adapters, carries..."""
        self.rows.append({"name": name, "fmt": f"sidecar:{kind}", "n_params": 0, "total_bytes": nbytes, "eff_bpw": 0})

    @property
    def total_bytes(self) -> int:
        return sum(r["total_bytes"] for r in self.rows)

    @property
    def n_params(self) -> int:
        return sum(r["n_params"] for r in self.rows)

    @property
    def eff_bpw(self) -> float:
        return self.total_bytes * 8 / max(self.n_params, 1)

    def parity(self, other: "ByteLedger", tol: float = TOL_BPW) -> tuple[bool, float]:
        assert self.n_params == other.n_params, "ledgers cover different parameter sets"
        diff = abs(self.eff_bpw - other.eff_bpw)
        return diff <= tol, diff

    def to_csv(self, path: str):
        keys = sorted({k for r in self.rows for k in r})
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(self.rows)
