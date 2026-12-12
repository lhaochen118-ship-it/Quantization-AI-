"""W1-02 SDV state invariants. Run: cd plan_v1 && python3 -m pytest -q tests/sdv_state_tests.py"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "code"))
import torch
import pytest
from qv1.sdv import sdv_quantize, SDVCache, kv_bytes

torch.manual_seed(0)
H, d, g = 4, 64, 32


def rnd(T, seed):
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(H, T, d, generator=gen) * torch.linspace(0.5, 4, d)


@pytest.mark.parametrize("bits", [2, 3, 4])
def test_identity_and_no_saturation(bits):
    V = rnd(300, 1).double()
    deq, codes, mn, sc, e, E, nsat = sdv_quantize(V, bits, g, 1.0)
    a = torch.softmax(torch.randn(H, 300, dtype=torch.float64), -1)
    lhs = torch.einsum("ht,htd->hd", a, deq.double() - V)
    rhs = torch.einsum("ht,htd->hd", a[:, 1:] - a[:, :-1], E[:, :-1].double()) - a[:, -1:] * E[:, -1].double()
    assert torch.allclose(lhs, rhs, atol=1e-5)
    assert nsat == 0


def test_beta0_is_rtn():
    V = rnd(50, 2)
    d0 = sdv_quantize(V, 3, g, 0.0)[0]
    for t in range(50):
        assert torch.equal(d0[:, t], sdv_quantize(V[:, t:t + 1], 3, g, 1.0)[0][:, 0])


def test_reset_per_request_and_isolation():
    c = SDVCache(H, d, 2, g, 1.0)
    A, B = rnd(40, 3), rnd(40, 4)
    c.new("A"); c.append("A", A)
    c.new("B"); c.append("B", B)
    ref = SDVCache(H, d, 2, g, 1.0); ref.new("B"); ref.append("B", B)
    assert torch.equal(c.codes("B"), ref.codes("B"))  # no carry leakage from A into B
    carryB = c.seqs["B"]["carry"].clone()
    c.append("A", rnd(5, 5))
    assert torch.equal(c.seqs["B"]["carry"], carryB)  # request isolation
    c.reset("A"); c.append("A", A)
    assert torch.equal(c.codes("A"), sdv_quantize(A, 2, g, 1.0)[1])  # reset == fresh


def test_batch_order_and_interleaving_invariance():
    seqs = {s: rnd(60, i) for i, s in enumerate("abc")}
    c1 = SDVCache(H, d, 3, g, 0.7)
    for s in "abc": c1.new(s)
    for s in "abc": c1.append(s, seqs[s])
    c2 = SDVCache(H, d, 3, g, 0.7)
    for s in "cab": c2.new(s)
    for lo in range(0, 60, 7):  # interleaved chunked prefill / decode in a different batch order
        for s in "bca":
            c2.append(s, seqs[s][:, lo:lo + 7])
    for s in "abc":
        assert torch.equal(c1.codes(s), c2.codes(s))
        assert torch.equal(c1.values(s), c2.values(s))


def test_fork_copy_on_write():
    c = SDVCache(H, d, 2, g, 1.0)
    P, X, Y = rnd(30, 7), rnd(10, 8), rnd(10, 9)
    c.new("A"); c.append("A", P)
    c.fork("A", "B")
    c.append("A", X); c.append("B", Y)
    assert torch.equal(c.codes("A")[:, :30], c.codes("B")[:, :30])
    full = SDVCache(H, d, 2, g, 1.0); full.new("Z"); full.append("Z", torch.cat([P, Y], 1))
    assert torch.equal(c.codes("B"), full.codes("Z"))  # beam continuation == fresh full sequence
    assert torch.equal(c.codes("A")[:, 30:], sdv_quantize(X, 2, g, 1.0, carry=sdv_quantize(P, 2, g, 1.0)[4])[1])


def test_prefix_cache_reuse():
    c = SDVCache(H, d, 4, g, torch.tensor([0.0, 0.5, 0.9, 1.0]))
    P, S = rnd(25, 10), rnd(12, 11)
    c.new("p"); c.append("p", P); c.register_prefix("sys", "p")
    c.new("q", prefix="sys"); c.append("q", S)
    ref = SDVCache(H, d, 4, g, torch.tensor([0.0, 0.5, 0.9, 1.0])); ref.new("r"); ref.append("r", torch.cat([P, S], 1))
    assert torch.equal(c.codes("q"), ref.codes("r"))
    c.append("p", S * 2)  # mutating the owner after registration must not change the prefix
    c.new("q2", prefix="sys"); c.append("q2", S)
    assert torch.equal(c.codes("q2"), ref.codes("r"))


def test_bytes_exact():
    c = SDVCache(H, d, 3, g, 1.0); c.new("A"); c.append("A", rnd(17, 12))
    kb = kv_bytes(17, H, d, 3, g)
    assert c.serialized_bytes("A") == kb["total_bytes"]
    assert abs(kb["eff_bits_per_value"] - (3 + 32 / g)) < 1e-9


def test_shuffled_order_control_runs():
    V = rnd(40, 13)
    perm = torch.randperm(40).tolist()
    deq = sdv_quantize(V, 2, g, 1.0, order=perm)[0]
    assert deq.shape == V.shape and torch.isfinite(deq).all()
