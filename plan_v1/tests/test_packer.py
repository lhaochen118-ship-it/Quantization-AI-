"""W1-02 packer / byte-ledger tests. Run: cd plan_v1 && python3 -m pytest -q tests"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "code"))
import numpy as np
import pytest
from qv1.pack import pack_bits, unpack_bits, serialize, deserialize, quant_int, dequant_int, quant_fp4, dequant_fp4, E4M3
from qv1.ledger import ByteLedger

rng = np.random.default_rng(0)


@pytest.mark.parametrize("bits", [2, 3, 4, 8])
def test_bit_roundtrip(bits):
    for n in (1, 7, 128, 1000, 4097):
        c = rng.integers(0, 1 << bits, n)
        buf = pack_bits(c, bits)
        assert len(buf) == -(-n * bits // 8)
        assert np.array_equal(unpack_bits(buf, bits, n), c)


@pytest.mark.parametrize("bits,g", [(2, 64), (3, 128), (4, 128), (4, 32), (8, 128)])
def test_int_serialize_roundtrip_and_bytes(bits, g):
    W = rng.standard_t(4, size=(256, 512)).astype(np.float32)
    blob, row = serialize("w", W, "int", bits, g)
    hdr, Wd = deserialize(blob)
    codes, scale, zero = quant_int(W, bits, g)
    assert np.array_equal(Wd, dequant_int(codes, scale, zero, W.shape))  # decode == in-memory fake quant, bit-exact
    n, ng = W.size, W.size // g
    expect = -(-n * bits // 8) + 2 * ng + (-(-ng * bits // 8)) + row["header_bytes"]
    assert row["total_bytes"] == expect == len(blob)
    nominal = bits + (16 + bits) / g
    assert abs(row["eff_bpw"] - nominal) < 0.01  # header amortised over 131k params


def test_known_bpw_values():
    W = np.zeros((4096, 4096), np.float32) + rng.normal(size=(4096, 4096)).astype(np.float32)
    _, r4 = serialize("w", W, "int", 4, 128)
    assert abs(r4["eff_bpw"] - 4.15625) < 1e-3
    _, r2 = serialize("w", W, "int", 2, 64)
    assert abs(r2["eff_bpw"] - (2 + 18 / 64)) < 1e-3


@pytest.mark.parametrize("fmt,bpw", [("mxfp4", 4 + 8 / 32), ("nvfp4", 4 + 8 / 16)])
def test_fp4_roundtrip(fmt, bpw):
    W = rng.normal(size=(512, 1024)).astype(np.float32) * 0.02  # header (~100 B) must be amortised
    W[0, 0] = 0.9  # outlier
    blob, row = serialize("w", W, fmt)
    _, Wd = deserialize(blob)
    codes, _, scale, _ = quant_fp4(W, fmt)
    assert np.allclose(Wd, dequant_fp4(codes, scale, W.shape), rtol=0, atol=1e-7)
    assert abs(row["eff_bpw"] - bpw) < 0.02
    rel = np.linalg.norm(Wd - W) / np.linalg.norm(W)
    assert rel < 0.2


def test_e4m3_table():
    assert np.nanmax(E4M3) == 448.0 and np.isnan(E4M3).sum() == 2


def test_bf16_sidecar_and_parity():
    W = rng.normal(size=(64, 128)).astype(np.float32)
    a, b = ByteLedger("a"), ByteLedger("b")
    a.add(serialize("w", W, "int", 4, 128)[1])
    b.add(serialize("w", W, "int", 4, 64)[1])
    ok, diff = a.parity(b)
    assert not ok and diff > 0.01  # g64 vs g128 differs by 0.156 bpw: must be rejected
    _, rb = serialize("w", W, "bf16")
    assert rb["raw_bytes"] == W.size * 2
    a.add_sidecar("outliers", 100, "fp16")
    assert a.total_bytes == sum(r["total_bytes"] for r in a.rows)


def test_illegal_group_rejected():
    with pytest.raises(AssertionError):
        quant_int(np.zeros((4, 100), np.float32), 4, 128)
