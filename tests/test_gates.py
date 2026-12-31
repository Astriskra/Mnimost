# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
"""Verify dual-rail boolean and arithmetic primitives through real Llama modules."""

from __future__ import annotations

import itertools
import random

import pytest
import torch
from transformers import LlamaConfig
from transformers.models.llama.modeling_llama import LlamaMLP, LlamaRMSNorm

from mnimost.primitives import (
    LayeredCircuit,
    MLPBuilder,
    Rail,
    less_than_bit,
    mux_bits,
    ripple_add,
    subtract_bits,
)

DTYPES = [torch.float32, torch.float16]
SCALE = 32.0
TOL = 1e-3


def _initial_residual(H: int, pair_bits: dict[int, int], dtype: torch.dtype) -> torch.Tensor:
    """Build raw dual-rail residual: every inactive pair is (0, 1)."""

    x = torch.empty(1, 1, H, dtype=torch.float32)
    for p in range(H // 2):
        b = int(pair_bits.get(p, 0))
        x[0, 0, 2 * p] = float(b)
        x[0, 0, 2 * p + 1] = float(1 - b)
    return x.to(dtype)


def _apply_real_mlp(x: torch.Tensor, gate: torch.Tensor, up: torch.Tensor, down: torch.Tensor, dtype: torch.dtype):
    H = x.shape[-1]
    norm = LlamaRMSNorm(H, eps=1e-6).to(dtype)
    with torch.no_grad():
        norm.weight.fill_(1.0)
    mlp = LlamaMLP(
        LlamaConfig(hidden_size=H, intermediate_size=gate.shape[0], hidden_act="silu", mlp_bias=False)
    ).to(dtype)
    with torch.no_grad():
        mlp.gate_proj.weight.copy_(gate.to(dtype))
        mlp.up_proj.weight.copy_(up.to(dtype))
        mlp.down_proj.weight.copy_(down.to(dtype))
        return x + mlp(norm(x))


def _run_single_stage(builder: MLPBuilder, pair_bits: dict[int, int], dtype: torch.dtype):
    H = builder.hidden_size
    x = _initial_residual(H, pair_bits, dtype)
    gate, up, down = builder.build_weights()
    y = _apply_real_mlp(x, gate, up, down, dtype)
    return x, y


def _run_layered(circuit: LayeredCircuit, pair_bits: dict[int, int], dtype: torch.dtype):
    H = circuit.hidden_size
    x = _initial_residual(H, pair_bits, dtype)
    for st in circuit.stages:
        gate = st["gate"]
        up = st["up"]
        down = st["down"]
        x = _apply_real_mlp(x, gate, up, down, dtype)
    return x


@pytest.mark.parametrize("dtype", DTYPES)
def test_boolean_gates_in_real_llama_mlp(dtype):
    H = 64
    inputs = {"a": Rail(0, 1), "b": Rail(2, 3), "sel": Rail(4, 5)}
    names = ["not", "and", "or", "xor", "mux", "copy"]
    b = MLPBuilder(H, inputs, scale=SCALE)
    for i, name in enumerate(names):
        out = b.output_rail(name, 3 + i)
    b.gate_not("not", "a")
    b.gate_and("and", "a", "b")
    b.gate_or("or", "a", "b")
    b.gate_xor("xor", "a", "b")
    b.gate_mux("mux", "sel", "a", "b")
    b.gate_copy("copy", "a")

    for a, bb, sel in itertools.product([0, 1], repeat=3):
        pair_bits = {0: a, 1: bb, 2: sel}
        _, y = _run_single_stage(b, pair_bits, dtype)
        expected = {
            "not": 1 - a,
            "and": a & bb,
            "or": a | bb,
            "xor": a ^ bb,
            "mux": a if sel else bb,
            "copy": a,
        }
        for name in names:
            r = b._outputs[name]
            got_pos = float(y[0, 0, r.pos])
            got_neg = float(y[0, 0, r.neg])
            exp = float(expected[name])
            assert abs(got_pos - exp) < TOL, (dtype, name, a, bb, sel, got_pos, exp)
            assert abs(got_neg - (1.0 - exp)) < TOL, (dtype, name, a, bb, sel, got_neg, 1.0 - exp)


@pytest.mark.parametrize("dtype", DTYPES)
def test_8bit_alu_in_real_llama_mlp(dtype):
    H = 256
    signals = {"const1": Rail(0, 1), "const0": Rail(2, 3)}
    for i in range(8):
        signals[f"a{i}"] = Rail(4 + 2 * i, 4 + 2 * i + 1)
        signals[f"b{i}"] = Rail(20 + 2 * i, 20 + 2 * i + 1)
    c = LayeredCircuit(H, signals, first_free_pair=18, scale=SCALE)
    a_bits = [f"a{i}" for i in range(8)]
    b_bits = [f"b{i}" for i in range(8)]
    sums, carry = ripple_add(c, "s", a_bits, b_bits, width=8, need_sum=True, need_carry=True)
    diffs = subtract_bits(c, "d", a_bits, b_bits, width=8)
    lt = less_than_bit(c, "lt", a_bits, b_bits, width=8)
    muxed = mux_bits(c, "m", "a0", a_bits, b_bits, width=8)
    c.finalize(H)

    random.seed(1234)
    cases = [(0, 0), (1, 0), (0, 1), (7, 3), (3, 7), (255, 255), (255, 0), (0, 255),
             (127, 128), (128, 127), (200, 55), (55, 200)]
    cases += [(random.randrange(256), random.randrange(256)) for _ in range(10)]

    for a, bb in cases:
        pair_bits = {0: 1, 1: 0}
        for i in range(8):
            pair_bits[2 + i] = (a >> i) & 1
            pair_bits[10 + i] = (bb >> i) & 1
        x = _run_layered(c, pair_bits, dtype)

        def bit(name: str) -> float:
            r = c.available[name]
            return float(x[0, 0, r.pos])

        total = a + bb
        for i in range(8):
            assert abs(bit(sums[i]) - ((total >> i) & 1)) < TOL, (dtype, "ADD", a, bb, i, bit(sums[i]))
        assert abs(bit(carry) - ((total >> 8) & 1)) < TOL, (dtype, "CARRY", a, bb, bit(carry))

        diff = (a - bb) & 0xFF
        for i in range(8):
            assert abs(bit(diffs[i]) - ((diff >> i) & 1)) < TOL, (dtype, "SUB", a, bb, i, bit(diffs[i]))

        assert abs(bit(lt) - (1 if a < bb else 0)) < TOL, (dtype, "LT", a, bb, bit(lt))

        selected = a if (a & 1) else bb
        for i in range(8):
            assert abs(bit(muxed[i]) - ((selected >> i) & 1)) < TOL, (dtype, "MUX", a, bb, i, bit(muxed[i]))
