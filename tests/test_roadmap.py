"""Regression tests for the post-review roadmap features."""

from __future__ import annotations

import pytest

from mnimost.frontend import CompileError, compile_source
from mnimost.ir import execute
from mnimost.llama_synth import encode_prompt_tokens, run_model, synthesize


def _machine(prog, args, dtype="float32"):
    model, tok, layout, circuit, meta = synthesize(prog, dtype=dtype)
    model.eval()
    oracle = execute(prog, args, max_cycles=2000)
    S = meta["num_slots"]
    ret, frames, gen = run_model(
        model, tok, meta, list(args), max_new_tokens=(oracle.cycles + 2) * S + 4
    )
    assert ret == oracle.return_value, (args, ret, oracle.return_value)
    assert len(frames) == oracle.cycles, (args, len(frames), oracle.cycles)
    assert frames[-1][0] == meta["halt"]
    assert gen and gen[-1] == 1
    return oracle, frames, gen, meta


def test_16bit_pc_metadata_and_prompt_framing():
    prog = compile_source("def ret42():\n    return 42\n", name="pc16")
    assert prog.num_slots == 4 + 2 * prog.num_regs + 2 * prog.ram_size
    model, tok, layout, circuit, meta = synthesize(prog, dtype="float32")
    model.eval()
    assert meta["halt"] == 0xFFFF
    assert meta["pc_bytes"] == 2
    prompt = encode_prompt_tokens(meta, [])
    assert len(prompt) == meta["num_slots"] + 1  # BOS + one token per slot
    oracle, frames, gen, meta = _machine(prog, [])
    assert oracle.return_value == 42
    assert frames[-1][0] == 0xFFFF


def test_boolops_not_and_or_and_bool_constants():
    src = """
def f(a, b):
    return ((a and b) | ((not a) << 1) | ((a or b) << 2)) & 255
"""
    prog = compile_source(src, name="boolops")
    for a, b in [(0, 0), (0, 5), (3, 5), (255, 1)]:
        tb = int(bool(a)); bb = int(bool(b))
        exp = ((tb and bb) | (((not tb) & 1) << 1) | ((tb or bb) << 2)) & 0xFF
        assert execute(prog, [a, b]).return_value == exp
    _machine(prog, [3, 5])

    p2 = compile_source("def g():\n    return (True and not False) and (False or True)\n", name="boolconst")
    assert execute(p2, []).return_value == 1


def test_u8_multiply_shift_add_and_augassign():
    prog = compile_source("def mul(a, b):\n    return a * b\n", name="mul")
    for a, b in [(0, 255), (7, 13), (9, 9), (17, 17), (255, 255)]:
        assert execute(prog, [a, b], max_cycles=1000).return_value == (a * b) & 0xFF
    _machine(prog, [7, 13])

    p2 = compile_source("def mul2(a, b):\n    x = a\n    x *= b\n    return x\n", name="mul2")
    assert execute(p2, [9, 9], max_cycles=1000).return_value == 81


def test_break_and_continue_lowering():
    brk_src = """
def brk(n):
    s = 0
    i = 0
    while i < n:
        i = i + 1
        if i == 3:
            break
        s = s + i
    return s
"""
    p = compile_source(brk_src, name="brk")
    assert execute(p, [10]).return_value == 3
    _machine(p, [10])

    cont_src = """
def cont(n):
    s = 0
    i = 0
    while i < n:
        i = i + 1
        if (i & 1) == 0:
            continue
        s = s + i
    return s
"""
    p2 = compile_source(cont_src, name="cont")
    assert execute(p2, [6]).return_value == 1 + 3 + 5
    _machine(p2, [6])

    with pytest.raises(CompileError):
        compile_source("def f():\n    break\n    return 0\n")
    with pytest.raises(CompileError):
        compile_source("def f():\n    continue\n    return 0\n")


def test_float16_end_to_end_control_flow():
    src = """
def tri(n):
    s = 0
    i = 1
    while i <= n:
        s = s + i
        i = i + 1
    return s
"""
    prog = compile_source(src, name="tri")
    oracle = execute(prog, [4])
    assert oracle.return_value == 10
    _machine(prog, [4], dtype="float16")
