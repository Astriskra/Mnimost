"""Regression tests for IR-vs-machine semantic divergences found in review."""

from __future__ import annotations

import pytest

from mnimost.frontend import CompileError, compile_source
from mnimost.ir import Instr, Program, execute
from mnimost.llama_synth import decode_generated, run_model, synthesize


def _model(prog, name):
    model, tok, layout, circuit, meta = synthesize(prog, dtype="float32")
    model.eval()
    return model, tok, layout, circuit, meta


def _compare(prog, model, tok, meta, args):
    oracle = execute(prog, args, max_cycles=2000)
    S = meta["num_slots"]
    ret, frames, gen = run_model(
        model, tok, meta, list(args), max_new_tokens=(oracle.cycles + 2) * S + 4
    )
    assert ret == oracle.return_value
    assert len(frames) == oracle.cycles
    assert frames[-1][0] == meta["halt"]
    assert frames[-1][1] == oracle.return_value
    assert frames[-1][1 + meta["num_regs"] :] == oracle.memory
    assert gen and gen[-1] == 1


def test_trailing_while_fallthrough_halts():
    prog = compile_source(
        """
def f(n):
    while n:
        n = n - 1
""",
        name="trailing_while",
    )
    # BR_IF false target is halt_pc == len(code); the machine must treat it as halt.
    assert prog.code[0].op == "BR_IF" and prog.code[0].c == prog.halt_pc
    model, tok, layout, circuit, meta = _model(prog, "trailing_while")
    for n in (0, 1, 2):
        oracle = execute(prog, [n])
        assert oracle.return_value == 0
        _compare(prog, model, tok, meta, [n])


def test_br_if_uses_whole_register_truthiness():
    prog = compile_source(
        """
def g(x):
    if x:
        return 1
    return 0
""",
        name="br_truthy",
    )
    model, tok, layout, circuit, meta = _model(prog, "br_truthy")
    for x in (0, 1, 2, 4, 128, 255):
        oracle = execute(prog, [x])
        assert oracle.return_value == (1 if x != 0 else 0)
        _compare(prog, model, tok, meta, [x])


def test_array_initializers_are_emitted_into_ram():
    prog = compile_source(
        """
def h():
    a = [1, 2, 3]
    return a[1]
""",
        name="arr_init",
    )
    oracle = execute(prog, [])
    assert oracle.return_value == 2
    assert oracle.memory == [1, 2, 3, 0]
    model, tok, layout, circuit, meta = _model(prog, "arr_init")
    _compare(prog, model, tok, meta, [])

    prog2 = compile_source(
        """
def h2():
    a = [7] * 4
    return a[2]
""",
        name="arr_rep",
    )
    oracle2 = execute(prog2, [])
    assert oracle2.return_value == 7
    assert oracle2.memory == [7, 7, 7, 7]


def test_frontend_rejects_silent_miscompilation_forms():
    with pytest.raises(CompileError):
        compile_source("def f(n):\n    a = [0] * (n + 1)\n    return a[0]\n")
    with pytest.raises(CompileError):
        compile_source("def f():\n    foo(1)\n    return 0\n")
    with pytest.raises(CompileError):
        compile_source("def f(n):\n    while n:\n        n = n - 1\n    else:\n        n = 3\n    return n\n")
    # print remains an accepted no-op
    p = compile_source("def f():\n    print(1)\n    return 7\n")
    assert execute(p, []).return_value == 7

    # undefined augmented assignment must be CompileError, not TypeError
    with pytest.raises(CompileError):
        compile_source("def f():\n    x += 1\n    return x\n")


def test_program_default_num_slots_matches_backend():
    prog = Program("p", num_regs=3, num_inputs=1, entry=0, code=[Instr("RET", None, 0)], halt_pc=1, ram_size=8)
    assert prog.num_slots == 4 + 2 * 3 + 2 * 8


def test_decode_generated_fractional_frame_diagnostic():
    meta = {"num_slots": 4, "num_regs": 1, "ram_size": 0, "token_id_base": 3}
    # 3 tokens is a partial frame; first frame token pair encodes PC=1
    partial = [3 + 1, 3 + 0, 3 + 0]
    with pytest.raises(ValueError) as exc:
        decode_generated(meta, 0, partial)
    msg = str(exc.value)
    assert "float32" in msg and "last_complete_pc" in msg


def test_pad_token_consistent_between_config_and_tokenizer():
    prog = compile_source("def f():\n    return 0\n", name="pad_check")
    model, tok, layout, circuit, meta = _model(prog, "pad_check")
    assert model.config.pad_token_id == 2
    assert tok.pad_token_id == 2
