"""Regression tests for the third review: wasm edge cases, stats, verify, cleanup."""

from __future__ import annotations

import subprocess
import sys

import pytest

from mnimost.cli import main as cli_main
from mnimost.frontend import compile_source
from mnimost.ir import execute
from mnimost.llama_synth import _make_config
from mnimost.verify import verify_program
from mnimost.wasm_frontend import WasmError, compile_wasm


def _uleb(n: int) -> bytes:
    out = []
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _sec(sid: int, payload: bytes) -> bytes:
    return bytes([sid]) + _uleb(len(payload)) + payload


def _module(types, func_types, exports, bodies, *, memory=False) -> bytes:
    out = b"\x00asm\x01\x00\x00\x00"
    tp = _uleb(len(types)) + b"".join(
        b"\x60" + _uleb(len(p)) + bytes(p) + _uleb(len(r)) + bytes(r)
        for p, r in types
    )
    out += _sec(1, tp)
    out += _sec(3, _uleb(len(func_types)) + b"".join(_uleb(x) for x in func_types))
    if memory:
        out += _sec(5, b"\x01\x00\x01")
    ep = _uleb(len(exports)) + b"".join(
        _uleb(len(n)) + n.encode() + b"\x00" + _uleb(idx) for n, idx in exports
    )
    out += _sec(7, ep)
    cp = _uleb(len(bodies)) + b"".join(_uleb(len(b)) + b for b in bodies)
    out += _sec(10, cp)
    return out


def test_wasm_function_br_if_preserves_fallthrough_stack():
    wasm = bytes.fromhex(
        "0061736d0100000001060160017f017f03020100070501016600000a0d010b00410720000d0041016a0b"
    )
    prog = compile_wasm(wasm, entry_name="f")
    assert execute(prog, [0]).return_value == 8
    assert execute(prog, [5]).return_value == 7


def test_wasm_bss_only_memory_defaults_to_256_and_warns(capsys):
    # f() -> i32: store 42 at 0, load it back; memory used with no data segment.
    body = bytes.fromhex("004100412a3a000041002d00000b")
    wasm = _module([([], [0x7F])], [0], [("f", 0)], [body], memory=True)
    prog = compile_wasm(wasm, entry_name="f")
    err = capsys.readouterr().err
    assert prog.ram_size == 256
    assert "defaulting RAM window to 256" in err
    assert execute(prog, []).return_value == 42
    # Explicit small window suppresses the warning and keeps the requested layout.
    prog2 = compile_wasm(wasm, entry_name="f", ram_size=4)
    err2 = capsys.readouterr().err
    assert prog2.ram_size == 4
    assert "warning:" not in err2
    assert execute(prog2, []).return_value == 42


def test_ir_mem_init_override_bounds():
    prog = compile_source("def f(i):\n    a = [0] * 4\n    return a[i]\n", name="mi")
    with pytest.raises(IndexError, match="mem_init address 4 out of range for ram_size=4"):
        execute(prog, [0], mem_init={4: 1})
    with pytest.raises(IndexError, match="mem_init address -1 out of range for ram_size=4"):
        execute(prog, [0], mem_init={-1: 1})


def test_wasm_call_br_table_and_divrem():
    # call: add(a,b) then entry(a)=add(a,5)
    call_wasm = _module(
        [([0x7F, 0x7F], [0x7F]), ([0x7F], [0x7F])],
        [0, 1],
        [("entry", 1)],
        [
            b"\x00\x20\x00\x20\x01\x6a\x0b",
            b"\x00\x20\x00\x41\x05\x10\x00\x0b",
        ],
    )
    assert execute(compile_wasm(call_wasm, entry_name="entry"), [7]).return_value == 12

    # br_table: index 0 branches to inner block (returns 10), else outer (returns 20)
    br_wasm = _module(
        [([0x7F], [0x7F])],
        [0],
        [("f", 0)],
        [bytes.fromhex("000240024020000e0100010b410a0f0b41140f0b")],
    )
    p_br = compile_wasm(br_wasm, entry_name="f")
    assert execute(p_br, [0]).return_value == 10
    assert execute(p_br, [1]).return_value == 20

    # dynamic div_s and rem_u
    div_wasm = _module(
        [([0x7F, 0x7F], [0x7F])],
        [0],
        [("f", 0)],
        [b"\x00\x20\x00\x20\x01\x6d\x0b"],
    )
    p_div = compile_wasm(div_wasm, entry_name="f")
    for a, b, exp in [(20, 3, 6), (7, 2, 3), (255, 10, 25)]:
        assert execute(p_div, [a, b]).return_value == exp
    rem_wasm = _module(
        [([0x7F, 0x7F], [0x7F])],
        [0],
        [("f", 0)],
        [b"\x00\x20\x00\x20\x01\x70\x0b"],
    )
    p_rem = compile_wasm(rem_wasm, entry_name="f")
    for a, b, exp in [(20, 3, 2), (7, 2, 1), (255, 10, 5)]:
        assert execute(p_rem, [a, b]).return_value == exp
    # signed constant (-7) / 3 = -2 -> 254 low byte
    sdiv_wasm = _module(
        [([], [0x7F])], [0], [("f", 0)], [bytes.fromhex("00417941036d0b")]
    )
    assert execute(compile_wasm(sdiv_wasm, entry_name="f"), []).return_value == 254


def test_wasm_recursive_call_rejected():
    # f(x) calls itself: recursive calls are not supported.
    wasm = _module(
        [([0x7F], [0x7F])],
        [0],
        [("f", 0)],
        [b"\x00\x20\x00\x10\x00\x0b"],
    )
    with pytest.raises(WasmError, match="recursive"):
        compile_wasm(wasm, entry_name="f")


def test_verify_program_and_cli_verify_and_stats(tmp_path, capsys):
    src = tmp_path / "prog.py"
    src.write_text(
        "def f(a, b):\n    s = 0\n    while a < b:\n        s = s + a\n        a = a + 1\n    return s\n",
        encoding="utf-8",
    )
    prog = compile_source(src.read_text(encoding="utf-8"), name="cli_prog")
    res = verify_program(prog, [1, 5], dtype="float32")
    assert res.ok, res.errors
    assert res.return_value == 10

    rc = cli_main(["verify", str(src), "--args", "1", "5"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "verify OK" in out

    model_dir = tmp_path / "model"
    rc = cli_main(["compile", str(src), "-o", str(model_dir), "--stats"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "stats:" in out and "params=" in out
    assert "stage 0:" in out


def test_make_config_progressive_fallback(monkeypatch):
    import transformers
    import mnimost.llama_synth as ls

    Original = transformers.LlamaConfig

    class OldConfig(Original):
        def __init__(self, **kwargs):
            if any(k in kwargs for k in ("head_dim", "attention_bias", "mlp_bias")):
                raise TypeError("unexpected keyword")
            super().__init__(**kwargs)

    monkeypatch.setattr(transformers, "LlamaConfig", OldConfig)
    kwargs = dict(
        vocab_size=16, hidden_size=32, intermediate_size=16, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, head_dim=16, hidden_act="silu",
        rms_norm_eps=1e-6, attention_bias=False, mlp_bias=False,
        tie_word_embeddings=False, bos_token_id=0, eos_token_id=1, pad_token_id=2,
        use_cache=True, initializer_range=0.02, attention_dropout=0.0,
    )
    cfg = ls._make_config(kwargs, max_context=128)
    assert cfg.hidden_size == 32
    assert cfg.max_position_embeddings == 128
