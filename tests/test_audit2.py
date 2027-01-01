"""Regression tests for the second audit findings."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest
import torch

from mnimost.attention import recency_monotonic_limit
from mnimost.cli import build_parser
from mnimost.compiler import CompiledLayout, HEAD_DIM, ROPE_THETA, ProgramCompiler, head_dim_geometry
from mnimost.frontend import CompileError, compile_source
from mnimost.ir import Instr, Program, allocate_registers, execute
from mnimost.llama_synth import (
    _check_fp16_attention_bounds,
    _check_fp16_logit_bounds,
    build_embedding,
    build_lm_head,
    run_model,
    synthesize,
)
from mnimost.primitives import LayeredCircuit, Rail
from mnimost.wasm_frontend import WasmError, compile_wasm, parse_wasm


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


def _sleb(n: int) -> bytes:
    out = []
    while True:
        b = n & 0x7F
        n >>= 7
        if (n == 0 and not (b & 0x40)) or (n == -1 and (b & 0x40)):
            out.append(b)
            return bytes(out)
        out.append(b | 0x80)


def _section(sid: int, payload: bytes) -> bytes:
    return bytes([sid]) + _uleb(len(payload)) + payload


def _wasm_with_data(offset: int, data: bytes) -> bytes:
    # One exported function f() -> i32 loading memory[0].
    type_sec = _section(1, b"\x01\x60\x00\x01\x7f")
    func_sec = _section(3, b"\x01\x00")
    mem_sec = _section(5, b"\x01\x00\x01")
    export_sec = _section(7, b"\x01\x01f\x00\x00")
    body = b"\x00\x41\x00\x2d\x00\x00\x0b"  # locals=0; i32.const 0; i32.load8_u; end
    code_sec = _section(10, b"\x01" + _uleb(len(body)) + body)
    expr = b"\x41" + _sleb(offset) + b"\x0b"
    data_payload = b"\x01\x00" + expr + _uleb(len(data)) + data
    data_sec = _section(11, data_payload)
    return b"\x00asm\x01\x00\x00\x00" + type_sec + func_sec + mem_sec + export_sec + code_sec + data_sec


def test_rope_geometry_assertion_and_config():
    prog = compile_source("def f():\n    return 7\n", name="rope")
    model, tok, layout, circuit, meta = synthesize(prog, dtype="float32")
    rot = model.model.rotary_emb
    expected = 1.0 / (ROPE_THETA ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float32) / HEAD_DIM))
    assert torch.allclose(rot.inv_freq.detach().float(), expected, rtol=1e-5, atol=1e-8)
    assert model.config.rope_parameters["rope_theta"] == ROPE_THETA
    # Explicitly verify the helper rejects wrong geometry.
    from mnimost.llama_synth import _assert_rope_geometry
    _assert_rope_geometry(model)
    old = rot.inv_freq.clone()
    try:
        rot.inv_freq.copy_(old * 0.5)
        with pytest.raises(RuntimeError, match="RoPE geometry mismatch"):
            _assert_rope_geometry(model)
    finally:
        rot.inv_freq.copy_(old)


def test_wasm_ram_window_cap_and_wrap():
    # Oversized data segment (300 bytes) cannot fit the 8-bit IR address space.
    big = bytes([i & 0xFF for i in range(300)])
    wasm = _wasm_with_data(0, big)
    with pytest.raises(WasmError):
        compile_wasm(wasm, entry_name="f")

    # Offset 250, length 10 wraps through the 256-byte window.
    payload = bytes(range(1, 11))
    wasm2 = _wasm_with_data(250, payload)
    prog = compile_wasm(wasm2, entry_name="f")
    assert prog.ram_size == 256
    for i, b in enumerate(payload):
        assert prog.mem_init[(250 + i) & 255] == b


def test_program_num_slots_after_register_allocation():
    # Create a program with several virtual registers that coalesce.
    code = [
        Instr("CONST", 2, 3),
        Instr("ADD", 3, 0, 1),
        Instr("RET", None, 3),
    ]
    prog = Program("slots", num_regs=4, num_inputs=2, entry=0, code=code, halt_pc=3, ram_size=8)
    prog = allocate_registers(prog)
    assert prog.num_slots == 4 + 2 * prog.num_regs + 2 * prog.ram_size


def test_lm_head_special_tokens_are_strongly_negative():
    prog = compile_source("def f():\n    return 7\n", name="lm")
    model, tok, layout, circuit, meta = synthesize(prog, dtype="float32")
    lm = build_lm_head(layout)
    const1 = layout.embed_pairs["const1"]
    assert lm[0, const1.pos].item() < -1000.0
    assert lm[2, const1.pos].item() < -1000.0
    # For a random valid dual-rail residual with the const1 rail on, the
    # final-norm logits for BOS/PAD are strongly negative.
    H = layout.hidden_size
    x = torch.empty(1, 1, H)
    c1_pair = const1.pos // 2
    for p in range(H // 2):
        b = 1 if p == c1_pair else (p & 1)
        x[0, 0, 2 * p] = float(b)
        x[0, 0, 2 * p + 1] = float(1 - b)
    logits = model.lm_head(model.model.norm(x))
    assert logits[0, 0, 0].item() < -100.0
    assert logits[0, 0, 2].item() < -100.0


def test_wasm_function_level_br_returns():
    wasm = bytes.fromhex(
        "0061736d010000000105016000017f03020100070501016600000a0801060041070c000b"
    )
    assert parse_wasm(wasm).exports["f"] == (0, 0)
    prog = compile_wasm(wasm, entry_name="f")
    assert execute(prog, []).return_value == 7


def test_wasm_rejects_nonconstant_data_offset():
    # data segment with offset expression global.get 0
    bad = bytes.fromhex("0061736d010000000b07010023000b012a")
    with pytest.raises(WasmError, match="data segment offset"):
        parse_wasm(bad)


def test_frontend_array_rebind_and_ram_size_validation():
    with pytest.raises(CompileError, match="rebind array"):
        compile_source("def f():\n    a = [0] * 4\n    a = 5\n    return a[0]\n", name="x")
    with pytest.raises(CompileError, match="power of two"):
        compile_source("def f():\n    return 0\n", name="x", ram_size=6)


def test_ollama_modelfile_contains_num_ctx(tmp_path, monkeypatch):
    prog = compile_source("def f():\n    return 7\n", name="export")
    model_dir = tmp_path / "model"
    model, tok, layout, circuit, meta = synthesize(prog, dtype="float32", out_dir=str(model_dir))
    fake = tmp_path / "fake_convert.py"
    fake.write_text(
        "import sys, pathlib\n"
        "args = sys.argv[1:]\n"
        "out = args[args.index('--outfile') + 1]\n"
        "pathlib.Path(out).write_bytes(b'GGUF')\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "export"
    env = dict(os.environ)
    env["MNIMOST_GGUF_CONVERTER"] = str(fake)
    proc = subprocess.run(
        [sys.executable, "-m", "mnimost.cli", "export-ollama", str(model_dir),
         "--name", "demo", "--output", str(out_dir)],
        env=env, capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr
    text = (out_dir / "Modelfile").read_text(encoding="utf-8")
    assert f"PARAMETER num_ctx {meta['max_context_tokens']}" in text
    assert f"FROM {out_dir / 'demo.gguf'}" in text
    assert build_parser().parse_args(["export-ollama", "m", "--name", "x"]).outtype == "f32"


def test_float16_fractional_frame_error_is_documented():
    # A truncated fp16 generation must surface the documented diagnostic.
    prog = compile_source("def f(n):\n    s = 0\n    while n:\n        s = s + n\n        n = n - 1\n    return s\n", name="fp16diag")
    model, tok, layout, circuit, meta = synthesize(prog, dtype="float16")
    model.eval()
    with pytest.raises(ValueError, match="float32"):
        run_model(model, tok, meta, [3], max_new_tokens=meta["num_slots"] + 1)


def test_head_dim_32_geometry_and_cli_option():
    prog = compile_source("def f(a):\n    return (a + 1) & 255\n", name="hd32")
    model, tok, layout, circuit, meta = synthesize(prog, dtype="float32", head_dim=32)
    model.eval()
    assert layout.head_dim == 32 == model.config.head_dim
    assert layout.max_context_tokens == recency_monotonic_limit(
        head_dim=32, rope_theta=ROPE_THETA, recency_pairs=head_dim_geometry(32)[1]
    )
    assert layout.max_context_tokens > 8000
    oracle = execute(prog, [5])
    ret, frames, gen = run_model(
        model, tok, meta, [5], max_new_tokens=(oracle.cycles + 2) * meta["num_slots"] + 4
    )
    assert ret == oracle.return_value == 6
    with pytest.raises(ValueError, match="attention"):
        _check_fp16_attention_bounds(32, "float16")
    with pytest.raises(ValueError, match="head_dim"):
        synthesize(prog, dtype="float32", head_dim=64)
    parser = build_parser()
    assert parser.parse_args(["compile", "x.py", "-o", "m"]).head_dim == 16
    assert parser.parse_args(["compile", "x.py", "-o", "m", "--head-dim", "32"]).head_dim == 32


def test_meta_construction_and_dtype_direct_weights():
    prog = compile_source("def f(a):\n    return (a + 1) & 255\n", name="meta_dtype")
    model, tok, layout, circuit, meta = synthesize(prog, dtype="float32")
    model.eval()
    assert not [n for n, t in model.state_dict().items() if t.device.type == "meta"]
    assert build_embedding(layout, prog).dtype == torch.float32
    assert build_lm_head(layout).dtype == torch.float32
    assert layout.signals == layout.clean_bits and layout.signals is layout.clean_bits
    oracle = execute(prog, [35])
    ret, frames, gen = run_model(
        model, tok, meta, [35], max_new_tokens=(oracle.cycles + 2) * meta["num_slots"] + 4
    )
    assert ret == oracle.return_value
    with pytest.raises(ValueError, match="float16 lm_head"):
        _check_fp16_logit_bounds(500, "float16")


def test_layered_circuit_deferred_hidden_size_and_bounds():
    inputs = {"a": Rail(0, 1), "b": Rail(2, 3)}
    circuit = LayeredCircuit(None, inputs, first_free_pair=2)
    with circuit.stage() as st:
        st.new("and_ab")
        st.builder.gate_and("and_ab", "a", "b")
    with pytest.raises(ValueError, match="dual-rail pairs"):
        circuit.finalize(4)  # only 2 pairs fit, circuit needs 3
    circuit2 = LayeredCircuit(None, inputs, first_free_pair=2)
    with circuit2.stage() as st:
        st.new("and_ab")
        st.builder.gate_and("and_ab", "a", "b")
    circuit2.finalize(6)
    assert int(circuit2.stages[0]["gate"].shape[1]) == 6


def test_and_or_operand_return_value_semantics():
    src_and = "def f(a, b):\n    return a and b\n"
    src_or = "def f(a, b):\n    return a or b\n"
    for a, b in [(0, 5), (2, 4), (3, 0), (255, 7)]:
        p_and = compile_source(src_and, name="andv")
        p_or = compile_source(src_or, name="orv")
        assert execute(p_and, [a, b]).return_value == (a and b)
        assert execute(p_or, [a, b]).return_value == (a or b)
    # chained short-circuit
    p = compile_source("def f(a, b, c):\n    return (a and b) or c\n", name="chainv")
    for a, b, c in [(0, 0, 9), (0, 7, 9), (3, 4, 9)]:
        assert execute(p, [a, b, c]).return_value == ((a and b) or c)


def test_ir_oob_diagnostic_and_wasm_memory_unsupported_is_immediate():
    p = compile_source("def f(i):\n    a = [0] * 4\n    return a[i]\n", name="oob")
    with pytest.raises(IndexError, match=r"LOAD address 9 out of range for ram_size=4"):
        execute(p, [9])
    # memory.size without any load/store is rejected immediately as unsupported.
    wasm = bytes.fromhex(
        "0061736d010000000105016000017f03020100070501016600000a060104003f000b"
    )
    with pytest.raises(WasmError, match="memory.size"):
        compile_wasm(wasm, entry_name="f")


def test_ollama_modelfile_console_script_converter(tmp_path, monkeypatch):
    prog = compile_source("def f():\n    return 7\n", name="export2")
    model_dir = tmp_path / "model"
    synthesize(prog, dtype="float32", out_dir=str(model_dir))
    fake = tmp_path / "fake_convert"
    fake.write_text(
        f"#!{sys.executable}\n"
        "import sys, pathlib\n"
        "args = sys.argv[1:]\n"
        "out = args[args.index('--outfile') + 1]\n"
        "pathlib.Path(out).write_bytes(b'GGUF')\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    out_dir = tmp_path / "export2"
    env = dict(os.environ)
    env["MNIMOST_GGUF_CONVERTER"] = str(fake)
    proc = subprocess.run(
        [sys.executable, "-m", "mnimost.cli", "export-ollama", str(model_dir),
         "--name", "demo2", "--output", str(out_dir)],
        env=env, capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert (out_dir / "demo2.gguf").read_bytes() == b"GGUF"
    assert "PARAMETER temperature 0" in (out_dir / "Modelfile").read_text(encoding="utf-8")
