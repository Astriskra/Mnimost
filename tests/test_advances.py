"""Regression tests for the stage-fusion, verification and frontend advances."""

from __future__ import annotations

import json

import pytest
import torch

from mnimost.cli import build_parser, main as cli_main
from mnimost.compiler import ProgramCompiler
from mnimost.frontend import CompileError, compile_source
from mnimost.ir import execute, format_program
from mnimost.primitives import merge_duplicate_units
from mnimost.verify import verify_program


# ---------------------------------------------------------------------------
# Hidden-unit deduplication and ASAP stage fusion


def test_merge_duplicate_units_is_exact():
    gate = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 2.0], [1.0, 0.0]])
    up = torch.tensor([[1.0, 1.0], [1.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    down = torch.tensor([[1.0, 2.0, -1.0, 3.0], [0.5, 0.5, 2.0, 0.0]])
    g2, u2, d2 = merge_duplicate_units(gate, up, down)
    assert g2.shape[0] == 2 == d2.shape[1]
    x = torch.randn(7, 2)
    a = torch.nn.functional.silu(x @ gate.T) * (x @ up.T)
    b = torch.nn.functional.silu(x @ g2.T) * (x @ u2.T)
    assert torch.allclose(a @ down.T, b @ d2.T, atol=1e-5)
    # Already-unique matrices are returned untouched.
    assert merge_duplicate_units(g2, u2, d2)[0] is g2


def test_fused_stages_respect_read_after_write():
    prog = compile_source(
        """
def sum_array(n):
    a = [0] * 4
    i = 0
    while i < n:
        a[i] = i + 1
        i = i + 1
    s = 0
    i = 0
    while i < n:
        s = s + a[i]
        i = i + 1
    return s
""",
        name="fusion_deps",
    )
    layout, attn, circuit = ProgramCompiler(prog).build()
    fused = circuit.fused_stages()
    assert len(fused) <= len(circuit.stages)
    for group in fused:
        src = group["source_stages"]
        produced = set()
        for s in src:
            produced |= set(circuit.stages[s]["outputs"])
        for s in src:
            used = circuit._used_signals(circuit.stages[s])
            assert not (used & produced), (s, used & produced)
    # Every live stage survives fusion exactly once.
    live = [i for i, st in enumerate(circuit.stages) if i == 0 or st["num_units"] > 0]
    assert sorted(s for g in fused for s in g["source_stages"]) == live


def test_fused_and_unfused_machines_both_match_oracle():
    prog = compile_source("def f(a, b):\n    while a != b:\n        if a > b:\n            a = a - b\n        else:\n            b = b - a\n    return a\n", name="gcd_fused")
    for fuse in (True, False):
        res = verify_program(prog, [48, 18], fuse_stages=fuse)
        assert res.ok, (fuse, res.errors)
        assert res.return_value == 6
        assert len(res.frames) == execute(prog, [48, 18]).cycles


def test_model_records_circuit_and_fusion_metadata(tmp_path):
    prog = compile_source("def f():\n    return 7\n", name="meta_fuse")
    from mnimost.llama_synth import synthesize

    model, tok, layout, circuit, meta = synthesize(prog, out_dir=str(tmp_path))
    assert meta["num_circuit_stages"] == len(circuit.stages)
    assert meta["num_layers"] == layout.num_layers == len(meta["fused_stages"])
    assert (tmp_path / "mnimost_meta.json").is_file()
    assert model.config.num_hidden_layers == layout.num_layers


# ---------------------------------------------------------------------------
# Cycle-by-cycle differential verification


def test_oracle_state_trace():
    prog = compile_source("def f(a):\n    a = a + 1\n    return a\n", name="trace_oracle")
    r = execute(prog, [9], trace=True)
    assert len(r.states) == r.cycles
    assert r.states[-1][0] == prog.halt_pc
    assert r.states[-1][1][0] == r.return_value == 10
    assert r.states[-1][2] == r.memory


def test_trace_check_detects_intermediate_drift(monkeypatch):
    import mnimost.verify as v

    prog = compile_source("def f(a):\n    return a + 1\n", name="trace_drift")
    real_run = v.run_model

    def corrupted(*args, **kwargs):
        ret, frames, gen = real_run(*args, **kwargs)
        frames = [list(fr) for fr in frames]
        frames[0][1] = (frames[0][1] + 1) & 0xFF  # wrong register mid-run
        return ret, frames, gen

    monkeypatch.setattr(v, "run_model", corrupted)
    bad = verify_program(prog, [4], compare_trace=True)
    assert not bad.ok and any("cycle 0 state mismatch" in e for e in bad.errors)
    good = verify_program(prog, [4], compare_trace=False)
    assert good.ok, good.errors


# ---------------------------------------------------------------------------
# Frontend extensions


@pytest.mark.parametrize(
    "src,args,expected",
    [
        ("def f(a):\n    return ~a\n", [7], 248),
        ("def f(a):\n    return a // 7\n", [100], 14),
        ("def f(a):\n    return a % 7\n", [100], 2),
        ("def f(a):\n    return (a // 16) | ((a % 16) << 4) & 255\n", [0xAB], 0xBA),
        ("def f(n):\n    s = 0\n    for i in range(n):\n        s = s + i\n    return s\n", [6], 15),
        ("def f():\n    s = 0\n    for i in range(2, 9, 3):\n        s = s + i\n    return s\n", [], 15),
        ("def f():\n    s = 0\n    for i in range(20):\n        if i == 3:\n            break\n        s = s + i\n    return s\n", [], 3),
        ("def f():\n    s = 0\n    for i in range(6):\n        if (i & 1) == 0:\n            continue\n        s = s + i\n    return s\n", [], 9),
        ("def f():\n    s = 9\n    for i in range(0):\n        s = 0\n    return s\n", [], 9),
        ("def f():\n    s = 0\n    for i in range(250, 255, 3):\n        s = s + 1\n    return s\n", [], 2),
    ],
)
def test_extended_expressions_and_for_ranges_match_python(src, args, expected):
    prog = compile_source(src, name="ext")
    r = execute(prog, args, max_cycles=5000)
    assert r.return_value == expected
    assert r.cycles < 5000


def test_for_range_weight_machine_matches_oracle():
    prog = compile_source(
        """
def f(n):
    s = 0
    for i in range(n):
        if (i & 1) == 0:
            continue
        s = s + i
    return s
""",
        name="for_machine",
    )
    res = verify_program(prog, [6])
    assert res.ok, res.errors
    assert res.return_value == 9


@pytest.mark.parametrize(
    "src",
    [
        "def f(a, b):\n    return a // b\n",
        "def f(a):\n    return a // 0\n",
        "def f(a):\n    return a % 256\n",
        "def f():\n    s = 0\n    for i in range(0, 5, -1):\n        s = s + i\n    return s\n",
        "def f():\n    s = 0\n    for i in range(0, 5):\n        s = s + i\n    else:\n        s = 1\n    return s\n",
        "def f():\n    s = 0\n    for i in (1, 2):\n        s = s + i\n    return s\n",
    ],
)
def test_frontend_rejects_unsupported_divisors_and_loops(src):
    with pytest.raises(CompileError):
        compile_source(src, name="bad")


def test_format_program_lists_every_instruction_and_halt():
    prog = compile_source("def f(a):\n    return a + 1\n", name="dis")
    text = format_program(prog)
    assert str(prog.halt_pc) in text.splitlines()[-1]
    assert len([line for line in text.splitlines() if line.strip() and line.strip()[0].isdigit()]) == len(prog.code) + 1
    assert "program dis" in text


# ---------------------------------------------------------------------------
# CLI surface


def test_cli_dis_and_info(tmp_path, capsys):
    src = tmp_path / "prog.py"
    src.write_text("def f(a):\n    return a + 1\n", encoding="utf-8")
    listing = tmp_path / "prog.ir"
    assert cli_main(["dis", str(src), "-o", str(listing)]) == 0
    assert "HALT" in listing.read_text(encoding="utf-8")
    capsys.readouterr()

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "mnimost_meta.json").write_text(
        json.dumps({"name": "demo", "num_slots": 8, "max_context_tokens": 8100,
                    "fused_stages": [[0], [1, 2]], "num_circuit_stages": 3,
                    "num_layers": 2, "dtype": "float32"}),
        encoding="utf-8",
    )
    (model_dir / "config.json").write_text(json.dumps({"max_position_embeddings": 8100}), encoding="utf-8")
    assert cli_main(["info", str(model_dir)]) == 0
    out = capsys.readouterr().out
    assert "demo" in out and "max context" in out and "0 | 1+2" in out


def test_cli_no_fuse_and_trace_flags_parse():
    p = build_parser()
    a = p.parse_args(["compile", "x.py", "-o", "m", "--no-fuse"])
    assert a.no_fuse is True
    b = p.parse_args(["verify", "x.py", "--no-fuse", "--no-trace-check"])
    assert b.no_fuse and b.no_trace_check
    assert p.parse_args(["compile", "x.py", "-o", "m"]).no_fuse is False
