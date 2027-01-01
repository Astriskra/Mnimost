"""Regression tests for the code-audit findings."""

from __future__ import annotations

import pytest

from mnimost.attention import min_attention_margin, recency_logit, recency_monotonic_limit
from mnimost.compiler import (
    HEAD_DIM, ROPE_THETA, SMALL_RECENCY_PAIR, SMALL_RECENCY_AMP,
    SMALL_COARSE_RECENCY_PAIR, SMALL_COARSE_RECENCY_AMP, ProgramCompiler,
)
from mnimost.frontend import CompileError, compile_source
from mnimost.ir import Instr, Program, execute
from mnimost.llama_synth import encode_prompt_tokens, run_model, synthesize

PAIRS = [
    (SMALL_RECENCY_PAIR, SMALL_RECENCY_AMP),
    (SMALL_COARSE_RECENCY_PAIR, SMALL_COARSE_RECENCY_AMP),
]


def _run(src: str, args: list[int]) -> int:
    return execute(compile_source(src, name="audit"), args).return_value


def test_not_is_exact_for_any_u8():
    src = "def f(a):\n    if not a:\n        return 111\n    return 222\n"
    assert _run(src, [0]) == 111
    for a in (1, 5, 255):
        assert _run(src, [a]) == 222


def test_and_or_use_python_truthiness():
    src = "def f(a, b):\n    if a and b:\n        return 1\n    return 0\n"
    assert _run(src, [2, 4]) == 1
    assert _run(src, [2, 0]) == 0
    assert _run(src, [0, 7]) == 0
    src_or = "def f(a, b):\n    if a or b:\n        return 1\n    return 0\n"
    assert _run(src_or, [0, 7]) == 1
    assert _run(src_or, [0, 0]) == 0


def test_docstring_and_bare_expression_are_allowed():
    src = 'def f(a):\n    """doc"""\n    a\n    a + 1\n    return a\n'
    assert _run(src, [7]) == 7
    p = compile_source('def g(a):\n    "doc"\n    return a\n', name="doc")
    assert execute(p, [9]).return_value == 9


def test_constant_index_out_of_range_is_rejected():
    with pytest.raises(CompileError):
        compile_source("def f(a):\n    arr = [0] * 4\n    return arr[7]\n", name="x")
    with pytest.raises(CompileError):
        compile_source("def f(a):\n    arr = [0] * 4\n    arr[4] = a\n    return 0\n", name="x")


def test_recency_is_monotonic_over_the_advertised_context():
    limit = recency_monotonic_limit(
        head_dim=HEAD_DIM, rope_theta=ROPE_THETA, recency_pairs=PAIRS
    )
    assert limit >= 8000, limit
    prev = recency_logit(0, head_dim=HEAD_DIM, rope_theta=ROPE_THETA, recency_pairs=PAIRS)
    for d in range(1, 4000, 7):
        cur = recency_logit(d, head_dim=HEAD_DIM, rope_theta=ROPE_THETA, recency_pairs=PAIRS)
        assert cur < prev, (d, cur, prev)
        prev = cur


def test_margin_helper_detects_midrange_reversal():
    old_pairs = [(4, 80.0), (5, 80.0)]
    m_old = min_attention_margin(
        head_dim=HEAD_DIM, rope_theta=ROPE_THETA, content_pairs=[6, 7],
        recency_pairs=old_pairs, content_amp=50.0, recency_amp=None,
        max_context=4534, slots_per_cycle=12,
    )
    assert m_old["monotonic_limit"] < 4534
    assert m_old["monotonic_over_max_context"] is False
    m_new = min_attention_margin(
        head_dim=HEAD_DIM, rope_theta=ROPE_THETA, content_pairs=[6, 7],
        recency_pairs=PAIRS, content_amp=50.0, recency_amp=None,
        max_context=4534, slots_per_cycle=12,
    )
    assert m_new["monotonic_limit"] >= 8000
    assert m_new["monotonic_over_max_context"] is True


def test_compiler_rejects_nonzero_entry_and_empty_program():
    with pytest.raises(ValueError):
        ProgramCompiler(Program("empty", 0, 0, 0, [], 0))
    with pytest.raises(ValueError):
        ProgramCompiler(Program("entry", 1, 0, 1, [Instr("RET", None, 0)], 1))


def test_synthesis_records_and_enforces_context_budget():
    prog = compile_source("def ret42():\n    return 42\n", name="budget")
    model, tok, layout, circuit, meta = synthesize(prog, dtype="float32")
    model.eval()
    assert layout.max_context_tokens >= 8000
    assert meta["max_context_tokens"] == layout.max_context_tokens
    assert meta["max_cycles"] == 10000
    assert model.config.max_position_embeddings == meta["max_context_tokens"]

    # context budget smaller than one frame must be rejected
    small = dict(meta)
    prompt_len = len(encode_prompt_tokens(meta, []))
    small["max_context_tokens"] = prompt_len + meta["num_slots"] - 1
    with pytest.raises(ValueError, match="context budget"):
        run_model(model, tok, small, [])

    # max_cycles=0 forces a truncated run with no EOS; run_model must report it
    no_eos = dict(meta)
    no_eos["max_cycles"] = 0
    with pytest.raises(ValueError, match="no EOS"):
        run_model(model, tok, no_eos, [])
