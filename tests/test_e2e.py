# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
"""End-to-end: compile programs to LlamaForCausalLM and compare greedy output to IR oracle."""

from __future__ import annotations

import torch
import pytest

from mnimost.frontend import compile_source
from mnimost.ir import execute
from mnimost.llama_synth import synthesize, run_model

_CACHE: dict[str, tuple] = {}


def _compiled(src: str, name: str):
    if name not in _CACHE:
        prog = compile_source(src, name=name)
        model, tok, layout, circuit, meta = synthesize(prog, dtype="float32")
        model.eval()
        _CACHE[name] = (prog, model, tok, layout, meta)
    return _CACHE[name]


def _run_and_compare(prog, model, tok, meta, args):
    oracle = execute(prog, args, max_cycles=5000)
    S = meta["num_slots"]
    max_new = (oracle.cycles + 2) * S + 4
    ret, frames, gen = run_model(model, tok, meta, list(args), max_new_tokens=max_new)
    assert ret == oracle.return_value, (args, ret, oracle.return_value)
    assert len(frames) == oracle.cycles, (args, len(frames), oracle.cycles)
    if frames:
        # final emitted frame is the HALT state
        assert frames[-1][0] == meta["halt"], (args, frames[-1][0])
    assert gen and gen[-1] == 1, "generation must terminate with EOS"


def test_e2e_fib():
    src = """
def fib(n):
    a = 0
    b = 1
    i = 0
    while i < n:
        t = a + b
        a = b
        b = t
        i = i + 1
    return a
"""
    prog, model, tok, layout, meta = _compiled(src, "fib")
    for n, expected in [(0, 0), (1, 1), (7, 13), (12, 144)]:
        assert execute(prog, [n]).return_value == expected
        _run_and_compare(prog, model, tok, meta, [n])


def test_e2e_gcd():
    src = """
def gcd(a, b):
    while a != b:
        if a > b:
            a = a - b
        else:
            b = b - a
    return a
"""
    prog, model, tok, layout, meta = _compiled(src, "gcd")
    for args, expected in [([48, 18], 6), ([17, 5], 1), ([7, 7], 7)]:
        assert execute(prog, args).return_value == expected
        _run_and_compare(prog, model, tok, meta, args)


def test_e2e_sum_array_ram():
    src = """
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
"""
    prog, model, tok, layout, meta = _compiled(src, "sum_array")
    for args, expected, expected_mem in [([0], 0, [0, 0, 0, 0]), ([4], 10, [1, 2, 3, 4])]:
        oracle = execute(prog, args)
        assert oracle.return_value == expected
        ret, frames, gen = run_model(
            model, tok, meta, list(args), max_new_tokens=(oracle.cycles + 2) * meta["num_slots"] + 4
        )
        assert ret == expected
        assert len(frames) == oracle.cycles
        assert frames[-1][0] == meta["halt"]
        mem_last = frames[-1][1 + meta["num_regs"] : 1 + meta["num_regs"] + meta["ram_size"]]
        assert mem_last == expected_mem, (args, mem_last, expected_mem)
        assert gen and gen[-1] == 1


def test_e2e_collatz():
    src = """
def collatz_steps(n):
    steps = 0
    while n != 1:
        if (n & 1) == 0:
            n = n >> 1
        else:
            n = n + n + n + 1
        steps = steps + 1
    return steps
"""
    prog, model, tok, layout, meta = _compiled(src, "collatz")
    for n, expected in [(1, 0), (6, 8)]:
        assert execute(prog, [n]).return_value == expected
        _run_and_compare(prog, model, tok, meta, [n])
