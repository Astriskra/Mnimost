"""Differential fuzzing of compiled Python programs against the IR oracle."""

from __future__ import annotations

import random

import pytest

from mnimost.frontend import compile_source
from mnimost.verify import verify_program


def _expr(rng: random.Random, names: list[str]) -> str:
    terms = [rng.choice(names + [str(rng.randrange(16))]) for _ in range(rng.randint(1, 3))]
    out = terms[0]
    for t in terms[1:]:
        out = f"({out} {rng.choice(['+', '-', '&', '|', '^'])} {t})"
    return out


def _gen_source(seed: int) -> tuple[str, list[int]]:
    rng = random.Random(seed)
    names = ["a", "b"]
    lines = ["def f(a, b):"]
    lines.append(f"    x = {_expr(rng, names)}")
    lines.append(f"    y = {_expr(rng, names + ['x'])}")
    if rng.random() < 0.7:
        lines.append(f"    if x < y:")
        lines.append(f"        x = {_expr(rng, names + ['x', 'y'])}")
        lines.append("    else:")
        lines.append(f"        y = {_expr(rng, names + ['x', 'y'])}")
    if rng.random() < 0.7:
        lines.append("    arr = [0] * 4")
        lines.append(f"    arr[x & 3] = {_expr(rng, ['x', 'y'])}")
        lines.append("    y = arr[y & 3]")
    lines.append(f"    return ({_expr(rng, ['x', 'y', 'a', 'b'])}) & 255")
    args = [rng.randrange(256), rng.randrange(256)]
    return "\n".join(lines) + "\n", args


@pytest.mark.parametrize("seed", range(4))
def test_random_python_programs_match_oracle(seed):
    src, args = _gen_source(seed)
    prog = compile_source(src, name=f"diff{seed}")
    res = verify_program(prog, args, dtype="float32")
    assert res.ok, (seed, src, args, res.errors)
