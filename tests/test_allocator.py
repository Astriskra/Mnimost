"""Property tests for the register allocator."""

from __future__ import annotations

import copy
import random

import pytest

from mnimost.ir import Instr, Program, allocate_registers, execute

OPS = ["CONST", "MOV", "ADD", "SUB", "AND", "OR", "XOR", "CMP_EQ", "CMP_LT"]


def _rand_straight_line(rng: random.Random, n: int, regs: int) -> list[Instr]:
    code: list[Instr] = []
    for _ in range(n):
        op = rng.choice(OPS)
        if op == "CONST":
            code.append(Instr(op, rng.randrange(regs), rng.randrange(256)))
        else:
            code.append(
                Instr(op, rng.randrange(regs), rng.randrange(regs), rng.randrange(regs))
            )
    code.append(Instr("RET", None, rng.randrange(regs)))
    return code


@pytest.mark.parametrize("seed", range(50))
def test_allocate_registers_preserves_semantics(seed):
    rng = random.Random(seed)
    regs = rng.randint(2, 8)
    code = _rand_straight_line(rng, rng.randint(1, 64), regs)
    prog = Program(
        name="fuzz",
        num_regs=regs,
        num_inputs=2,
        entry=0,
        code=code,
        halt_pc=len(code),
        ram_size=0,
    )
    ref = copy.deepcopy(prog)
    args = [rng.randrange(256) for _ in range(2)]
    a = execute(ref, args)
    b = execute(allocate_registers(prog), args)
    assert (a.return_value, a.memory, a.cycles) == (b.return_value, b.memory, b.cycles)
