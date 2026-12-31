"""Small differential fuzzer: IR oracle vs real LlamaForCausalLM greedy run."""

from __future__ import annotations

import random

import pytest

from mnimost.ir import Instr, Program, execute
from mnimost.llama_synth import run_model, synthesize

OPS = ["CONST", "MOV", "ADD", "SUB", "AND", "OR", "XOR", "SHR", "SHL", "CMP_EQ", "CMP_LT", "LOAD", "STORE", "JMP", "BR_IF"]


def _gen_program(rng: random.Random, R: int = 3, n: int = 8, ram: int = 4) -> Program:
    code: list[Instr] = []
    for _ in range(n):
        op = rng.choice(OPS)
        if op == "CONST":
            code.append(Instr(op, rng.randrange(R), rng.randrange(256)))
        elif op == "JMP":
            code.append(Instr(op, None, rng.randrange(n + 1)))  # includes halt_pc
        elif op == "BR_IF":
            code.append(
                Instr(op, None, rng.randrange(R), rng.randrange(n + 1), rng.randrange(n + 1))
            )
        elif op in ("SHR", "SHL"):
            code.append(Instr(op, rng.randrange(R), rng.randrange(R), rng.randrange(9)))
        elif op == "RET":
            code.append(Instr(op, None, rng.randrange(R)))
        elif op == "STORE":
            code.append(Instr(op, None, rng.randrange(R), rng.randrange(R)))
        else:
            code.append(Instr(op, rng.randrange(R), rng.randrange(R), rng.randrange(R)))
    # Deliberately no trailing RET: halt_pc = len(code) must also halt.
    return Program("fuzz", R, 1, 0, code, len(code), ram_size=ram)


_SEEDS = list(range(30))


def _candidate(seed: int):
    rng = random.Random(seed)
    prog = _gen_program(rng)
    args = [rng.randrange(256)]
    try:
        oracle = execute(prog, args, max_cycles=80)
    except (RuntimeError, IndexError, ValueError):
        return None
    if oracle.cycles <= 1 or oracle.cycles > 24:
        return None
    return prog, args, oracle


@pytest.mark.parametrize("seed", _SEEDS)
def test_fuzz_oracle_and_weights(seed):
    c = _candidate(seed)
    if c is None:
        pytest.skip("random program over cycle/address limit")
    prog, args, oracle = c
    model, tok, layout, circuit, meta = synthesize(prog, dtype="float32")
    model.eval()
    S = meta["num_slots"]
    ret, frames, gen = run_model(
        model, tok, meta, args, max_new_tokens=(oracle.cycles + 2) * S + 4
    )
    assert ret == oracle.return_value, (seed, ret, oracle.return_value)
    assert len(frames) == oracle.cycles, (seed, len(frames), oracle.cycles)
    assert frames[-1][0] == meta["halt"], (seed, frames[-1][0])
    assert frames[-1][1] == oracle.return_value, (seed, frames[-1][1], oracle.return_value)
    assert frames[-1][1 + meta["num_regs"] :] == oracle.memory, (seed, frames[-1][1 + meta["num_regs"] :], oracle.memory)
    assert gen and gen[-1] == 1, (seed, gen[-5:])
