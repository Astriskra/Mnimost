# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
"""Differential verification of a compiled model against the IR oracle."""

from __future__ import annotations

from dataclasses import dataclass, field

from .ir import execute
from .llama_synth import run_model, synthesize


@dataclass
class VerifyResult:
    ok: bool
    oracle: object
    return_value: int | None
    frames: list[list[int]] = field(default_factory=list)
    generated: list[int] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def verify_program(
    program,
    args: list[int],
    *,
    dtype: str = "float32",
    head_dim: int = 16,
    max_cycles: int = 100_000,
    compare_trace: bool = True,
    fuse_stages: bool = True,
) -> VerifyResult:
    """Compile ``program`` and compare greedy model execution to ``execute``.

    With ``compare_trace`` the machine is checked cycle-by-cycle (PC, every
    register and every RAM byte), not just on the final frame.  This catches
    intermediate-state drift that happens to land on the right return value.
    """
    oracle = execute(program, list(args), max_cycles=max_cycles, trace=compare_trace)
    model, tok, layout, circuit, meta = synthesize(
        program, dtype=dtype, head_dim=head_dim, fuse_stages=fuse_stages
    )
    model.eval()
    S = meta["num_slots"]
    max_new = (oracle.cycles + 2) * S + 4
    ret, frames, gen = run_model(
        model, tok, meta, list(args), max_new_tokens=max_new
    )
    errors: list[str] = []
    if ret != oracle.return_value:
        errors.append(f"return value model={ret} oracle={oracle.return_value}")
    if len(frames) != oracle.cycles:
        errors.append(f"frame count model={len(frames)} oracle={oracle.cycles}")
    if not frames or frames[-1][0] != meta["halt"]:
        got = frames[-1][0] if frames else None
        errors.append(f"final PC model={got} expected halt={meta['halt']}")
    if not gen or gen[-1] != 1:
        errors.append("generation did not end with <EOS>")
    R = meta["num_regs"]
    M = meta["ram_size"]
    if frames and M:
        mem = frames[-1][1 + R : 1 + R + M]
        if mem != oracle.memory:
            errors.append(f"final memory mismatch model={mem} oracle={oracle.memory}")
    if compare_trace and oracle.states:
        if len(frames) != len(oracle.states):
            errors.append(
                f"trace length mismatch model={len(frames)} oracle={len(oracle.states)}"
            )
        for i, (pc, regs, mem) in enumerate(oracle.states):
            if i >= len(frames):
                break
            expected_pc = meta["halt"] if pc >= program.halt_pc else pc
            expected = [expected_pc] + list(regs) + list(mem)
            if frames[i] != expected:
                errors.append(
                    f"cycle {i} state mismatch model={frames[i]} oracle={expected}"
                )
                break  # first divergence is the useful diagnostic
    return VerifyResult(
        ok=not errors,
        oracle=oracle,
        return_value=ret,
        frames=frames,
        generated=gen,
        errors=errors,
    )
