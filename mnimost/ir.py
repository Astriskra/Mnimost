# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
"""CFG intermediate representation and pure-Python reference interpreter."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Instr:
    op: str
    dst: int | str | None = None
    a: Any = None
    b: Any = None
    c: Any = None


@dataclass
class BasicBlock:
    id: int
    instrs: list[Instr] = field(default_factory=list)
    # branch target(s): for BR_IF, then_block/else_block in Instr.c? We use PC addressing.
    label: str = ""


@dataclass
class Program:
    name: str
    num_regs: int
    num_inputs: int
    entry: int
    code: list[Instr]
    halt_pc: int
    inputs: list[str] = field(default_factory=list)
    reg_names: dict[int, str] = field(default_factory=dict)
    ram_size: int = 16
    mem_init: dict[int, int] = field(default_factory=dict)
    num_slots: int = 0  # filled by backend

    def __post_init__(self) -> None:
        self.halt_pc = len(self.code)
        if self.num_slots == 0:
            # 4 nibble slots for 16-bit PC, 2 per register, 2 per RAM byte.
            self.num_slots = 4 + 2 * self.num_regs + 2 * self.ram_size

@dataclass
class RunResult:
    return_value: int
    memory: list[int]
    trace: list[tuple[int, list[int]]]
    cycles: int
    # With trace=True: (pc, registers, memory) *after* each executed cycle.
    # Used by the differential verifier for a full frame-by-frame comparison.
    states: list[tuple[int, list[int], list[int]]] = field(default_factory=list)



def allocate_registers(program: Program) -> Program:
    """Coalesce short-lived virtual registers using CFG liveness + greedy coloring.

    Registers 0..max(0, num_inputs-1) are fixed (arguments), and register 0 is
    always fixed because RET writes the return value there.
    """

    n = len(program.code)
    if n == 0:
        return program
    fixed_count = max(1, program.num_inputs)
    fixed = set(range(fixed_count))

    def uses_defs(ins: Instr):
        op = ins.op
        use: set[int] = set()
        dfn: set[int] = set()
        if op == "CONST":
            dfn.add(int(ins.dst))
        elif op in ("MOV",):
            dfn.add(int(ins.dst)); use.add(int(ins.a))
        elif op in ("ADD", "SUB", "AND", "OR", "XOR", "CMP_EQ", "CMP_LT"):
            dfn.add(int(ins.dst)); use.add(int(ins.a)); use.add(int(ins.b))
        elif op in ("SHR", "SHL"):
            dfn.add(int(ins.dst)); use.add(int(ins.a))
        elif op == "LOAD":
            dfn.add(int(ins.dst)); use.add(int(ins.a))
        elif op == "STORE":
            use.add(int(ins.a)); use.add(int(ins.b))
        elif op == "BR_IF":
            use.add(int(ins.a))
        elif op == "RET":
            use.add(int(ins.a)); dfn.add(0)
        return use, dfn

    succs: list[list[int]] = []
    for i, ins in enumerate(program.code):
        if ins.op == "JMP":
            succs.append([int(ins.a)] if 0 <= int(ins.a) < n else [])
        elif ins.op == "BR_IF":
            s = [int(ins.b), int(ins.c)]
            succs.append([x for x in s if 0 <= x < n])
        elif ins.op == "RET":
            succs.append([])
        else:
            succs.append([i + 1] if i + 1 < n else [])

    live_in: list[set[int]] = [set() for _ in range(n)]
    live_out: list[set[int]] = [set() for _ in range(n)]
    changed = True
    while changed:
        changed = False
        for i in range(n - 1, -1, -1):
            out: set[int] = set()
            for s in succs[i]:
                out |= live_in[s]
            use, dfn = uses_defs(program.code[i])
            inp = use | (out - dfn)
            if out != live_out[i] or inp != live_in[i]:
                live_out[i] = out
                live_in[i] = inp
                changed = True

    adj: dict[int, set[int]] = {r: set() for r in range(program.num_regs)}
    def clash(a: int, b: int):
        if a != b:
            adj.setdefault(a, set()).add(b)
            adj.setdefault(b, set()).add(a)
    for i, ins in enumerate(program.code):
        use, dfn = uses_defs(ins)
        live = live_in[i] | dfn
        for a in dfn:
            for b in live_out[i]:
                clash(a, b)
        # any two values simultaneously live-in interfere
        ls = list(live)
        for x in range(len(ls)):
            for y in range(x + 1, len(ls)):
                clash(ls[x], ls[y])

    # fixed registers keep their identity; temps get colors >= fixed_count
    colors: dict[int, int] = {r: r for r in fixed}
    temp_regs = [r for r in range(program.num_regs) if r not in fixed]
    # color by descending degree for a tighter packing
    temp_regs.sort(key=lambda r: -len(adj.get(r, ())))
    for r in temp_regs:
        forbidden = {colors[nb] for nb in adj.get(r, ()) if nb in colors}
        c = fixed_count
        while c in forbidden:
            c += 1
        colors[r] = c

    def remap(x):
        return None if x is None else colors.get(int(x), int(x))

    new_code: list[Instr] = []
    for ins in program.code:
        op = ins.op
        dst = remap(ins.dst) if op not in ("JMP", "BR_IF", "STORE", "RET") else None
        a = remap(ins.a) if op not in ("CONST", "JMP") and ins.a is not None else ins.a
        b = remap(ins.b) if op in ("ADD", "SUB", "AND", "OR", "XOR", "CMP_EQ", "CMP_LT", "STORE") else ins.b
        c = ins.c
        if op == "BR_IF":
            a = remap(ins.a)
            b = ins.b
            c = ins.c
        new_code.append(Instr(op, dst, a, b, c))
    program.code = new_code
    program.num_regs = (max(colors.values()) + 1) if colors else 1
    # Keep the derived slot count in sync with the post-allocation register count.
    program.num_slots = 4 + 2 * program.num_regs + 2 * program.ram_size
    # keep only meaningful names for fixed regs; temps are anonymous
    program.reg_names = {r: program.reg_names.get(r, f"r{r}") for r in range(program.num_regs)}
    return program

def format_program(program: Program) -> str:
    """Human-readable IR listing (one instruction per PC, plus HALT)."""

    lines = [f"; program {program.name}  regs={program.num_regs} inputs={program.num_inputs} "
             f"ram={program.ram_size} slots={program.num_slots}"]
    for pc, ins in enumerate(program.code):
        args = [ins.op]
        if ins.op == "CONST":
            args += [f"r{ins.dst}", str(ins.a)]
        elif ins.op == "MOV":
            args += [f"r{ins.dst}", f"r{ins.a}"]
        elif ins.op in ("ADD", "SUB", "AND", "OR", "XOR", "CMP_EQ", "CMP_LT"):
            args += [f"r{ins.dst}", f"r{ins.a}", f"r{ins.b}"]
        elif ins.op in ("SHR", "SHL"):
            args += [f"r{ins.dst}", f"r{ins.a}", str(ins.b)]
        elif ins.op == "LOAD":
            args += [f"r{ins.dst}", f"[r{ins.a}]"]
        elif ins.op == "STORE":
            args += [f"[r{ins.a}]", f"r{ins.b}"]
        elif ins.op == "JMP":
            args += [str(ins.a)]
        elif ins.op == "BR_IF":
            args += [f"r{ins.a}", str(ins.b), str(ins.c)]
        elif ins.op == "RET":
            args += [f"r{ins.a}"]
        else:
            args += [str(x) for x in (ins.dst, ins.a, ins.b, ins.c) if x is not None]
        lines.append(f"{pc:5d}  {args[0]:<7} " + ", ".join(args[1:]))
    lines.append(f"{program.halt_pc:5d}  HALT")
    if program.mem_init:
        init = ", ".join(f"{k}={v}" for k, v in sorted(program.mem_init.items()))
        lines.append(f"; mem_init {init}")
    return "\n".join(lines) + "\n"


def execute(
    program: Program,
    args: list[int],
    *,
    max_cycles: int = 100_000,
    trace: bool = False,
    mem_init: dict[int, int] | None = None,
) -> RunResult:
    """Reference interpreter for the IR (ground-truth oracle)."""

    if len(args) < program.num_inputs:
        raise ValueError(f"expected {program.num_inputs} args, got {len(args)}")
    regs = [0] * program.num_regs
    for i in range(program.num_inputs):
        regs[i] = int(args[i]) & 0xFF
    mem = [0] * program.ram_size
    for k, v in program.mem_init.items():
        if 0 <= int(k) < program.ram_size:
            mem[int(k)] = int(v) & 0xFF
    if mem_init:
        for k, v in mem_init.items():
            ki = int(k)
            if not (0 <= ki < program.ram_size):
                raise IndexError(
                    f"mem_init address {ki} out of range for ram_size={program.ram_size}"
                )
            mem[ki] = int(v) & 0xFF
    pc = program.entry
    cycles = 0
    tr: list[tuple[int, list[int]]] = []
    tr_state: list[tuple[int, list[int], list[int]]] = []
    while pc != program.halt_pc:
        cycles += 1
        if cycles > max_cycles:
            raise RuntimeError("cycle limit exceeded")
        if trace:
            tr.append((pc, list(regs)))
        ins = program.code[pc]
        op = ins.op
        if op == "CONST":
            regs[ins.dst] = int(ins.a) & 0xFF
            pc += 1
        elif op == "MOV":
            regs[ins.dst] = regs[ins.a] & 0xFF
            pc += 1
        elif op == "ADD":
            regs[ins.dst] = (regs[ins.a] + regs[ins.b]) & 0xFF
            pc += 1
        elif op == "SUB":
            regs[ins.dst] = (regs[ins.a] - regs[ins.b]) & 0xFF
            pc += 1
        elif op == "AND":
            regs[ins.dst] = (regs[ins.a] & regs[ins.b]) & 0xFF
            pc += 1
        elif op == "OR":
            regs[ins.dst] = (regs[ins.a] | regs[ins.b]) & 0xFF
            pc += 1
        elif op == "XOR":
            regs[ins.dst] = (regs[ins.a] ^ regs[ins.b]) & 0xFF
            pc += 1
        elif op == "SHR":
            regs[ins.dst] = (regs[ins.a] >> int(ins.b)) & 0xFF
            pc += 1
        elif op == "SHL":
            regs[ins.dst] = (regs[ins.a] << int(ins.b)) & 0xFF
            pc += 1
        elif op == "CMP_EQ":
            regs[ins.dst] = 1 if regs[ins.a] == regs[ins.b] else 0
            pc += 1
        elif op == "CMP_LT":
            regs[ins.dst] = 1 if regs[ins.a] < regs[ins.b] else 0
            pc += 1
        elif op == "LOAD":
            addr = regs[ins.a] & 0xFF
            if not (0 <= addr < program.ram_size):
                raise IndexError(
                    f"LOAD address {addr} out of range for ram_size={program.ram_size} at pc={pc}"
                )
            regs[ins.dst] = mem[addr] & 0xFF
            pc += 1
        elif op == "STORE":
            addr = regs[ins.a] & 0xFF
            if not (0 <= addr < program.ram_size):
                raise IndexError(
                    f"STORE address {addr} out of range for ram_size={program.ram_size} at pc={pc}"
                )
            mem[addr] = regs[ins.b] & 0xFF
            pc += 1
        elif op == "JMP":
            pc = int(ins.a)
        elif op == "BR_IF":
            # branch if regs[a] != 0 to b, else c
            pc = int(ins.b) if regs[ins.a] != 0 else int(ins.c)
        elif op == "RET":
            # return register a; next PC is the HALT sentinel
            regs[0] = regs[ins.a] & 0xFF
            pc = program.halt_pc
        else:
            raise ValueError(f"unknown op {op!r}")
        if trace:
            tr_state.append((pc, list(regs), list(mem)))
    return RunResult(
        return_value=regs[0] & 0xFF, memory=mem, trace=tr, cycles=cycles, states=tr_state
    )
