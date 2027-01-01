# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
"""Core WebAssembly MVP (i32) binary frontend lowered into :mod:`mnimost.ir`.

The wasm module is parsed from the real binary format (sections, locals,
structured ``block``/``loop``/``if``, ``br``/``br_if``, i32 instructions and
active linear-memory data segments).  Lowering targets Mnimost's byte-wide IR:
each wasm ``i32`` value is represented by four little-endian IR byte registers,
so arithmetic, bitwise ops, comparisons, shifts and linear-memory accesses keep
their full 32-bit semantics even though the weight machine itself is byte
addressed.

Linear memory is mapped through its low byte into the compiler's small RAM
window (``ram_size`` power-of-two bytes, at most 256).  Clang's wasm linker
places static data at page-aligned addresses such as 1024, whose low byte is 0,
so the usual ``--global-base=0`` / small-data C programs map naturally into the
window; addresses above 255 alias modulo the window.

Supported instruction subset: ``local.get/set/tee``, ``global.get/set``,
``i32.const``, ``i32.eqz/eq/ne/lt/gt/le/ge`` (signed and unsigned),
``i32.add/sub/mul/div_s/div_u/rem_s/rem_u/and/or/xor/shl/shr_s/shr_u/rotl/rotr``,
``i32.extend8_s/extend16_s``, ``i32.load/store`` plus 8/16-bit variants,
``block``/``loop``/``if``/``else``/``end``, ``br``/``br_if``/``br_table``,
``call`` (direct intra-module calls are inlined; recursion is rejected),
``return``, ``select``, ``drop`` and ``nop``.  Active data/global offsets must
be single ``i32.const`` expressions.  Not yet lowered: ``clz``/``ctz``/
``popcnt``, i64/f32/f64 ops, ``call_indirect``, ``memory.size/grow`` and
``unreachable``; these raise ``WasmError``.  Division by zero has no trap in
the weight machine and is undefined (avoid it in programs you run).

Memory used without active data segments (typical for ``.bss``-only C)
defaults to the full 256-byte window and prints a warning, because a tiny
window silently aliases most accesses; pass ``--ram-size`` to pin a smaller
window when the program fits one.
Host function arguments are passed as the low byte of each i32 parameter (the
high bytes start zero), and the host return value is the low byte of the i32
result.

After ``unreachable`` or an unconditional ``br``, wasm's stack is polymorphic;
this lowerer tracks the stack literally, so contrived valid dead code after
such an instruction can raise a spurious ``WasmError``.  Clang output does not
rely on that pattern.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from .ir import Instr, Program, allocate_registers


class WasmError(ValueError):
    pass


# ---------------------------------------------------------------------------
# Tiny binary reader / wasm structures

class _Reader:
    def __init__(self, data: bytes):
        self.data = data
        self.i = 0

    def eof(self) -> bool:
        return self.i >= len(self.data)

    def byte(self) -> int:
        if self.i >= len(self.data):
            raise WasmError("unexpected end of wasm")
        b = self.data[self.i]
        self.i += 1
        return b

    def bytes(self, n: int) -> bytes:
        if self.i + n > len(self.data):
            raise WasmError("unexpected end of wasm")
        out = self.data[self.i : self.i + n]
        self.i += n
        return out

    def uleb(self) -> int:
        r = 0
        shift = 0
        while True:
            b = self.byte()
            r |= (b & 0x7F) << shift
            if not (b & 0x80):
                return r
            shift += 7
            if shift > 70:
                raise WasmError("uleb128 too long")

    def sleb(self, bits: int = 32) -> int:
        r = 0
        shift = 0
        while True:
            b = self.byte()
            r |= (b & 0x7F) << shift
            shift += 7
            if not (b & 0x80):
                if shift < bits and (b & 0x40):
                    r |= -(1 << shift)
                break
            if shift > 70:
                raise WasmError("sleb128 too long")
        mask = (1 << bits) - 1
        r &= mask
        if r >= 1 << (bits - 1):
            r -= 1 << bits
        return r

    def name(self) -> str:
        n = self.uleb()
        return self.bytes(n).decode("utf-8", errors="replace")


@dataclass
class FuncType:
    params: list[str]
    results: list[str]


@dataclass
class WasmNode:
    op: str
    imm: Any = None
    body: list["WasmNode"] = field(default_factory=list)
    orelse: list["WasmNode"] = field(default_factory=list)


@dataclass
class WasmFunction:
    type_idx: int
    locals: list[str]
    body: list[WasmNode]


@dataclass
class WasmGlobal:
    valtype: str
    mutable: bool
    init: int


@dataclass
class WasmModule:
    types: list[FuncType] = field(default_factory=list)
    func_type_indices: list[int] = field(default_factory=list)
    funcs: list[WasmFunction] = field(default_factory=list)
    exports: dict[str, tuple[int, int]] = field(default_factory=dict)
    globals: list[WasmGlobal] = field(default_factory=list)
    data_segments: list[tuple[int, bytes]] = field(default_factory=list)
    memory_pages: int = 0


_VALTYPE = {0x7F: "i32", 0x7E: "i64", 0x7D: "f32", 0x7C: "f64"}


def _parse_blocktype(r: _Reader) -> str | None:
    pos = r.i
    b = r.byte()
    if b == 0x40:
        return None
    if b in _VALTYPE:
        return _VALTYPE[b]
    # type index encoded as signed LEB; not supported as a block result type
    r.i = pos
    _ = r.sleb(33)
    raise WasmError("non-empty block types (type-index blocktype) are not supported")


def _parse_memarg(r: _Reader) -> tuple[int, int]:
    align = r.uleb()
    offset = r.uleb()
    return align, offset


# opcode names for no-immediate i32/control/memory instructions
_SIMPLE_OPS: dict[int, str] = {
    0x00: "unreachable", 0x01: "nop", 0x0F: "return", 0x1A: "drop", 0x1B: "select",
    0x20: "local.get", 0x21: "local.set", 0x22: "local.tee",
    0x23: "global.get", 0x24: "global.set",
    0x28: "i32.load", 0x29: "i64.load", 0x2A: "f32.load", 0x2B: "f64.load",
    0x2C: "i32.load8_s", 0x2D: "i32.load8_u", 0x2E: "i32.load16_s", 0x2F: "i32.load16_u",
    0x36: "i32.store", 0x37: "i64.store", 0x38: "f32.store", 0x39: "f64.store",
    0x3A: "i32.store8", 0x3B: "i32.store16",
    0x3F: "memory.size", 0x40: "memory.grow",
    0x45: "i32.eqz", 0x46: "i32.eq", 0x47: "i32.ne",
    0x48: "i32.lt_s", 0x49: "i32.lt_u", 0x4A: "i32.gt_s", 0x4B: "i32.gt_u",
    0x4C: "i32.le_s", 0x4D: "i32.le_u", 0x4E: "i32.ge_s", 0x4F: "i32.ge_u",
    0x67: "i32.clz", 0x68: "i32.ctz", 0x69: "i32.popcnt",
    0x6A: "i32.add", 0x6B: "i32.sub", 0x6C: "i32.mul",
    0x6D: "i32.div_s", 0x6E: "i32.div_u", 0x6F: "i32.rem_s", 0x70: "i32.rem_u",
    0x71: "i32.and", 0x72: "i32.or", 0x73: "i32.xor",
    0x74: "i32.shl", 0x75: "i32.shr_s", 0x76: "i32.shr_u",
    0x77: "i32.rotl", 0x78: "i32.rotr",
    0x79: "i64.clz", 0x7A: "i64.ctz", 0x7B: "i64.popcnt",
    0x7C: "i64.add", 0x7D: "i64.sub", 0x7E: "i64.mul",
    0x7F: "i64.div_s", 0x80: "i64.div_u", 0x81: "i64.rem_s", 0x82: "i64.rem_u",
    0x83: "i64.and", 0x84: "i64.or", 0x85: "i64.xor",
    0x86: "i64.shl", 0x87: "i64.shr_s", 0x88: "i64.shr_u",
    0x89: "i64.rotl", 0x8A: "i64.rotr",
    0xA7: "i32.wrap_i64", 0xAC: "i64.extend_i32_s", 0xAD: "i64.extend_i32_u",
    0xC0: "i32.extend8_s", 0xC1: "i32.extend16_s",
}


def _parse_nodes(r: _Reader) -> tuple[list[WasmNode], str]:
    nodes: list[WasmNode] = []
    while True:
        if r.eof():
            raise WasmError("unterminated wasm instruction sequence")
        op = r.byte()
        if op == 0x0B:
            return nodes, "end"
        if op == 0x05:
            return nodes, "else"
        if op in (0x02, 0x03):  # block / loop
            kind = "block" if op == 0x02 else "loop"
            bt = _parse_blocktype(r)
            if bt is not None:
                raise WasmError(f"{kind} with result type {bt!r} is not supported")
            body, term = _parse_nodes(r)
            if term != "end":
                raise WasmError("expected end for block/loop")
            nodes.append(WasmNode(kind, body=body))
            continue
        if op == 0x04:  # if
            bt = _parse_blocktype(r)
            if bt is not None:
                raise WasmError("if with result type is not supported")
            then_body, term = _parse_nodes(r)
            else_body: list[WasmNode] = []
            if term == "else":
                else_body, term2 = _parse_nodes(r)
                if term2 != "end":
                    raise WasmError("expected end for if")
            elif term != "end":
                raise WasmError("expected end for if")
            nodes.append(WasmNode("if", body=then_body, orelse=else_body))
            continue
        if op in (0x0C, 0x0D):  # br / br_if
            depth = r.uleb()
            nodes.append(WasmNode("br" if op == 0x0C else "br_if", imm=depth))
            continue
        if op == 0x0E:  # br_table
            n = r.uleb()
            targets = [r.uleb() for _ in range(n)]
            default = r.uleb()
            nodes.append(WasmNode("br_table", imm=(targets, default)))
            continue
        if op in (0x20, 0x21, 0x22):  # local.get / set / tee
            nodes.append(WasmNode(_SIMPLE_OPS[op], imm=r.uleb()))
            continue
        if op in (0x23, 0x24):  # global.get / set
            nodes.append(WasmNode(_SIMPLE_OPS[op], imm=r.uleb()))
            continue
        if op == 0x10:  # call
            nodes.append(WasmNode("call", imm=r.uleb()))
            continue
        if op == 0x11:  # call_indirect
            type_idx = r.uleb(); table_idx = r.uleb()
            nodes.append(WasmNode("call_indirect", imm=(type_idx, table_idx)))
            continue
        if op == 0x41:  # i32.const
            nodes.append(WasmNode("i32.const", imm=r.sleb(32)))
            continue
        if op == 0x42:  # i64.const
            nodes.append(WasmNode("i64.const", imm=r.sleb(64)))
            continue
        if op == 0x43:  # f32.const
            nodes.append(WasmNode("f32.const", imm=r.bytes(4)))
            continue
        if op == 0x44:  # f64.const
            nodes.append(WasmNode("f64.const", imm=r.bytes(8)))
            continue
        if 0x28 <= op <= 0x3E:
            align, offset = _parse_memarg(r)
            nodes.append(WasmNode(_SIMPLE_OPS[op], imm=(align, offset)))
            continue
        if op in (0x3F, 0x40):
            # reserved memory index byte (0 in MVP)
            _ = r.byte()
            nodes.append(WasmNode(_SIMPLE_OPS[op]))
            continue
        if op in _SIMPLE_OPS:
            nodes.append(WasmNode(_SIMPLE_OPS[op]))
            continue
        raise WasmError(f"unsupported wasm opcode 0x{op:02x} at byte {r.i - 1}")


def parse_wasm(data: bytes) -> WasmModule:
    r = _Reader(data)
    magic = r.bytes(4)
    version = r.bytes(4)
    if magic != b"\x00asm" or version != b"\x01\x00\x00\x00":
        raise WasmError("not a wasm MVP binary")
    mod = WasmModule()
    code_bodies: list[tuple[int, list[str], list[WasmNode]]] = []
    while not r.eof():
        sid = r.byte()
        size = r.uleb()
        sec = _Reader(r.bytes(size))
        if sid == 0:  # custom
            continue
        if sid == 1:  # type
            n = sec.uleb()
            for _ in range(n):
                if sec.byte() != 0x60:
                    raise WasmError("bad func type form")
                np = sec.uleb()
                params = [_VALTYPE.get(sec.byte(), "?") for _ in range(np)]
                nr = sec.uleb()
                results = [_VALTYPE.get(sec.byte(), "?") for _ in range(nr)]
                mod.types.append(FuncType(params, results))
        elif sid == 2:  # import
            n = sec.uleb()
            if n:
                raise WasmError("imports are not supported by the wasm subset")
        elif sid == 3:  # function
            n = sec.uleb()
            mod.func_type_indices = [sec.uleb() for _ in range(n)]
        elif sid == 4:  # table
            n = sec.uleb()
            for _ in range(n):
                sec.byte()  # elemtype
                flags = sec.uleb()
                _ = sec.uleb()  # min
                if flags & 1:
                    _ = sec.uleb()  # max
        elif sid == 5:  # memory
            n = sec.uleb()
            for _ in range(n):
                flags = sec.uleb()
                mn = sec.uleb()
                if flags & 1:
                    _ = sec.uleb()
                mod.memory_pages = max(mod.memory_pages, mn)
        elif sid == 6:  # global
            n = sec.uleb()
            for _ in range(n):
                vt = _VALTYPE.get(sec.byte(), "?")
                mut = bool(sec.byte())
                expr_nodes, _ = _parse_nodes(sec)
                if len(expr_nodes) != 1 or expr_nodes[0].op != "i32.const":
                    raise WasmError("global initializer must be a single i32.const")
                val = int(expr_nodes[0].imm)
                mod.globals.append(WasmGlobal(vt, mut, val & 0xFFFFFFFF))
        elif sid == 7:  # export
            n = sec.uleb()
            for _ in range(n):
                nm = sec.name()
                kind = sec.byte()
                idx = sec.uleb()
                mod.exports[nm] = (kind, idx)
        elif sid == 9:  # element
            n = sec.uleb()
            for _ in range(n):
                flags = sec.uleb()
                if flags == 0:
                    _ = _parse_nodes(sec)
                    cnt = sec.uleb()
                    for _ in range(cnt):
                        sec.uleb()
                else:
                    raise WasmError("unsupported element segment form")
        elif sid == 10:  # code
            n = sec.uleb()
            for _ in range(n):
                body_size = sec.uleb()
                body_r = _Reader(sec.bytes(body_size))
                ngroups = body_r.uleb()
                locs: list[str] = []
                for _ in range(ngroups):
                    cnt = body_r.uleb()
                    vt = _VALTYPE.get(body_r.byte(), "?")
                    locs.extend([vt] * cnt)
                nodes, term = _parse_nodes(body_r)
                if term != "end":
                    raise WasmError("function body missing end")
                if not body_r.eof():
                    raise WasmError("trailing bytes in function body")
                code_bodies.append((0, locs, nodes))
        elif sid == 11:  # data
            n = sec.uleb()
            for _ in range(n):
                flags = sec.uleb()
                if flags == 0:
                    expr_nodes, _ = _parse_nodes(sec)
                    if len(expr_nodes) != 1 or expr_nodes[0].op != "i32.const":
                        raise WasmError("data segment offset must be a single i32.const")
                    off = int(expr_nodes[0].imm) & 0xFFFFFFFF
                    ln = sec.uleb()
                    mod.data_segments.append((off, sec.bytes(ln)))
                elif flags == 1:
                    ln = sec.uleb()
                    sec.bytes(ln)
                else:
                    raise WasmError(f"unsupported data segment flags {flags}")
        elif sid == 12:  # datacount
            _ = sec.uleb()
        else:
            # Unknown/unsupported section: fail loudly rather than misparse.
            raise WasmError(f"unsupported wasm section id {sid}")
    if len(code_bodies) != len(mod.func_type_indices):
        raise WasmError("function/code section count mismatch")
    for ti, (_, locs, nodes) in zip(mod.func_type_indices, code_bodies):
        mod.funcs.append(WasmFunction(ti, locs, nodes))
    return mod


# ---------------------------------------------------------------------------
# Lowering: wasm stack machine -> byte-wide IR (each i32 = 4 byte registers)

@dataclass
class _Val:
    regs: tuple[int, int, int, int]
    const: int | None = None


class WasmLowerer:
    def __init__(self, module: WasmModule, func_index: int, *, name: str = "wasm", ram_size: int | None = None):
        self.mod = module
        self.func_index = func_index
        self.func = module.funcs[func_index]
        self.ftype = module.types[self.func.type_idx]
        if any(t != "i32" for t in self.ftype.params):
            raise WasmError("only i32 function parameters are supported")
        if any(t != "i32" for t in self.ftype.results) or len(self.ftype.results) > 1:
            raise WasmError("only zero or one i32 function result is supported")
        self.name = name
        self.code: list[Instr] = []
        self.num_regs = 0
        self.reg_names: dict[int, str] = {}
        self.labels: dict[int, int] = {}
        self.label_patches: list[tuple[int, str, int | None]] = []  # (instr idx, field, label)
        self._label_id = 0
        self.stack: list[_Val] = []
        self._const_prologue: list[Instr] = []
        self._in_body = False
        self.local_regs: list[tuple[int, int, int, int]] = []
        self.global_regs: dict[int, tuple[int, int, int, int]] = {}
        self.params = list(self.ftype.params)
        self._call_stack: list[int] = [func_index]
        self._inline_return: tuple[tuple[int, int, int, int] | None, int] | None = None

        uses_mem = any(self._node_uses_memory(n) for n in self.func.body)
        self.uses_memory = uses_mem
        # Determine RAM window.
        if not uses_mem:
            self.ram_size = 0 if ram_size is None else int(ram_size)
        else:
            if ram_size is not None:
                self.ram_size = int(ram_size)
            elif module.data_segments:
                need = 4
                for off, data in module.data_segments:
                    lo = off & 0xFF
                    # IR addresses are 8 bits: the window can never exceed 256.
                    need = max(need, min(256, lo + len(data)))
                rs = 1
                while rs < need:
                    rs *= 2
                self.ram_size = rs
            else:
                # Memory is used but no active data segment pins the layout
                # (typical for .bss-only C).  A tiny window silently aliases
                # nearly every access, so use the full 8-bit address space.
                self.ram_size = 256
                print(
                    "warning: wasm module uses memory without active data segments; "
                    "defaulting RAM window to 256 bytes (pass --ram-size to reduce it)",
                    file=sys.stderr,
                )
        if self.ram_size > 256:
            raise WasmError(
                f"RAM window {self.ram_size} bytes exceeds the 8-bit address space (max 256)"
            )
        if self.ram_size and (self.ram_size & (self.ram_size - 1)):
            raise WasmError("ram_size must be a power of two")

        # Parameter low byte registers must be the Program input registers 0..n-1.
        low_regs: list[int] = []
        for i in range(len(self.params)):
            low_regs.append(self.new_reg(f"arg{i}"))
        # Now allocate the upper bytes of parameter locals and zero them.
        for i in range(len(self.params)):
            b1 = self.new_reg(f"arg{i}_b1"); self.emit("CONST", b1, 0)
            b2 = self.new_reg(f"arg{i}_b2"); self.emit("CONST", b2, 0)
            b3 = self.new_reg(f"arg{i}_b3"); self.emit("CONST", b3, 0)
            self.local_regs.append((low_regs[i], b1, b2, b3))
        # Cached immutable byte constants used by helper sequences.
        self.bc: dict[int, int] = {}
        for v in (0, 1, 31, 128, 255):
            r = self.new_reg(f"const{v}")
            self.emit("CONST", r, v)
            self.bc[v] = r
        self.c0 = self.bc[0]; self.c1 = self.bc[1]
        self.c31 = self.bc[31]; self.c128 = self.bc[128]; self.c255 = self.bc[255]
        # Zero-initialize declared locals.
        for j, vt in enumerate(self.func.locals):
            if vt != "i32":
                raise WasmError("only i32 locals are supported")
            regs = []
            for b in range(4):
                r = self.new_reg(f"local{len(self.params) + j}_b{b}")
                self.emit("CONST", r, 0)
                regs.append(r)
            self.local_regs.append(tuple(regs))  # type: ignore[arg-type]
        # Materialize globals referenced by the entry function or any
        # intra-module callee that can be inlined.
        used_globals: set[int] = set()
        for fn in module.funcs:
            self._collect_globals(fn.body, used_globals)
        for gi in sorted(used_globals):
            if gi >= len(module.globals):
                raise WasmError(f"global index {gi} out of range")
            g = module.globals[gi]
            gval = (int(g.init) & 0xFFFFFFFF) if g.valtype == "i32" else 0
            regs = []
            for b in range(4):
                r = self.new_reg(f"global{gi}_b{b}")
                self.emit("CONST", r, (gval >> (8 * b)) & 0xFF)
                regs.append(r)
            self.global_regs[gi] = tuple(regs)  # type: ignore[assignment]
        self.labels_stack: list[tuple[str, int]] = []

    # ------------------------------------------------------------- utilities
    def _collect_globals(self, nodes: list[WasmNode], out: set[int]) -> None:
        for n in nodes:
            if n.op in ("global.get", "global.set"):
                out.add(int(n.imm))
            self._collect_globals(n.body, out)
            self._collect_globals(n.orelse, out)

    def _node_uses_memory(self, n: WasmNode) -> bool:
        if n.op.startswith("i32.load") or n.op.startswith("i32.store"):
            return True
        return any(self._node_uses_memory(c) for c in n.body) or any(self._node_uses_memory(c) for c in n.orelse)

    def new_reg(self, name: str = "t") -> int:
        r = self.num_regs
        self.num_regs += 1
        self.reg_names[r] = name
        return r

    def emit(self, op: str, dst: int | None = None, a: Any = None, b: Any = None, c: Any = None) -> int:
        self.code.append(Instr(op, dst, a, b, c))
        return len(self.code) - 1

    def new_label(self) -> int:
        self._label_id += 1
        return self._label_id

    def bind(self, label: int) -> None:
        self.labels[label] = len(self.code)

    def _patch(self, idx: int, field: str, label: int) -> None:
        self.label_patches.append((idx, field, label))

    def jmp(self, label: int) -> None:
        idx = self.emit("JMP", None, None)
        self._patch(idx, "a", label)

    def br_if(self, cond: int, true_label: int, false_label: int | None = None) -> None:
        idx = self.emit("BR_IF", None, cond, None, None)
        self._patch(idx, "b", true_label)
        if false_label is None:
            self.code[idx].c = idx + 1  # fallthrough
        else:
            self._patch(idx, "c", false_label)

    def _resolve(self) -> list[Instr]:
        for idx, field, label in self.label_patches:
            if label not in self.labels:
                raise WasmError(f"unbound IR label {label}")
            setattr(self.code[idx], field, self.labels[label])
        # Also resolve any remaining numeric-looking fields if later needed.
        return self.code

    def _regs(self, v: _Val | tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        return v.regs if isinstance(v, _Val) else v

    def _copy_bytes(self, src: tuple[int, int, int, int], prefix: str = "cp") -> tuple[int, int, int, int]:
        out = []
        for i in range(4):
            r = self.new_reg(f"{prefix}{i}")
            self.emit("MOV", r, src[i])
            out.append(r)
        return tuple(out)  # type: ignore[return-value]

    def _mov_into(self, dst: tuple[int, int, int, int], src: tuple[int, int, int, int]) -> None:
        for i in range(4):
            self.emit("MOV", dst[i], src[i])

    def _const_byte(self, v: int) -> int:
        v &= 0xFF
        if v in self.bc:
            return self.bc[v]
        r = self.new_reg(f"const{v}")
        ins = Instr("CONST", r, v)
        if self._in_body:
            # First use may be inside a loop/branch; hoist to entry so the
            # definition dominates every use of this cached constant.
            self._const_prologue.append(ins)
        else:
            self.code.append(ins)
        self.bc[v] = r
        return r

    def _val_const(self, value: int) -> _Val:
        value &= 0xFFFFFFFF
        regs = []
        for b in range(4):
            byte = (value >> (8 * b)) & 0xFF
            regs.append(self._const_byte(byte))
        return _Val(tuple(regs), value)  # type: ignore[arg-type]

    def _zero_val(self) -> _Val:
        return _Val((self.c0, self.c0, self.c0, self.c0), 0)

    def _pop(self) -> _Val:
        if not self.stack:
            raise WasmError("wasm operand stack underflow")
        return self.stack.pop()

    def _push(self, v: _Val) -> None:
        self.stack.append(v)

    def _truthy(self, v: _Val) -> int:
        if v.const is not None:
            return self.c1 if (v.const & 0xFFFFFFFF) != 0 else self.c0
        a = self.new_reg("truth_a"); self.emit("OR", a, v.regs[0], v.regs[1])
        b = self.new_reg("truth_b"); self.emit("OR", b, v.regs[2], v.regs[3])
        r = self.new_reg("truth"); self.emit("OR", r, a, b)
        return r

    def _not_bool(self, reg: int) -> int:
        r = self.new_reg("notb")
        self.emit("XOR", r, reg, self.c1)
        return r

    # ---------------------------------------------------------- 32-bit ops
    def _and32(self, A: tuple[int, ...], B: tuple[int, ...]) -> tuple[int, int, int, int]:
        out = []
        for i in range(4):
            r = self.new_reg("and32")
            self.emit("AND", r, A[i], B[i])
            out.append(r)
        return tuple(out)  # type: ignore[return-value]

    def _or32(self, A: tuple[int, ...], B: tuple[int, ...]) -> tuple[int, int, int, int]:
        out = []
        for i in range(4):
            r = self.new_reg("or32")
            self.emit("OR", r, A[i], B[i])
            out.append(r)
        return tuple(out)  # type: ignore[return-value]

    def _xor32(self, A: tuple[int, ...], B: tuple[int, ...]) -> tuple[int, int, int, int]:
        out = []
        for i in range(4):
            r = self.new_reg("xor32")
            self.emit("XOR", r, A[i], B[i])
            out.append(r)
        return tuple(out)  # type: ignore[return-value]

    def _add32(self, A: tuple[int, ...], B: tuple[int, ...]) -> tuple[int, int, int, int]:
        out: list[int] = []
        carry: int | None = None
        for i in range(4):
            t = self.new_reg("add_t"); self.emit("ADD", t, A[i], B[i])
            c1 = self.new_reg("add_c1"); self.emit("CMP_LT", c1, t, A[i])
            if carry is None:
                out.append(t)
                carry = c1
            else:
                o = self.new_reg("add_o"); self.emit("ADD", o, t, carry)
                c2 = self.new_reg("add_c2"); self.emit("CMP_LT", c2, o, t)
                cn = self.new_reg("add_cn"); self.emit("OR", cn, c1, c2)
                out.append(o)
                carry = cn
        return tuple(out)  # type: ignore[return-value]

    def _sub32(self, A: tuple[int, ...], B: tuple[int, ...]) -> tuple[int, int, int, int]:
        out: list[int] = []
        borrow: int | None = None
        for i in range(4):
            t = self.new_reg("sub_t"); self.emit("SUB", t, A[i], B[i])
            if i == 3:
                if borrow is None:
                    out.append(t)
                else:
                    o = self.new_reg("sub_o"); self.emit("SUB", o, t, borrow)
                    out.append(o)
                break
            if borrow is None:
                out.append(t)
                br = self.new_reg("sub_b"); self.emit("CMP_LT", br, A[i], B[i])
                borrow = br
            else:
                o = self.new_reg("sub_o"); self.emit("SUB", o, t, borrow)
                b1 = self.new_reg("sub_b1"); self.emit("CMP_LT", b1, A[i], B[i])
                b2 = self.new_reg("sub_b2"); self.emit("CMP_LT", b2, t, borrow)
                bn = self.new_reg("sub_bn"); self.emit("OR", bn, b1, b2)
                out.append(o)
                borrow = bn
        return tuple(out)  # type: ignore[return-value]

    def _shl1_regs(self, A: tuple[int, ...]) -> tuple[int, int, int, int]:
        s0 = self.new_reg("shl0"); self.emit("SHL", s0, A[0], 1)
        out = [s0]
        for i in range(1, 4):
            lo = self.new_reg("shl_lo"); self.emit("SHL", lo, A[i], 1)
            hi = self.new_reg("shl_hi"); self.emit("SHR", hi, A[i - 1], 7)
            o = self.new_reg("shl_o"); self.emit("OR", o, lo, hi)
            out.append(o)
        return tuple(out)  # type: ignore[return-value]

    def _shr_u1_regs(self, A: tuple[int, ...]) -> tuple[int, int, int, int]:
        out = [0, 0, 0, 0]
        h0 = self.new_reg("shru3"); self.emit("SHR", h0, A[3], 1)
        out[3] = h0
        for i in (2, 1, 0):
            lo = self.new_reg("shru_lo"); self.emit("SHR", lo, A[i], 1)
            hi = self.new_reg("shru_hi"); self.emit("SHL", hi, A[i + 1], 7)
            o = self.new_reg("shru_o"); self.emit("OR", o, lo, hi)
            out[i] = o
        return tuple(out)  # type: ignore[return-value]

    def _shr_s1_regs(self, A: tuple[int, ...]) -> tuple[int, int, int, int]:
        sign = self.new_reg("sra_sign"); self.emit("SHR", sign, A[3], 7)
        sm = self.new_reg("sra_sm"); self.emit("SUB", sm, self.c0, sign)
        fill = self.new_reg("sra_fill"); self.emit("AND", fill, sm, self.c128)
        base = list(self._shr_u1_regs(A))
        o3 = self.new_reg("sra_o3"); self.emit("OR", o3, base[3], fill)
        base[3] = o3
        return tuple(base)  # type: ignore[return-value]

    def _shl32_const(self, A: tuple[int, ...], k: int) -> tuple[int, int, int, int]:
        k &= 31
        if k == 0:
            return tuple(A)  # type: ignore[return-value]
        bs, bit = divmod(k, 8)
        out: list[int] = [self.c0, self.c0, self.c0, self.c0]
        for i in range(4):
            j = i - bs
            if j < 0:
                out[i] = self.c0
                continue
            if bit == 0:
                out[i] = A[j]
            else:
                lo = self.new_reg("shlc_lo"); self.emit("SHL", lo, A[j], bit)
                if j - 1 >= 0:
                    hi = self.new_reg("shlc_hi"); self.emit("SHR", hi, A[j - 1], 8 - bit)
                    o = self.new_reg("shlc_o"); self.emit("OR", o, lo, hi)
                    out[i] = o
                else:
                    out[i] = lo
        return tuple(out)  # type: ignore[return-value]

    def _shr_u32_const(self, A: tuple[int, ...], k: int) -> tuple[int, int, int, int]:
        k &= 31
        if k == 0:
            return tuple(A)  # type: ignore[return-value]
        bs, bit = divmod(k, 8)
        out: list[int] = [self.c0, self.c0, self.c0, self.c0]
        for i in range(4):
            j = i + bs
            if j > 3:
                out[i] = self.c0
                continue
            if bit == 0:
                out[i] = A[j]
            else:
                lo = self.new_reg("shruc_lo"); self.emit("SHR", lo, A[j], bit)
                if j + 1 <= 3:
                    hi = self.new_reg("shruc_hi"); self.emit("SHL", hi, A[j + 1], 8 - bit)
                    o = self.new_reg("shruc_o"); self.emit("OR", o, lo, hi)
                    out[i] = o
                else:
                    out[i] = lo
        return tuple(out)  # type: ignore[return-value]

    def _shr_s32_const(self, A: tuple[int, ...], k: int) -> tuple[int, int, int, int]:
        k &= 31
        if k == 0:
            return tuple(A)  # type: ignore[return-value]
        logical = self._shr_u32_const(A, k)
        sign = self.new_reg("srac_sign"); self.emit("SHR", sign, A[3], 7)
        sm = self.new_reg("srac_sm"); self.emit("SUB", sm, self.c0, sign)
        fill = self._shl32_const((sm, sm, sm, sm), 32 - k)
        return self._or32(logical, fill)

    def _shift_dyn(self, A: _Val, cnt: _Val, kind: str) -> _Val:
        # wasm masks the shift count mod 32; loop one bit at a time.
        n = self.new_reg("shn")
        self.emit("AND", n, cnt.regs[0], self.c31)
        res = list(self._copy_bytes(A.regs, "shres"))
        start = self.new_label()
        self.bind(start)
        nonzero = self.new_reg("shnz")
        self.emit("OR", nonzero, n, self.c0)  # copy nonzero value, still !=0 when n!=0
        body = self.new_label(); done = self.new_label()
        self.br_if(nonzero, body, done)
        self.bind(body)
        if kind == "shl":
            nxt = self._shl1_regs(tuple(res))
        elif kind == "shr_u":
            nxt = self._shr_u1_regs(tuple(res))
        else:
            nxt = self._shr_s1_regs(tuple(res))
        for i in range(4):
            self.emit("MOV", res[i], nxt[i])
        self.emit("SUB", n, n, self.c1)
        self.jmp(start)
        self.bind(done)
        return _Val(tuple(res), None)  # type: ignore[arg-type]

    def _mul32(self, A: _Val, B: _Val) -> _Val:
        if A.const == 0 or B.const == 0:
            return self._zero_val()
        if A.const == 1:
            return _Val(self._copy_bytes(B.regs), None)
        if B.const == 1:
            return _Val(self._copy_bytes(A.regs), None)
        if A.const is not None and B.const is not None:
            return self._val_const((A.const * B.const) & 0xFFFFFFFF)
        # Shift-add loop over bits of B (32 iterations max).
        res = [self.new_reg("mul_r") for _ in range(4)]
        m = [self.new_reg("mul_m") for _ in range(4)]  # multiplicand
        n = [self.new_reg("mul_n") for _ in range(4)]  # multiplier
        for i in range(4):
            self.emit("MOV", res[i], self.c0)
            self.emit("MOV", m[i], A.regs[i])
            self.emit("MOV", n[i], B.regs[i])
        loop = self.new_label(); body = self.new_label(); exit_lbl = self.new_label()
        self.bind(loop)
        nz = self._truthy(_Val(tuple(n), None))  # type: ignore[arg-type]
        self.br_if(nz, body, exit_lbl)
        self.bind(body)
        low = self.new_reg("mul_low"); self.emit("AND", low, n[0], self.c1)
        do_add = self.new_label(); after_add = self.new_label()
        self.br_if(low, do_add, after_add)
        self.bind(do_add)
        added = self._add32(tuple(res), tuple(m))
        for i in range(4):
            self.emit("MOV", res[i], added[i])
        self.jmp(after_add)
        self.bind(after_add)
        m2 = self._shl1_regs(tuple(m))
        n2 = self._shr_u1_regs(tuple(n))
        for i in range(4):
            self.emit("MOV", m[i], m2[i])
            self.emit("MOV", n[i], n2[i])
        self.jmp(loop)
        self.bind(exit_lbl)
        return _Val(tuple(res), None)  # type: ignore[arg-type]

    def _neg32(self, A: tuple[int, ...]) -> tuple[int, int, int, int]:
        return self._sub32((self.c0, self.c0, self.c0, self.c0), tuple(A))

    def _cond_neg32(self, regs: tuple[int, ...], sign: int) -> tuple[int, int, int, int]:
        res = [self.new_reg("cneg") for _ in range(4)]
        for i in range(4):
            self.emit("MOV", res[i], regs[i])
        neg = self._neg32(regs)
        neg_lbl = self.new_label()
        done_lbl = self.new_label()
        self.br_if(sign, neg_lbl, done_lbl)
        self.bind(neg_lbl)
        for i in range(4):
            self.emit("MOV", res[i], neg[i])
        self.bind(done_lbl)
        return tuple(res)  # type: ignore[return-value]

    def _divrem_u32(self, A: _Val, B: _Val) -> tuple[tuple[int, ...], tuple[int, ...]]:
        q = [self.new_reg("div_q") for _ in range(4)]
        rem = [self.new_reg("div_r") for _ in range(4)]
        ash = [self.new_reg("div_a") for _ in range(4)]
        for i in range(4):
            self.emit("MOV", q[i], self.c0)
            self.emit("MOV", rem[i], self.c0)
            self.emit("MOV", ash[i], A.regs[i])
        n = self.new_reg("div_n"); self.emit("CONST", n, 32)
        b_regs = tuple(B.regs)
        loop_lbl = self.new_label()
        body_lbl = self.new_label()
        done_lbl = self.new_label()
        self.bind(loop_lbl)
        self.br_if(n, body_lbl, done_lbl)
        self.bind(body_lbl)
        top = self.new_reg("div_top")
        self.emit("SHR", top, ash[3], 7)
        rs = self._shl1_regs(tuple(rem))
        for i in range(4):
            self.emit("MOV", rem[i], rs[i])
        self.emit("OR", rem[0], rem[0], top)
        qs = self._shl1_regs(tuple(q))
        for i in range(4):
            self.emit("MOV", q[i], qs[i])
        lt = self._lt_u32(tuple(rem), b_regs)
        do_sub = self.new_label()
        after = self.new_label()
        self.br_if(lt, after, do_sub)
        self.bind(do_sub)
        diff = self._sub32(tuple(rem), b_regs)
        for i in range(4):
            self.emit("MOV", rem[i], diff[i])
        self.emit("OR", q[0], q[0], self.c1)
        self.bind(after)
        a2 = self._shl1_regs(tuple(ash))
        for i in range(4):
            self.emit("MOV", ash[i], a2[i])
        self.emit("SUB", n, n, self.c1)
        self.jmp(loop_lbl)
        self.bind(done_lbl)
        return tuple(q), tuple(rem)

    def _divrem32(self, A: _Val, B: _Val, *, signed: bool) -> tuple[tuple[int, ...], tuple[int, ...]]:
        if not signed:
            return self._divrem_u32(A, B)
        sa = self.new_reg("div_sa"); self.emit("SHR", sa, A.regs[3], 7)
        sb = self.new_reg("div_sb"); self.emit("SHR", sb, B.regs[3], 7)
        abs_a = self._cond_neg32(tuple(A.regs), sa)
        abs_b = self._cond_neg32(tuple(B.regs), sb)
        q, r = self._divrem_u32(_Val(abs_a, None), _Val(abs_b, None))
        sx = self.new_reg("div_sx"); self.emit("XOR", sx, sa, sb)
        q_signed = self._cond_neg32(q, sx)
        r_signed = self._cond_neg32(r, sa)
        return tuple(q_signed), tuple(r_signed)

    def _eq32(self, A: tuple[int, ...], B: tuple[int, ...]) -> int:
        eqs = []
        for i in range(4):
            e = self.new_reg("eq32"); self.emit("CMP_EQ", e, A[i], B[i])
            eqs.append(e)
        a = self.new_reg("eq32a"); self.emit("AND", a, eqs[0], eqs[1])
        b = self.new_reg("eq32b"); self.emit("AND", b, eqs[2], eqs[3])
        r = self.new_reg("eq32r"); self.emit("AND", r, a, b)
        return r

    def _eqz32(self, A: tuple[int, ...]) -> int:
        a = self.new_reg("eqz_a"); self.emit("OR", a, A[0], A[1])
        b = self.new_reg("eqz_b"); self.emit("OR", b, A[2], A[3])
        c = self.new_reg("eqz_c"); self.emit("OR", c, a, b)
        r = self.new_reg("eqz"); self.emit("CMP_EQ", r, c, self.c0)
        return r

    def _lt_u32(self, A: tuple[int, ...], B: tuple[int, ...]) -> int:
        res = self.c0
        eqpref = self.c1
        for i in (3, 2, 1, 0):
            lt = self.new_reg("ltu"); self.emit("CMP_LT", lt, A[i], B[i])
            term = self.new_reg("ltu_t"); self.emit("AND", term, lt, eqpref)
            nres = self.new_reg("ltu_r"); self.emit("OR", nres, res, term)
            eq = self.new_reg("ltu_e"); self.emit("CMP_EQ", eq, A[i], B[i])
            neq = self.new_reg("ltu_p"); self.emit("AND", neq, eqpref, eq)
            res, eqpref = nres, neq
        return res

    def _lt_s32(self, A: tuple[int, ...], B: tuple[int, ...]) -> int:
        a3 = self.new_reg("lts_a"); self.emit("XOR", a3, A[3], self.c128)
        b3 = self.new_reg("lts_b"); self.emit("XOR", b3, B[3], self.c128)
        return self._lt_u32((A[0], A[1], A[2], a3), (B[0], B[1], B[2], b3))

    def _cmp_result(self, reg: int) -> _Val:
        return _Val((reg, self.c0, self.c0, self.c0), None)

    # ------------------------------------------------------------- memory
    def _effective_addr(self, addr: _Val, offset: int) -> tuple[int, int, int, int]:
        if addr.const is not None:
            return self._val_const((addr.const + offset) & 0xFFFFFFFF).regs
        eff = addr
        if offset:
            eff = _Val(self._add32(eff.regs, self._val_const(offset).regs), None)
        return eff.regs

    def _mem_byte_addr(self, base_reg: int, delta: int) -> int:
        a = self.new_reg("maddr")
        if delta:
            self.emit("ADD", a, base_reg, self._const_byte(delta))
        else:
            self.emit("MOV", a, base_reg)
        mask = self.new_reg("maddr_m")
        self.emit("AND", mask, a, self._const_byte(self.ram_size - 1))
        return mask

    def _load_bytes(self, addr: _Val, offset: int, nbytes: int, signed: bool) -> _Val:
        eff = self._effective_addr(addr, offset)
        out: list[int] = []
        for k in range(nbytes):
            a = self._mem_byte_addr(eff[0], k)
            r = self.new_reg("ld")
            self.emit("LOAD", r, a)
            out.append(r)
        if nbytes == 1:
            if signed:
                sign = self.new_reg("lds"); self.emit("SHR", sign, out[0], 7)
                sm = self.new_reg("ldsm"); self.emit("SUB", sm, self.c0, sign)
                out.extend([sm, sm, sm])
            else:
                out.extend([self.c0, self.c0, self.c0])
        elif nbytes == 2:
            if signed:
                sign = self.new_reg("lds2"); self.emit("SHR", sign, out[1], 7)
                sm = self.new_reg("lds2m"); self.emit("SUB", sm, self.c0, sign)
                out.extend([sm, sm])
            else:
                out.extend([self.c0, self.c0])
        return _Val(tuple(out), None)  # type: ignore[arg-type]

    def _store_bytes(self, addr: _Val, value: _Val, offset: int, nbytes: int) -> None:
        eff = self._effective_addr(addr, offset)
        for k in range(nbytes):
            a = self._mem_byte_addr(eff[0], k)
            self.emit("STORE", None, a, value.regs[k])


    def _emit_function_br_return(self, *, peek: bool = False) -> None:
        if self._inline_return is not None:
            ret_regs, ret_label = self._inline_return
            if self.ftype.results:
                if not self.stack:
                    raise WasmError("br to function with result but stack is empty")
                v = self.stack[-1] if peek else self._pop()
                if ret_regs is None:
                    raise WasmError("inlined call missing result registers")
                self._mov_into(ret_regs, v.regs)
            self.jmp(ret_label)
            return
        if self.ftype.results:
            if not self.stack:
                raise WasmError("br to function with result but stack is empty")
            # br_if keeps its operand on the fallthrough stack: peek, don't pop.
            v = self.stack[-1] if peek else self._pop()
            self.emit("RET", None, v.regs[0])
        else:
            self.emit("RET", None, self.c0)

    def _compile_call(self, func_idx: int) -> None:
        """Inline a direct intra-module call into the current IR program."""
        if func_idx < 0 or func_idx >= len(self.mod.funcs):
            raise WasmError(f"call function index {func_idx} out of range")
        if func_idx in self._call_stack:
            raise WasmError(f"recursive call to function {func_idx} is not supported")
        callee = self.mod.funcs[func_idx]
        ctype = self.mod.types[callee.type_idx]
        if any(t != "i32" for t in ctype.params):
            raise WasmError("callee has non-i32 parameters")
        if any(t != "i32" for t in ctype.results) or len(ctype.results) > 1:
            raise WasmError("callee has unsupported result type/count")

        args: list[_Val] = []
        for _ in range(len(ctype.params)):
            args.append(self._pop())
        args.reverse()

        ret_regs: tuple[int, int, int, int] | None = None
        if ctype.results:
            ret_regs = tuple(self.new_reg(f"call{func_idx}_ret{b}") for b in range(4))  # type: ignore[assignment]
        ret_label = self.new_label()

        saved_state = (
            self.func, self.ftype, self.local_regs, self.labels_stack,
            self._inline_return, self.params,
        )
        self.func = callee
        self.ftype = ctype
        self.labels_stack = []
        self._inline_return = (ret_regs, ret_label)
        self._call_stack.append(func_idx)
        try:
            new_locals: list[tuple[int, int, int, int]] = []
            for i, arg in enumerate(args):
                regs = tuple(self.new_reg(f"call{func_idx}_arg{i}_b{b}") for b in range(4))  # type: ignore[assignment]
                self._mov_into(regs, arg.regs)
                new_locals.append(regs)
            for j, vt in enumerate(callee.locals):
                if vt != "i32":
                    raise WasmError("only i32 locals are supported")
                regs = tuple(self.new_reg(f"call{func_idx}_loc{j}_b{b}") for b in range(4))  # type: ignore[assignment]
                for r in regs:
                    self.emit("CONST", r, 0)
                new_locals.append(regs)
            self.local_regs = new_locals
            self._compile_nodes(callee.body)
            # Fallthrough path of the callee.
            if ret_regs is not None:
                if not self.stack:
                    raise WasmError("callee result missing on fallthrough stack")
                res = self._pop()
                self._mov_into(ret_regs, res.regs)
            self.jmp(ret_label)
            self.bind(ret_label)
        finally:
            self._call_stack.pop()
            (
                self.func, self.ftype, self.local_regs, self.labels_stack,
                self._inline_return, self.params,
            ) = saved_state
        if ret_regs is not None:
            self._push(_Val(ret_regs, None))

    # ----------------------------------------------------- control / dispatch
    def _compile_nodes(self, nodes: list[WasmNode]) -> None:
        for node in nodes:
            self._compile_node(node)

    def _compile_node(self, node: WasmNode) -> None:
        op = node.op
        if op == "block":
            entry = list(self.stack)
            lbl = self.new_label()
            self.labels_stack.append(("block", lbl))
            self._compile_nodes(node.body)
            self.labels_stack.pop()
            self.bind(lbl)
            self.stack = entry
            return
        if op == "loop":
            entry = list(self.stack)
            lbl = self.new_label()
            self.bind(lbl)
            self.labels_stack.append(("loop", lbl))
            self._compile_nodes(node.body)
            self.labels_stack.pop()
            self.stack = entry
            return
        if op == "if":
            cond = self._truthy(self._pop())
            end_lbl = self.new_label()
            then_lbl = self.new_label()
            else_lbl = self.new_label()
            self.br_if(cond, then_lbl, else_lbl)
            base_stack = list(self.stack)
            self.labels_stack.append(("block", end_lbl))
            self.bind(then_lbl)
            self._compile_nodes(node.body)
            self.jmp(end_lbl)
            self.bind(else_lbl)
            self.stack = list(base_stack)
            if node.orelse:
                self._compile_nodes(node.orelse)
            self.bind(end_lbl)
            self.labels_stack.pop()
            self.stack = list(base_stack)
            return
        if op == "br":
            depth = int(node.imm)
            if depth == len(self.labels_stack):
                self._emit_function_br_return()
                return
            if depth > len(self.labels_stack):
                raise WasmError(f"br depth {depth} exceeds label stack")
            _, lbl = self.labels_stack[-1 - depth]
            self.jmp(lbl)
            return
        if op == "br_if":
            depth = int(node.imm)
            if depth > len(self.labels_stack):
                raise WasmError(f"br_if depth {depth} exceeds label stack")
            cond = self._truthy(self._pop())
            if depth == len(self.labels_stack):
                ret_lbl = self.new_label()
                after_lbl = self.new_label()
                self.br_if(cond, ret_lbl, after_lbl)
                self.bind(ret_lbl)
                self._emit_function_br_return(peek=True)
                self.bind(after_lbl)
                return
            _, lbl = self.labels_stack[-1 - depth]
            self.br_if(cond, lbl, None)
            return
        if op == "br_table":
            targets, default = node.imm
            idx_val = self._pop()
            func_ret_lbl: int | None = None
            for i, depth in enumerate(targets):
                depth = int(depth)
                if depth > len(self.labels_stack):
                    raise WasmError(f"br_table depth {depth} exceeds label stack")
                if depth == len(self.labels_stack) and func_ret_lbl is None:
                    func_ret_lbl = self.new_label()
                eq = self._eq32(idx_val.regs, self._val_const(i).regs)
                fall = self.new_label()
                if depth == len(self.labels_stack):
                    self.br_if(eq, func_ret_lbl, fall)  # type: ignore[arg-type]
                else:
                    self.br_if(eq, self.labels_stack[-1 - depth][1], fall)
                self.bind(fall)
            default = int(default)
            if default > len(self.labels_stack):
                raise WasmError(f"br_table default depth {default} exceeds label stack")
            if default == len(self.labels_stack):
                if func_ret_lbl is None:
                    func_ret_lbl = self.new_label()
                self.jmp(func_ret_lbl)
            else:
                self.jmp(self.labels_stack[-1 - default][1])
            if func_ret_lbl is not None:
                self.bind(func_ret_lbl)
                self._emit_function_br_return(peek=True)
            return
        if op == "call":
            self._compile_call(int(node.imm))
            return
        if op == "return":
            if self._inline_return is not None:
                self._emit_function_br_return()
            elif self.ftype.results:
                v = self._pop()
                self.emit("RET", None, v.regs[0])
            else:
                self.emit("RET", None, self.c0)
            return
        if op == "nop":
            return
        if op == "drop":
            self._pop()
            return
        if op == "unreachable":
            raise WasmError("unreachable instruction is not supported")
        if op == "select":
            cond = self._pop()
            b = self._pop()
            a = self._pop()
            c = self._truthy(cond)
            res = [self.new_reg("sel") for _ in range(4)]
            tl = self.new_label(); fl = self.new_label(); el = self.new_label()
            self.br_if(c, tl, fl)
            self.bind(tl)
            self._mov_into(tuple(res), a.regs)  # type: ignore[arg-type]
            self.jmp(el)
            self.bind(fl)
            self._mov_into(tuple(res), b.regs)  # type: ignore[arg-type]
            self.bind(el)
            self._push(_Val(tuple(res), None))  # type: ignore[arg-type]
            return
        if op == "local.get":
            idx = int(node.imm)
            if idx >= len(self.local_regs):
                raise WasmError(f"local index {idx} out of range")
            regs = self._copy_bytes(self.local_regs[idx], "lg")
            self._push(_Val(regs, None))
            return
        if op == "local.set":
            idx = int(node.imm)
            if idx >= len(self.local_regs):
                raise WasmError(f"local index {idx} out of range")
            v = self._pop()
            self._mov_into(self.local_regs[idx], v.regs)
            return
        if op == "local.tee":
            idx = int(node.imm)
            if idx >= len(self.local_regs):
                raise WasmError(f"local index {idx} out of range")
            v = self._pop()
            self._mov_into(self.local_regs[idx], v.regs)
            self._push(v)
            return
        if op == "global.get":
            idx = int(node.imm)
            if idx not in self.global_regs:
                raise WasmError(f"global index {idx} out of range")
            regs = self._copy_bytes(self.global_regs[idx], "gg")
            self._push(_Val(regs, None))
            return
        if op == "global.set":
            idx = int(node.imm)
            if idx not in self.global_regs:
                raise WasmError(f"global index {idx} out of range")
            v = self._pop()
            self._mov_into(self.global_regs[idx], v.regs)
            return
        if op == "i32.const":
            self._push(self._val_const(int(node.imm)))
            return
        # ---------------------------------------------------------- arithmetic
        if op in ("i32.add", "i32.sub", "i32.and", "i32.or", "i32.xor"):
            b = self._pop(); a = self._pop()
            if a.const is not None and b.const is not None:
                if op == "i32.add": val = (a.const + b.const) & 0xFFFFFFFF
                elif op == "i32.sub": val = (a.const - b.const) & 0xFFFFFFFF
                elif op == "i32.and": val = (a.const & b.const) & 0xFFFFFFFF
                elif op == "i32.or": val = (a.const | b.const) & 0xFFFFFFFF
                else: val = (a.const ^ b.const) & 0xFFFFFFFF
                self._push(self._val_const(val))
                return
            if op == "i32.add": regs = self._add32(a.regs, b.regs)
            elif op == "i32.sub": regs = self._sub32(a.regs, b.regs)
            elif op == "i32.and": regs = self._and32(a.regs, b.regs)
            elif op == "i32.or": regs = self._or32(a.regs, b.regs)
            else: regs = self._xor32(a.regs, b.regs)
            self._push(_Val(regs, None))
            return
        if op == "i32.mul":
            b = self._pop(); a = self._pop()
            self._push(self._mul32(a, b))
            return
        if op in ("i32.div_s", "i32.div_u", "i32.rem_s", "i32.rem_u"):
            b = self._pop(); a = self._pop()
            signed = op.endswith("_s")
            want_rem = op.startswith("i32.rem")
            if a.const is not None and b.const is not None and b.const != 0:
                av, bv = int(a.const), int(b.const)
                if signed:
                    if av & 0x80000000:
                        av -= 1 << 32
                    if bv & 0x80000000:
                        bv -= 1 << 32
                    qabs = abs(av) // abs(bv)
                    q = -qabs if (av < 0) ^ (bv < 0) else qabs
                    r = av - q * bv
                else:
                    q = av // bv
                    r = av % bv
                self._push(self._val_const((r if want_rem else q) & 0xFFFFFFFF))
                return
            q, r = self._divrem32(a, b, signed=signed)
            self._push(_Val(r if want_rem else q, None))
            return
        if op in ("i32.shl", "i32.shr_s", "i32.shr_u"):
            cnt = self._pop(); a = self._pop()
            if a.const is not None and cnt.const is not None:
                k = cnt.const & 31
                if op == "i32.shl": val = (a.const << k) & 0xFFFFFFFF
                elif op == "i32.shr_u": val = (a.const & 0xFFFFFFFF) >> k
                else:
                    sx = a.const & 0xFFFFFFFF
                    if sx & 0x80000000: sx -= 1 << 32
                    val = (sx >> k) & 0xFFFFFFFF
                self._push(self._val_const(val))
                return
            if cnt.const is not None:
                k = cnt.const & 31
                if op == "i32.shl": regs = self._shl32_const(a.regs, k)
                elif op == "i32.shr_u": regs = self._shr_u32_const(a.regs, k)
                else: regs = self._shr_s32_const(a.regs, k)
                self._push(_Val(regs, None))
            else:
                kind = "shl" if op == "i32.shl" else ("shr_u" if op == "i32.shr_u" else "shr_s")
                self._push(self._shift_dyn(a, cnt, kind))
            return
        if op in ("i32.rotl", "i32.rotr"):
            cnt = self._pop(); a = self._pop()
            if cnt.const is not None:
                k = cnt.const & 31
                if op == "i32.rotl":
                    l = self._shl32_const(a.regs, k); r = self._shr_u32_const(a.regs, (-k) & 31)
                else:
                    r = self._shr_u32_const(a.regs, k); l = self._shl32_const(a.regs, (-k) & 31)
                self._push(_Val(self._or32(l, r), None))
            else:
                masked = self.new_reg("rot_k"); self.emit("AND", masked, cnt.regs[0], self.c31)
                neg = self.new_reg("rot_nk"); self.emit("SUB", neg, self.c0, masked)
                negm = self.new_reg("rot_nkm"); self.emit("AND", negm, neg, self.c31)
                k1 = _Val((masked, self.c0, self.c0, self.c0), None)
                k2 = _Val((negm, self.c0, self.c0, self.c0), None)
                if op == "i32.rotl":
                    l = self._shift_dyn(a, k1, "shl"); r = self._shift_dyn(a, k2, "shr_u")
                else:
                    r = self._shift_dyn(a, k1, "shr_u"); l = self._shift_dyn(a, k2, "shl")
                self._push(_Val(self._or32(l.regs, r.regs), None))
            return
        # ---------------------------------------------------------- comparisons
        if op == "i32.eqz":
            a = self._pop()
            self._push(self._cmp_result(self._eqz32(a.regs)))
            return
        if op in ("i32.eq", "i32.ne", "i32.lt_s", "i32.lt_u", "i32.gt_s", "i32.gt_u",
                  "i32.le_s", "i32.le_u", "i32.ge_s", "i32.ge_u"):
            b = self._pop(); a = self._pop()
            if op in ("i32.eq", "i32.ne"):
                r = self._eq32(a.regs, b.regs)
                if op == "i32.ne":
                    r = self._not_bool(r)
            elif op in ("i32.lt_u", "i32.lt_s"):
                r = self._lt_u32(a.regs, b.regs) if op == "i32.lt_u" else self._lt_s32(a.regs, b.regs)
            elif op in ("i32.gt_u", "i32.gt_s"):
                r = self._lt_u32(b.regs, a.regs) if op == "i32.gt_u" else self._lt_s32(b.regs, a.regs)
            elif op in ("i32.le_u", "i32.le_s"):
                r = self._lt_u32(b.regs, a.regs) if op == "i32.le_u" else self._lt_s32(b.regs, a.regs)
                r = self._not_bool(r)
            else:  # ge
                r = self._lt_u32(a.regs, b.regs) if op == "i32.ge_u" else self._lt_s32(a.regs, b.regs)
                r = self._not_bool(r)
            self._push(self._cmp_result(r))
            return
        if op in ("i32.extend8_s", "i32.extend16_s"):
            a = self._pop()
            if op == "i32.extend8_s":
                sign = self.new_reg("ext8"); self.emit("SHR", sign, a.regs[0], 7)
                sm = self.new_reg("ext8m"); self.emit("SUB", sm, self.c0, sign)
                self._push(_Val((a.regs[0], sm, sm, sm), None))
            else:
                sign = self.new_reg("ext16"); self.emit("SHR", sign, a.regs[1], 7)
                sm = self.new_reg("ext16m"); self.emit("SUB", sm, self.c0, sign)
                self._push(_Val((a.regs[0], a.regs[1], sm, sm), None))
            return
        # ------------------------------------------------------------- memory
        if op in ("i32.load8_s", "i32.load8_u", "i32.load16_s", "i32.load16_u", "i32.load"):
            if not self.ram_size:
                raise WasmError("memory instruction but module has no memory window")
            _, offset = node.imm
            addr = self._pop()
            if op == "i32.load8_u": self._push(self._load_bytes(addr, offset, 1, False))
            elif op == "i32.load8_s": self._push(self._load_bytes(addr, offset, 1, True))
            elif op == "i32.load16_u": self._push(self._load_bytes(addr, offset, 2, False))
            elif op == "i32.load16_s": self._push(self._load_bytes(addr, offset, 2, True))
            else: self._push(self._load_bytes(addr, offset, 4, False))
            return
        if op in ("i32.store8", "i32.store16", "i32.store"):
            if not self.ram_size:
                raise WasmError("memory instruction but module has no memory window")
            _, offset = node.imm
            val = self._pop(); addr = self._pop()
            if op == "i32.store8": self._store_bytes(addr, val, offset, 1)
            elif op == "i32.store16": self._store_bytes(addr, val, offset, 2)
            else: self._store_bytes(addr, val, offset, 4)
            return
        raise WasmError(f"wasm instruction {op!r} is not supported by this frontend")

    # --------------------------------------------------------------- finish
    def finish(self) -> Program:
        self._in_body = True
        self._compile_nodes(self.func.body)
        if self.ftype.results:
            if self.stack:
                ret = self._pop()
                ret_reg = ret.regs[0]
                # A fallthrough value can exist even when the last emitted IR
                # instruction was a branch-internal RET (e.g. function br_if).
                self.emit("RET", None, ret_reg)
            else:
                ret_reg = self.c0
                # If the body already ended with RET, avoid an extra unreachable RET.
                if not self.code or self.code[-1].op != "RET":
                    self.emit("RET", None, ret_reg)
        else:
            if not self.code or self.code[-1].op != "RET":
                self.emit("RET", None, self.c0)
        code = self._resolve()
        # Sanity: all label patch fields must now be ints.
        for ins in code:
            if ins.op == "JMP" and not isinstance(ins.a, int):
                raise WasmError("unresolved JMP target")
            if ins.op == "BR_IF" and (not isinstance(ins.b, int) or not isinstance(ins.c, int)):
                raise WasmError("unresolved BR_IF target")
        prologue = self._const_prologue
        if prologue:
            shift = len(prologue)
            for ins in code:
                if ins.op == "JMP":
                    ins.a = int(ins.a) + shift
                elif ins.op == "BR_IF":
                    ins.b = int(ins.b) + shift
                    ins.c = int(ins.c) + shift
            code = prologue + code
        if len(code) >= 65535:
            raise WasmError(
                f"lowered program has {len(code)} IR instructions; the weight machine's 16-bit PC supports <65535. "
                "Compile a smaller C/Rust entry function or avoid unrolled code."
            )
        # Preload active data segments into the RAM window (low address bits).
        mem_init: dict[int, int] = {}
        if self.ram_size:
            for off, data in self.mod.data_segments:
                if len(data) > self.ram_size:
                    raise WasmError(f"data segment of {len(data)} bytes exceeds RAM window {self.ram_size}")
                for i, byte in enumerate(data):
                    idx = ((off & 0xFF) + i) & (self.ram_size - 1)
                    mem_init[idx] = int(byte) & 0xFF
        prog = Program(
            name=self.name,
            num_regs=self.num_regs,
            num_inputs=len(self.params),
            entry=0,
            code=code,
            halt_pc=len(code),
            inputs=[f"arg{i}" for i in range(len(self.params))],
            reg_names=dict(self.reg_names),
            ram_size=self.ram_size,
            mem_init=mem_init,
        )
        prog = allocate_registers(prog)
        return prog


# ---------------------------------------------------------------------------
# Public API

def select_entry(module: WasmModule, entry_name: str | None = None) -> int:
    if entry_name is not None:
        if entry_name not in module.exports:
            raise WasmError(f"export {entry_name!r} not found")
        kind, idx = module.exports[entry_name]
        if kind != 0 or idx >= len(module.funcs):
            raise WasmError(f"export {entry_name!r} is not a defined function")
        return idx
    candidates = [
        (nm, kind, idx)
        for nm, (kind, idx) in module.exports.items()
        if kind == 0 and idx < len(module.funcs) and not nm.startswith("__")
    ]
    if not candidates:
        raise WasmError("no non-internal exported function found; pass entry_name")
    # Prefer the export with parameters or a return value, otherwise the first.
    for nm, _, idx in candidates:
        ft = module.types[module.funcs[idx].type_idx]
        if ft.params or ft.results:
            return idx
    return candidates[0][2]


def lower_wasm(
    module: WasmModule,
    *,
    entry_name: str | None = None,
    name: str | None = None,
    ram_size: int | None = None,
) -> Program:
    fidx = select_entry(module, entry_name)
    prog_name = name or entry_name or "wasm"
    return WasmLowerer(module, fidx, name=prog_name, ram_size=ram_size).finish()


def compile_wasm(data: bytes, *, entry_name: str | None = None, name: str | None = None, ram_size: int | None = None) -> Program:
    return lower_wasm(parse_wasm(data), entry_name=entry_name, name=name, ram_size=ram_size)


def compile_wasm_file(path: str, *, entry_name: str | None = None, name: str | None = None, ram_size: int | None = None) -> Program:
    with open(path, "rb") as f:
        data = f.read()
    if name is None:
        name = os.path.splitext(os.path.basename(path))[0]
    return compile_wasm(data, entry_name=entry_name, name=name, ram_size=ram_size)
