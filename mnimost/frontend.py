# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
"""Restricted Python AST frontend: lowers imperative u8 programs to CFG IR."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Callable

from .ir import Instr, Program, allocate_registers


class CompileError(ValueError):
    pass


@dataclass
class _Fn:
    name: str
    args: list[str]
    body: list[ast.stmt]


# A deliberately small but useful expression/statement lowering.  User-visible
# variables are allocated to virtual registers; arrays become IR memory (RAM).


class Lowerer:
    def __init__(self, fn: _Fn, ram_size: int = 16):
        self.fn = fn
        self.code: list[Instr] = []
        self.reg_names: dict[int, str] = {}
        self.name_to_reg: dict[str, int] = {}
        self.arrays: dict[str, tuple[int, int]] = {}  # name -> (base, size)
        self.ram_ptr = 0
        self.ram_size = ram_size
        self.num_regs = 0
        self.input_regs: list[int] = []

    def new_reg(self, name: str) -> int:
        r = self.num_regs
        self.num_regs += 1
        self.reg_names[r] = name
        self.name_to_reg[name] = r
        return r

    def tmp(self, hint: str = "t") -> int:
        r = self.num_regs
        self.num_regs += 1
        self.reg_names[r] = f"{hint}{r}"
        return r

    def emit(self, ins: Instr) -> int:
        self.code.append(ins)
        return len(self.code) - 1

    def alloc_array(self, name: str, size: int) -> tuple[int, int]:
        if self.ram_ptr + size > self.ram_size:
            raise CompileError(f"RAM overflow allocating array {name}[{size}]")
        base = self.ram_ptr
        self.ram_ptr += size
        self.arrays[name] = (base, size)
        return base, size

    # --------------------------------------------------------------- expressions
    def expr(self, node: ast.AST) -> int:
        if isinstance(node, ast.Constant):
            if not isinstance(node.value, int) or isinstance(node.value, bool):
                raise CompileError("only integer constants are supported")
            r = self.tmp("c")
            # use small direct constant helper: CONST dst=a
            self.code.append(Instr("CONST", r, int(node.value) & 0xFF))
            return r
        if isinstance(node, ast.Name):
            if node.id not in self.name_to_reg:
                raise CompileError(f"unknown variable {node.id!r}")
            return self.name_to_reg[node.id]
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, (ast.RShift, ast.LShift)):
                if not (isinstance(node.right, ast.Constant) and isinstance(node.right.value, int)):
                    raise CompileError("shift amount must be an integer constant")
                if not isinstance(node.left, ast.Name):
                    raise CompileError("shift lhs must be a variable")
                a = self.expr(node.left)
                r = self.tmp("shift")
                op = "SHR" if isinstance(node.op, ast.RShift) else "SHL"
                self.code.append(Instr(op, r, a, int(node.right.value)))
                return r
            a = self.expr(node.left)
            b = self.expr(node.right)
            r = self.tmp("e")
            ops = {ast.Add: "ADD", ast.Sub: "SUB", ast.BitAnd: "AND",
                   ast.BitOr: "OR", ast.BitXor: "XOR"}
            for typ, op in ops.items():
                if isinstance(node.op, typ):
                    self.code.append(Instr(op, r, a, b))
                    return r
            raise CompileError(f"unsupported binary operator {type(node.op).__name__}")
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            z = self.tmp("z")
            self.code.append(Instr("CONST", z, 0))
            a = self.expr(node.operand)
            r = self.tmp("neg")
            self.code.append(Instr("SUB", r, z, a))
            return r
        if isinstance(node, ast.Compare):
            if len(node.ops) != 1 or len(node.comparators) != 1:
                raise CompileError("only single comparisons are supported")
            a = self.expr(node.left)
            b = self.expr(node.comparators[0])
            op = node.ops[0]
            r = self.tmp("cmp")
            if isinstance(op, ast.Eq):
                self.code.append(Instr("CMP_EQ", r, a, b))
            elif isinstance(op, ast.NotEq):
                t = self.tmp("ne")
                self.code.append(Instr("CMP_EQ", t, a, b))
                one = self.tmp("one")
                self.code.append(Instr("CONST", one, 1))
                self.code.append(Instr("XOR", r, t, one))
            elif isinstance(op, ast.Lt):
                self.code.append(Instr("CMP_LT", r, a, b))
            elif isinstance(op, ast.LtE):
                # a <= b  == not (b < a)
                t = self.tmp("le")
                self.code.append(Instr("CMP_LT", t, b, a))
                one = self.tmp("one")
                self.code.append(Instr("CONST", one, 1))
                self.code.append(Instr("XOR", r, t, one))
            elif isinstance(op, ast.Gt):
                # a > b == b < a
                self.code.append(Instr("CMP_LT", r, b, a))
            elif isinstance(op, ast.GtE):
                t = self.tmp("ge")
                self.code.append(Instr("CMP_LT", t, a, b))
                one = self.tmp("one")
                self.code.append(Instr("CONST", one, 1))
                self.code.append(Instr("XOR", r, t, one))
            else:
                raise CompileError(f"unsupported comparison {type(op).__name__}")
            return r
        if isinstance(node, ast.Subscript):
            if not isinstance(node.value, ast.Name) or node.value.id not in self.arrays:
                raise CompileError("subscript must name an array")
            base, size = self.arrays[node.value.id]
            idx = self.expr(node.slice)
            addr = self.tmp("addr")
            base_r = self.tmp("base")
            self.code.append(Instr("CONST", base_r, base))
            self.code.append(Instr("ADD", addr, base_r, idx))
            r = self.tmp("ld")
            self.code.append(Instr("LOAD", r, addr))
            return r
        raise CompileError(f"unsupported expression {type(node).__name__}")

    # --------------------------------------------------------------- statements
    def cond(self, node: ast.AST) -> int:
        r = self.expr(node)
        # IR BR_IF tests != 0, which matches Python truthiness for u8 ints
        return r

    def stmts(self, nodes: list[ast.stmt]) -> None:
        for node in nodes:
            self.stmt(node)

    def stmt(self, node: ast.stmt) -> None:
        if isinstance(node, ast.Assign):
            if len(node.targets) != 1:
                raise CompileError("only single-target assignment is supported")
            tgt = node.targets[0]
            if isinstance(tgt, ast.Name):
                if node.value is None:
                    raise CompileError("missing value")
                # Array allocation statements (e.g. a = [0] * 4) were already
                # assigned a RAM region during source discovery.
                if tgt.id in self.arrays and isinstance(node.value, (ast.List, ast.BinOp)):
                    v = node.value
                    if isinstance(v, ast.List) or (isinstance(v, ast.BinOp) and isinstance(v.left, ast.List)):
                        return
                val = self.expr(node.value)
                dst = self.name_to_reg.get(tgt.id)
                if dst is None:
                    dst = self.new_reg(tgt.id)
                self.emit(Instr("MOV", dst, val))
                return
            if isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Name):
                aname = tgt.value.id
                if aname not in self.arrays:
                    raise CompileError(f"unknown array {aname!r}")
                base, size = self.arrays[aname]
                idx = self.expr(tgt.slice)
                addr = self.tmp("saddr")
                base_r = self.tmp("sbase")
                self.emit(Instr("CONST", base_r, base))
                self.emit(Instr("ADD", addr, base_r, idx))
                val = self.expr(node.value)
                self.emit(Instr("STORE", None, addr, val))
                return
            raise CompileError("unsupported assignment target")
        if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
            rhs = self.expr(node.value)
            a = self.name_to_reg.get(node.target.id)
            if a is None:
                raise CompileError(f"unknown variable {node.target.id!r}")
            r = self.tmp("aug")
            ops = {ast.Add: "ADD", ast.Sub: "SUB", ast.BitAnd: "AND",
                   ast.BitOr: "OR", ast.BitXor: "XOR"}
            for typ, op in ops.items():
                if isinstance(node.op, typ):
                    self.emit(Instr(op, r, a, rhs))
                    self.emit(Instr("MOV", a, r))
                    return
            raise CompileError("unsupported augmented assignment")
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            # optional print(...) is a no-op for state (output trace is optional)
            return
        if isinstance(node, ast.Pass):
            return
        if isinstance(node, ast.If):
            c = self.cond(node.test)
            br = len(self.code)
            self.code.append(Instr("BR_IF", None, c, 0, 0))
            body_start = len(self.code)
            self.stmts(node.body)
            jmp_end = len(self.code)
            self.code.append(Instr("JMP", None, 0))
            else_pc = len(self.code)
            if node.orelse:
                self.stmts(node.orelse)
            end_pc = len(self.code)
            self.code[jmp_end].a = end_pc
            self.code[br].b = body_start              # condition true -> body
            self.code[br].c = else_pc if node.orelse else end_pc  # false -> else/end
            return
        if isinstance(node, ast.While):
            loop_start = len(self.code)
            c = self.cond(node.test)
            br = len(self.code)
            self.code.append(Instr("BR_IF", None, c, 0, 0))
            self.stmts(node.body)
            self.code.append(Instr("JMP", None, loop_start))
            end_pc = len(self.code)
            self.code[br].b = loop_start + (br - loop_start) + 1  # body start
            # re-evaluate: body starts at br+1
            self.code[br].b = br + 1
            self.code[br].c = end_pc
            return
        if isinstance(node, ast.Return):
            if node.value is None:
                r = self.tmp("ret0")
                self.emit(Instr("CONST", r, 0))
            else:
                r = self.expr(node.value)
            self.emit(Instr("RET", None, r))
            return
        raise CompileError(f"unsupported statement {type(node).__name__}")


def compile_source(source: str, *, name: str = "program", ram_size: int | None = None) -> Program:
    tree = ast.parse(source)
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if len(funcs) != 1:
        raise CompileError("expected exactly one function definition")
    fn_node = funcs[0]
    if fn_node.decorator_list:
        # decorators are allowed but ignored
        pass
    arrays: dict[str, int] = {}
    # discover local array allocations `arr = [0]*N` or `arr = [0,0,...]`
    for n in ast.walk(fn_node):
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            v = n.value
            size = None
            if isinstance(v, ast.BinOp) and isinstance(v.op, ast.Mult) and isinstance(v.left, ast.List):
                size = len(v.left.elts)
                if isinstance(v.right, ast.Constant) and isinstance(v.right.value, int):
                    size *= int(v.right.value)
                elif isinstance(v.left, ast.List):
                    # [0]*N form handled above
                    pass
            elif isinstance(v, ast.List):
                size = len(v.elts)
            if size is not None:
                arrays[n.targets[0].id] = size
    args = [a.arg for a in fn_node.args.args]
    need_ram = sum(arrays.values())
    if ram_size is None:
        ram_size = 0 if need_ram == 0 else 1
        while ram_size < need_ram:
            ram_size *= 2
    elif ram_size < need_ram:
        raise CompileError(f"RAM size {ram_size} too small for arrays needing {need_ram}")
    lower = Lowerer(_Fn(fn_node.name, args, fn_node.body), ram_size=ram_size)
    # function args occupy registers 0..n-1
    for a in args:
        r = lower.new_reg(a)
        lower.input_regs.append(r)
    for arr, size in arrays.items():
        lower.alloc_array(arr, size)
    lower.stmts(fn_node.body)
    if not lower.code or lower.code[-1].op not in ("RET", "JMP", "BR_IF"):
        # implicit return reg0/0
        r = lower.tmp("implicit_ret")
        lower.emit(Instr("CONST", r, 0))
        lower.emit(Instr("RET", None, r))
    code = lower.code
    prog = Program(
        name=name,
        num_regs=lower.num_regs,
        num_inputs=len(args),
        entry=0,
        code=code,
        halt_pc=len(code),
        inputs=args,
        reg_names=lower.reg_names,
        ram_size=ram_size,
    )
    return allocate_registers(prog)


def compile_file(path: str, *, ram_size: int | None = None) -> Program:
    with open(path, "r", encoding="utf-8") as f:
        src = f.read()
    return compile_source(src, name=path.rsplit("/", 1)[-1].rsplit(".", 1)[0], ram_size=ram_size)
