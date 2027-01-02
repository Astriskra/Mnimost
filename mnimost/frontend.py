# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
"""Restricted Python AST frontend: lowers imperative u8 programs to CFG IR."""

from __future__ import annotations

import ast
import os
from dataclasses import dataclass

from .ir import Instr, Program, allocate_registers


class CompileError(ValueError):
    pass



def _list_elements(v: ast.AST) -> list[ast.AST] | None:
    """Return the elements of a list or positive-constant [..] * N initializer."""
    if isinstance(v, ast.List):
        return list(v.elts)
    if (
        isinstance(v, ast.BinOp)
        and isinstance(v.op, ast.Mult)
        and isinstance(v.left, ast.List)
        and isinstance(v.right, ast.Constant)
        and isinstance(v.right.value, int)
        and not isinstance(v.right.value, bool)
        and v.right.value > 0
    ):
        return list(v.left.elts) * int(v.right.value)
    return None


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
        self.loop_stack: list[dict] = []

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
            if isinstance(node.value, bool):
                value = int(node.value)
            elif isinstance(node.value, int):
                value = int(node.value)
            else:
                raise CompileError("only integer constants are supported")
            r = self.tmp("c")
            # use small direct constant helper: CONST dst=a
            self.code.append(Instr("CONST", r, value & 0xFF))
            return r
        if isinstance(node, ast.Name):
            if node.id not in self.name_to_reg:
                raise CompileError(f"unknown variable {node.id!r}")
            return self.name_to_reg[node.id]
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Mult):
                a = self.expr(node.left)
                b = self.expr(node.right)
                return self._emit_mul(a, b)
            if isinstance(node.op, (ast.FloorDiv, ast.Mod)):
                a = self.expr(node.left)
                d = self._const_divisor(node.right)
                q, rem = self._emit_divmod_const(a, d)
                return q if isinstance(node.op, ast.FloorDiv) else rem
            if isinstance(node.op, (ast.RShift, ast.LShift)):
                if not (isinstance(node.right, ast.Constant) and isinstance(node.right.value, int)
                        and not isinstance(node.right.value, bool)):
                    raise CompileError("shift amount must be an integer constant")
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
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Invert):
            a = self.expr(node.operand)
            mask = self.tmp("inv_mask")
            self.code.append(Instr("CONST", mask, 0xFF))
            r = self.tmp("inv")
            self.code.append(Instr("XOR", r, a, mask))  # u8 complement, i.e. ~a & 255
            return r
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            a = self.expr(node.operand)
            zero = self.tmp("notz")
            self.code.append(Instr("CONST", zero, 0))
            r = self.tmp("not")
            self.code.append(Instr("CMP_EQ", r, a, zero))  # exact for every u8 value
            return r
        if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
            return self._emit_boolop_chain(node.values, isinstance(node.op, ast.And))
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
            if (isinstance(node.slice, ast.Constant)
                    and isinstance(node.slice.value, int)
                    and not isinstance(node.slice.value, bool)
                    and not 0 <= int(node.slice.value) < size):
                raise CompileError(
                    f"array index {node.slice.value} out of range for {node.value.id}[{size}]"
                )
            idx = self.expr(node.slice)
            addr = self.tmp("addr")
            base_r = self.tmp("base")
            self.code.append(Instr("CONST", base_r, base))
            self.code.append(Instr("ADD", addr, base_r, idx))
            r = self.tmp("ld")
            self.code.append(Instr("LOAD", r, addr))
            return r
        raise CompileError(f"unsupported expression {type(node).__name__}")

    def _emit_boolop_chain(self, values: list[ast.AST], is_and: bool) -> int:
        """Lower Python operand-returning short-circuit ``and``/``or``."""
        a = self.expr(values[0])
        if len(values) == 1:
            return a
        res = self.tmp("boolv")
        br = len(self.code)
        self.code.append(Instr("BR_IF", None, a, 0, 0))
        use_a = len(self.code)
        self.emit(Instr("MOV", res, a))
        jmp_end = len(self.code)
        self.code.append(Instr("JMP", None, 0))
        eval_rest = len(self.code)
        b = self._emit_boolop_chain(values[1:], is_and)
        self.emit(Instr("MOV", res, b))
        end_pc = len(self.code)
        self.code[jmp_end].a = end_pc
        if is_and:
            self.code[br].b = eval_rest  # truthy -> evaluate right operand
            self.code[br].c = use_a      # falsy -> return left operand
        else:
            self.code[br].b = use_a      # truthy -> return left operand
            self.code[br].c = eval_rest  # falsy -> evaluate right operand
        return res

    def _emit_mul(self, a: int, b: int) -> int:
        """Lower u8 multiplication to a shift-add loop; returns product (mod 256)."""
        acc = self.tmp("mul_acc")
        self.emit(Instr("CONST", acc, 0))
        m = self.tmp("mul_m")
        self.emit(Instr("MOV", m, a))
        n = self.tmp("mul_n")
        self.emit(Instr("MOV", n, b))
        zero = self.tmp("mul_zero")
        self.emit(Instr("CONST", zero, 0))
        one = self.tmp("mul_one")
        self.emit(Instr("CONST", one, 1))
        loop_start = len(self.code)
        is_zero = self.tmp("mul_nz")
        self.emit(Instr("CMP_EQ", is_zero, n, zero))
        br_exit = len(self.code)
        self.code.append(Instr("BR_IF", None, is_zero, 0, 0))
        body_start = len(self.code)
        low = self.tmp("mul_low")
        self.emit(Instr("AND", low, n, one))
        br_add = len(self.code)
        self.code.append(Instr("BR_IF", None, low, 0, 0))
        add_start = len(self.code)
        added = self.tmp("mul_add")
        self.emit(Instr("ADD", added, acc, m))
        self.emit(Instr("MOV", acc, added))
        after_add = len(self.code)
        self.code[br_add].b = add_start
        self.code[br_add].c = after_add
        sl = self.tmp("mul_sl")
        self.emit(Instr("SHL", sl, m, 1))
        self.emit(Instr("MOV", m, sl))
        sr = self.tmp("mul_sr")
        self.emit(Instr("SHR", sr, n, 1))
        self.emit(Instr("MOV", n, sr))
        self.emit(Instr("JMP", None, loop_start))
        exit_pc = len(self.code)
        self.code[br_exit].b = exit_pc  # n == 0 -> exit
        self.code[br_exit].c = body_start  # n != 0 -> body
        return acc

    @staticmethod
    def _const_divisor(node: ast.AST) -> int:
        if not (
            isinstance(node, ast.Constant)
            and isinstance(node.value, int)
            and not isinstance(node.value, bool)
            and 1 <= int(node.value) <= 255
        ):
            raise CompileError("floor division/modulo requires a positive integer constant (1..255)")
        return int(node.value)

    def _emit_divmod_const(self, a: int, divisor: int) -> tuple[int, int]:
        """Lower u8 ``a // divisor`` / ``a % divisor`` to repeated subtraction.

        Returns (quotient register, remainder register); the caller picks one.
        Both are byte-wide like every other value in the weight machine.
        """

        q = self.tmp("div_q")
        self.emit(Instr("CONST", q, 0))
        rem = self.tmp("div_r")
        self.emit(Instr("MOV", rem, a))
        d = self.tmp("div_d")
        self.emit(Instr("CONST", d, divisor))
        one = self.tmp("div_one")
        self.emit(Instr("CONST", one, 1))
        loop_start = len(self.code)
        lt = self.tmp("div_lt")
        self.emit(Instr("CMP_LT", lt, rem, d))  # 1 while remainder < divisor
        br_exit = len(self.code)
        self.code.append(Instr("BR_IF", None, lt, 0, 0))
        body_start = len(self.code)
        nr = self.tmp("div_nr")
        self.emit(Instr("SUB", nr, rem, d))
        self.emit(Instr("MOV", rem, nr))
        nq = self.tmp("div_nq")
        self.emit(Instr("ADD", nq, q, one))
        self.emit(Instr("MOV", q, nq))
        self.emit(Instr("JMP", None, loop_start))
        exit_pc = len(self.code)
        self.code[br_exit].b = exit_pc       # rem < divisor -> done
        self.code[br_exit].c = body_start    # otherwise subtract once more
        return q, rem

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
                # Array allocation statements were assigned a RAM region
                # during source discovery; emit their non-zero elements.
                if tgt.id in self.arrays:
                    if not isinstance(node.value, (ast.List, ast.BinOp)):
                        raise CompileError(f"cannot rebind array {tgt.id!r} to a non-array value")
                    elements = _list_elements(node.value)
                    if elements is None:
                        raise CompileError("array initializer must be a list or [value] * positive_constant")
                    base, size = self.arrays[tgt.id]
                    if len(elements) != size:
                        raise CompileError(f"array {tgt.id!r} initializer size mismatch")
                    for i, elt in enumerate(elements):
                        if isinstance(elt, ast.Constant) and elt.value == 0 and not isinstance(elt.value, bool):
                            continue  # RAM starts zero-initialized
                        val = self.expr(elt)
                        addr = self.tmp("inita")
                        self.emit(Instr("CONST", addr, base + i))
                        self.emit(Instr("STORE", None, addr, val))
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
                if (isinstance(tgt.slice, ast.Constant)
                        and isinstance(tgt.slice.value, int)
                        and not isinstance(tgt.slice.value, bool)
                        and not 0 <= int(tgt.slice.value) < size):
                    raise CompileError(
                        f"array index {tgt.slice.value} out of range for {aname}[{size}]"
                    )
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
            if isinstance(node.op, ast.Mult):
                r = self._emit_mul(a, rhs)
                self.emit(Instr("MOV", a, r))
                return
            r = self.tmp("aug")
            ops = {ast.Add: "ADD", ast.Sub: "SUB", ast.BitAnd: "AND",
                   ast.BitOr: "OR", ast.BitXor: "XOR"}
            for typ, op in ops.items():
                if isinstance(node.op, typ):
                    self.emit(Instr(op, r, a, rhs))
                    self.emit(Instr("MOV", a, r))
                    return
            raise CompileError("unsupported augmented assignment")
        if isinstance(node, ast.Expr):
            if isinstance(node.value, ast.Constant):
                return  # docstring or bare constant
            if isinstance(node.value, ast.Call):
                func = node.value.func
                if isinstance(func, ast.Name) and func.id == "print":
                    # print(...) is a no-op for machine state.
                    return
                raise CompileError("only print(...) call statements are supported")
            self.expr(node.value)  # evaluate for effect, discard result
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
        if isinstance(node, ast.For):
            self._lower_for(node)
            return
        if isinstance(node, ast.While):
            if node.orelse:
                raise CompileError("while-else is not supported")
            loop_start = len(self.code)
            self.loop_stack.append({"continue": loop_start, "continue_sites": [], "breaks": []})
            c = self.cond(node.test)
            br = len(self.code)
            self.code.append(Instr("BR_IF", None, c, 0, 0))
            self.stmts(node.body)
            self.code.append(Instr("JMP", None, loop_start))
            end_pc = len(self.code)
            loop = self.loop_stack.pop()
            for idx in loop["breaks"]:
                self.code[idx].a = end_pc
            self.code[br].b = br + 1
            self.code[br].c = end_pc
            return
        if isinstance(node, ast.Break):
            if not self.loop_stack:
                raise CompileError("break outside loop")
            idx = self.emit(Instr("JMP", None, 0))
            self.loop_stack[-1]["breaks"].append(idx)
            return
        if isinstance(node, ast.Continue):
            if not self.loop_stack:
                raise CompileError("continue outside loop")
            loop = self.loop_stack[-1]
            if loop["continue"] is None:
                # for-range: increment is emitted after the body, patch later
                loop["continue_sites"].append(self.emit(Instr("JMP", None, 0)))
            else:
                self.emit(Instr("JMP", None, loop["continue"]))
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

    def _lower_for(self, node: ast.For) -> None:
        """Desugar ``for v in range(...)`` into a byte-wide counted loop.

        Bounds are evaluated once into registers (Python semantics), the step
        must be a positive constant, and increments that wrap the u8 counter
        terminate the loop instead of cycling forever.  ``continue`` jumps to
        the increment; ``break`` jumps past the loop.
        """

        if node.orelse:
            raise CompileError("for-else is not supported")
        if not isinstance(node.target, ast.Name):
            raise CompileError("for target must be a variable name")
        if node.target.id in self.arrays:
            raise CompileError(f"for target {node.target.id!r} names an array")
        it = node.iter
        if not (
            isinstance(it, ast.Call)
            and isinstance(it.func, ast.Name)
            and it.func.id == "range"
            and not it.keywords
            and 1 <= len(it.args) <= 3
        ):
            raise CompileError("for loops require range(start, stop[, step])")
        step = 1
        if len(it.args) == 3:
            a3 = it.args[2]
            if not (
                isinstance(a3, ast.Constant)
                and isinstance(a3.value, int)
                and not isinstance(a3.value, bool)
                and 1 <= int(a3.value) <= 255
            ):
                raise CompileError("range step must be a positive integer constant (1..255)")
            step = int(a3.value)
        if len(it.args) == 1:
            start = self.tmp("range_zero")
            self.emit(Instr("CONST", start, 0))
            stop = self.expr(it.args[0])
        else:
            start = self.expr(it.args[0])
            stop = self.expr(it.args[1])
        var = self.name_to_reg.get(node.target.id)
        if var is None:
            var = self.new_reg(node.target.id)
        self.emit(Instr("MOV", var, start))
        stop_r = self.tmp("range_stop")
        self.emit(Instr("MOV", stop_r, stop))
        step_r = self.tmp("range_step")
        self.emit(Instr("CONST", step_r, step))
        loop_start = len(self.code)
        cond = self.tmp("range_cond")
        self.emit(Instr("CMP_LT", cond, var, stop_r))
        br = len(self.code)
        self.code.append(Instr("BR_IF", None, cond, 0, 0))
        body_start = len(self.code)
        self.loop_stack.append({"continue": None, "continue_sites": [], "breaks": []})
        self.stmts(node.body)
        loop = self.loop_stack.pop()
        inc_pc = len(self.code)
        for idx in loop["continue_sites"]:
            self.code[idx].a = inc_pc
        nxt = self.tmp("range_next")
        self.emit(Instr("ADD", nxt, var, step_r))
        wrapped = self.tmp("range_wrap")
        self.emit(Instr("CMP_LT", wrapped, nxt, var))
        br_wrap = len(self.code)
        self.code.append(Instr("BR_IF", None, wrapped, 0, 0))
        self.emit(Instr("MOV", var, nxt))
        self.emit(Instr("JMP", None, loop_start))
        end_pc = len(self.code)
        self.code[br_wrap].b = end_pc
        self.code[br_wrap].c = br_wrap + 1  # no wrap -> commit the increment
        for idx in loop["breaks"]:
            self.code[idx].a = end_pc
        self.code[br].b = body_start
        self.code[br].c = end_pc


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
            if isinstance(v, ast.List) or (
                isinstance(v, ast.BinOp) and isinstance(v.op, ast.Mult) and isinstance(v.left, ast.List)
            ):
                elements = _list_elements(v)
                if elements is None:
                    raise CompileError(
                        "array size must be a positive integer constant: use a = [0] * N"
                    )
                arrays[n.targets[0].id] = len(elements)
    args = [a.arg for a in fn_node.args.args]
    need_ram = sum(arrays.values())
    if ram_size is None:
        ram_size = 0 if need_ram == 0 else 1
        while ram_size < need_ram:
            ram_size *= 2
    elif ram_size < need_ram:
        raise CompileError(f"RAM size {ram_size} too small for arrays needing {need_ram}")
    if ram_size < 0:
        raise CompileError(f"RAM size must be non-negative, got {ram_size}")
    if ram_size & (ram_size - 1):
        raise CompileError(f"ram_size must be a power of two, got {ram_size}")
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
    name = os.path.splitext(os.path.basename(path))[0]
    return compile_source(src, name=name, ram_size=ram_size)
