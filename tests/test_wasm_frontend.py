# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
"""WebAssembly MVP frontend tests using real clang --target=wasm32 -O2 output."""

from __future__ import annotations

import math
import os
import shutil
import subprocess

import pytest

from mnimost.ir import execute
from mnimost.llama_synth import run_model, synthesize
from mnimost.wasm_frontend import WasmError, compile_wasm_file, parse_wasm


def _find_clang() -> str | None:
    candidates = [
        os.environ.get("MNIMOST_CLANG"),
        "clang-16",
        "clang-19",
        "clang-22",
        "clang",
    ]
    for c in candidates:
        if c and shutil.which(c):
            return shutil.which(c)
    return None


def _compile_c(tmp_path, name: str, source: str) -> str:
    clang = _find_clang()
    if clang is None:
        pytest.skip("no clang with wasm32 target found")
    cpath = tmp_path / f"{name}.c"
    wpath = tmp_path / f"{name}.wasm"
    cpath.write_text(source, encoding="utf-8")
    cmd = [
        clang,
        "--target=wasm32",
        "-O2",
        "-nostdlib",
        "-Wl,--no-entry",
        "-Wl,--global-base=0",
        "-Wl,--export-all",
        "-Wl,--allow-undefined",
        "-Wl,--initial-memory=131072",
        "-o",
        str(wpath),
        str(cpath),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, f"clang wasm compile failed:\n{proc.stdout}\n{proc.stderr}"
    return str(wpath)


def test_clang_wasm_blocks_loops_br_if_gcd(tmp_path):
    wasm = _compile_c(
        tmp_path,
        "gcd",
        """
__attribute__((export_name("gcd")))
int gcd(int a, int b) {
    while (a != b) {
        if (a > b) a = a - b;
        else b = b - a;
    }
    return a;
}
""",
    )
    mod = parse_wasm(open(wasm, "rb").read())
    assert any(v == (0, 1) for v in mod.exports.values())
    prog = compile_wasm_file(wasm, entry_name="gcd")
    assert len(prog.code) < 65535
    assert prog.ram_size == 0
    for a, b in [(48, 18), (17, 5), (7, 7), (1, 13)]:
        res = execute(prog, [a, b], max_cycles=20000)
        assert res.return_value == math.gcd(a, b)


def test_clang_wasm_linear_memory_store_load_and_data(tmp_path):
    wasm = _compile_c(
        tmp_path,
        "memproof",
        """
static volatile unsigned char mem[4] = {10, 20, 30, 40};
__attribute__((export_name("work")))
int work(unsigned x) {
    unsigned idx = x & 3u;
    unsigned v = mem[idx] + 5u;
    mem[idx] = (unsigned char)v;
    return (int)(v ^ 0xa5u);
}
""",
    )
    mod = parse_wasm(open(wasm, "rb").read())
    assert mod.data_segments and mod.data_segments[0][0] == 1024
    prog = compile_wasm_file(wasm, entry_name="work")
    assert prog.ram_size == 4
    assert prog.mem_init == {0: 10, 1: 20, 2: 30, 3: 40}
    assert len(prog.code) < 65535
    init = [10, 20, 30, 40]
    for x in [0, 1, 2, 3, 4, 7]:
        idx = x & 3
        v = init[idx] + 5
        expected_ret = (v ^ 0xA5) & 0xFF
        expected_mem = list(init)
        expected_mem[idx] = v & 0xFF
        res = execute(prog, [x], max_cycles=20000)
        assert res.return_value == expected_ret
        assert res.memory == expected_mem


def test_clang_wasm_i32_ops_mul_dynamic_shift_and_memory(tmp_path):
    # Exercises i32.mul, i32.add, i32.shl, i32.shr_u, i32.xor, i32.and,
    # i32.lt_u, dynamic shift and linear-memory stores/loads.
    wasm = _compile_c(
        tmp_path,
        "ops",
        """
static volatile unsigned char out[4];
__attribute__((export_name("calc")))
int calc(unsigned a, unsigned b) {
    unsigned p = a * 37u + 0x12345u;
    unsigned q = (p >> 7) ^ (p << 3);
    out[0] = (unsigned char)q;
    out[1] = (unsigned char)(q >> 8);
    out[2] = (a < b) ? 1 : 0;
    out[3] = ((a << (b & 15u)) & 1u);
    return (int)((q ^ b) & 0xffu);
}
""",
    )
    prog = compile_wasm_file(wasm, entry_name="calc", ram_size=4)
    assert len(prog.code) < 65535
    for a, b in [(0, 0), (1, 2), (0x23, 5), (255, 3)]:
        p = (a * 37 + 0x12345) & 0xFFFFFFFF
        q = ((p >> 7) ^ ((p << 3) & 0xFFFFFFFF)) & 0xFFFFFFFF
        expected_ret = (q ^ b) & 0xFF
        expected_mem = [q & 0xFF, (q >> 8) & 0xFF, 1 if a < b else 0, (a << (b & 15)) & 1]
        res = execute(prog, [a, b], max_cycles=20000)
        assert res.return_value == expected_ret
        assert res.memory == expected_mem


def test_clang_wasm_proof_to_llama_weights(tmp_path):
    """Compile a C function with clang --target=wasm32 -O2 into HF weights and run it."""
    wasm = _compile_c(
        tmp_path,
        "proof",
        """
static volatile unsigned char mem[1] = {10};
__attribute__((export_name("work")))
int work(unsigned x) {
    return (int)(mem[0] ^ (x & 0xffu));
}
""",
    )
    prog = compile_wasm_file(wasm, entry_name="work")
    assert len(prog.code) < 65535
    assert prog.mem_init == {0: 10}
    assert execute(prog, [0x23]).return_value == (10 ^ 0x23)

    model, tok, layout, circuit, meta = synthesize(prog, dtype="float32")
    model.eval()
    oracle = execute(prog, [0x23])
    max_new = (oracle.cycles + 2) * meta["num_slots"] + 4
    ret, frames, gen = run_model(model, tok, meta, [0x23], max_new_tokens=max_new)
    assert ret == oracle.return_value == (10 ^ 0x23)
    assert len(frames) == oracle.cycles
    assert frames[-1][0] == meta["halt"]
    mem_last = frames[-1][1 + meta["num_regs"] : 1 + meta["num_regs"] + meta["ram_size"]]
    assert mem_last[0] == 10
    assert gen and gen[-1] == 1


def test_wasm_frontend_rejects_unsupported_i64(tmp_path):
    wasm = _compile_c(
        tmp_path,
        "i64",
        """
__attribute__((export_name("bad")))
long long bad(long long x) { return x + 1; }
""",
    )
    with pytest.raises(WasmError):
        compile_wasm_file(wasm, entry_name="bad")


def test_clang_wasm_constant_dominance_inside_branch(tmp_path):
    wasm = _compile_c(
        tmp_path,
        "dom",
        """
static volatile unsigned char mem[2] = {10, 20};
__attribute__((export_name("work")))
int work(unsigned x) {
    if (x) {
        mem[0] = (unsigned char)(mem[0] ^ 0x5au);
    }
    return (int)(mem[0] ^ 0x5au);
}
""",
    )
    prog = compile_wasm_file(wasm, entry_name="work")
    # Constant 0x5a first appears inside the branch; if x==0 the branch is
    # skipped, and hoisting its CONST definition into the prologue is required.
    assert execute(prog, [0], max_cycles=1000).return_value == 80
    assert execute(prog, [1], max_cycles=1000).return_value == 10
    assert execute(prog, [2], max_cycles=1000).return_value == 10


def test_clang_wasm_call_division_and_switch(tmp_path):
    wasm = _compile_c(
        tmp_path,
        "features",
        """
__attribute__((noinline)) static int helper(int a, int b) {
    return (a / b) + (a % b);
}
__attribute__((export_name("calc")))
int calc(int a, int b) {
    volatile int x = a;
    volatile int y = b;
    return helper(x, y) & 0xff;
}
__attribute__((export_name("sw")))
int sw(int x) {
    switch (x) {
        case 0: return 10;
        case 1: return 20;
        case 2: return 30;
        default: return 40;
    }
}
""",
    )
    p_calc = compile_wasm_file(wasm, entry_name="calc", ram_size=256)
    for a, b in [(20, 3), (17, 5), (100, 7)]:
        exp = ((a // b) + (a % b)) & 0xFF
        assert execute(p_calc, [a, b], max_cycles=20000).return_value == exp
    p_sw = compile_wasm_file(wasm, entry_name="sw", ram_size=256)
    for x, exp in [(0, 10), (1, 20), (2, 30), (9, 40)]:
        assert execute(p_sw, [x], max_cycles=20000).return_value == exp


def test_clang_wasm_16bit_pc_allows_large_program(tmp_path):
    wasm = _compile_c(
        tmp_path,
        "countdown",
        """
__attribute__((export_name("countdown")))
int countdown(int n) {
    int s = 0;
    while (n > 0) {
        s = s + n;
        n = n - 1;
    }
    return s & 0xff;
}
""",
    )
    prog = compile_wasm_file(wasm, entry_name="countdown")
    # This clang -O2 lowering was ~287 IR instructions and rejected by the old
    # 8-bit PC; the 16-bit PC must accept it and match the closed form.
    assert 255 < len(prog.code) < 65535
    for n in (1, 4, 6):
        r = execute(prog, [n], max_cycles=20000)
        assert r.return_value == (n * (n + 1) // 2) & 0xFF
