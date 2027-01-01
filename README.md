# Mnimost

Deterministic **program-in-weights** compiler: restricted imperative Python
programs are lowered to a CFG IR and synthesized directly into standard
Hugging Face `LlamaForCausalLM` weights (`model.safetensors`, `config.json`,
`tokenizer.json`). Autoregressive greedy generation acts as the clock; state
lives in the KV cache as dual-rail residual values. Registers are read via
RoPE slot/parity content matching plus a recency tie-breaker; value RAM is
read through an MLP MUX tree, and arithmetic/control flow run in layered
SwiGLU MLPs. (`attention.RamHeadSpec` is a standalone content-addressed RAM
attention primitive exercised by the attention tests, not wired into the
compiler's machine RAM.)

## Install

```bash
uv venv --python python3 .venv
uv pip install --python .venv/bin/python -e .
```

## CLI

```bash
mnimost compile program.py -o model_dir --dtype float32
mnimost compile program.py -o model_dir --stats
mnimost run model_dir --args 7 3
mnimost verify program.py --args 7 3
mnimost export-ollama model_dir --name my_prog
```

`compile --head-dim 32` selects an optional wider attention head geometry
(content pairs 14/15, recency pairs 8/10/12) with a ~45.8k-token monotonic
recency window; head_dim 16 remains the default.  head_dim 32 is restricted to
`float32` because its worst-case attention q·k bound exceeds the fp16 budget.

`export-ollama` defaults to `--outtype f32` (other GGUF types print a warning
because they can break exact dual-rail margins), writes
`PARAMETER num_ctx <max_context_tokens>` from the model metadata, and supports
either a `.py` converter script or a console-script executable.

`compile` supports a restricted Python subset: `u8` integers, `bool`,
fixed-size arrays (`a = [0] * N`, `a = [1, 2, 3]`, `a = [v] * N` for a
positive constant N; initializers are emitted into RAM; rebinding an array to
a scalar is rejected), `+ - * & | ^`,
Python operand-returning short-circuit `and`/`or`, exact `not` truthiness, and `True`/`False`,
shifts by constants, `== != < <= > >=`, `if/elif/else`, `while`, `break`,
`continue`, `return`, and array `LOAD`/`STORE`. `u8` multiplication is lowered
to a shift-add loop. `print(...)` call statements are accepted as no-ops;
other calls and `while`-`else` are rejected. Bare expression statements and
docstrings are accepted as no-ops. Constant array indices are bounds-checked at
compile time; dynamic out-of-bounds indexing is undefined behavior (the IR
oracle raises `IndexError`).

## Architecture

- **Constant-norm dual-rail residual stream**: every boolean is a pair
  `(b, 1-b)`; inactive outputs stay `(0, 1)`.  All `H/2` pairs contribute
  squared norm 1, so RMSNorm has the exact constant scale `sqrt(2)`.
- **Saturating SwiGLU gates**: conjunctions of literals have a fixed 0.5
  margin, so threshold units output exact 0/1 without growing with margin.
  `ADD`/`SUB` use a 3-round Kogge-Stone parallel-prefix carry network.
- **Frame tokens**: each frame is `S` nibble tokens tagged `(slot, parity,
  nibble)`; each token embedding encodes slot one-hot, parity, target parity,
  and 4 nibble bits, along with constant rails. The PC is 16 bits (four PC
  nibble slots, `HALT = 0xFFFF`, IR `halt_pc` mapped to `0xFFFF`).
- **RoPE registers**: attention heads match slot/parity on slow RoPE pairs
  and use two recency pairs rotated 90° — a fine pair (pair 4, inv_freq 1e-3)
  plus a slower coarse pair (pair 5, inv_freq ~1.78e-4). The coarse term keeps
  the latest match ordered over a much longer context. The compiler balances
  the amplitudes (fine 40, coarse 128) so the coarse slope dominates; recency
  is monotonic to ~8.1k tokens (~674 cycles at S=12), and `max_context_tokens`
  is written into the model config/meta and enforced by `run_model`.
- **Machine RAM**: reads are a log2(M)-level MUX tree over the RAM frame slots;
  writes use per-word write-enable equality and MUX writeback. The weight
  machine is byte-addressed, so `ram_size` is at most 256; float16 is safe for
  the tested small models, while `float32` is the recommended exact reference
  dtype for large/deep programs.
- **Llama stack**: `bias=False` everywhere, unit RMSNorm weights, SiLU SwiGLU
  MLP, HF split-half RoPE (`rotate_half`), eager attention, standard
  `LlamaForCausalLM` state dict. RoPE theta is passed via both the 4.x
  `rope_theta` and 5.x `rope_parameters` config forms, and the synthesized
  model's `inv_freq` is asserted against the expected geometry before return
  (avoiding silent version-dependent degradation). BOS/PAD `lm_head` rows get
  a negative always-on const1 bias so drift cannot select them.

## Verification

```bash
.venv/bin/python -m pytest tests/test_gates.py tests/test_rope_memory.py -q
.venv/bin/python -m pytest tests/test_e2e.py tests/test_serialization.py tests/test_runtime.py -q
```

`tests/test_e2e.py` compiles and executes `fib`, `gcd`, `sum_array` (RAM
`STORE`/`LOAD`), and `collatz_steps` (conditional + shift), comparing every
greedy result and frame count to the pure-Python IR oracle.
`tests/test_serialization.py` saves/reloads a float16 model through
`AutoModelForCausalLM.from_pretrained`. `tests/test_runtime.py` runs the
compiled model in Ollama via GGUF when Ollama and a GGUF converter are
available; vLLM/llama.cpp CLIs are detected as well.

## WebAssembly frontend

`mnimost/wasm_frontend.py` parses real wasm MVP binaries and lowers a core
i32 subset into `mnimost.ir`: locals/globals, `block`/`loop`/`if`, `br`/
`br_if`/`return`, `select`, i32 arithmetic/bitwise/shifts/rotations and
comparisons, plus linear-memory `load`/`store` and active data segments.
Each i32 value is represented by four byte-wide IR registers, so arithmetic
and bitwise operations preserve 32-bit semantics on the byte-wide weight
machine.

```python
from mnimost.wasm_frontend import compile_wasm_file
from mnimost.llama_synth import synthesize

prog = compile_wasm_file("work.wasm", entry_name="work")
model, tok, layout, circuit, meta = synthesize(prog, dtype="float32")
```

`mnimost compile program.wasm -o model_dir [--entry NAME] [--ram-size N]`
also auto-detects `.wasm` inputs.
Linear memory maps through its low address bits into the compiler's
power-of-two RAM window (`ram_size`, inferred from active data segments,
capped at **256 bytes** because IR addresses are 8-bit); addresses above 255
alias modulo the window. Static data segments are preloaded into the initial
frame. A module that uses memory but has no active data segment (for example a
`.bss`-only C program) defaults to the full 256-byte window and prints a
warning, since a tiny inferred window would silently alias nearly every
access; pass `--ram-size` to pin a smaller window when it fits. Only a single
`i32.const` expression is accepted for data/global offsets; other expressions
are rejected. Function-level `br`/`br_if`/`br_table` lower to returns/copies
with fallthrough stack preservation. Direct intra-module `call` is inlined
(recursive calls are rejected), and `i32.div_s/div_u/rem_s/rem_u` are lowered;
division by zero is undefined (no trap). Host arguments are passed as the low
byte of each i32 parameter (high bytes start zero), and the return value is
the low byte of the i32 result. The weight machine uses a 16-bit PC, so lowered
entry functions can contain up to 65534 IR instructions. The exact supported
wasm opcode subset is documented in `mnimost/wasm_frontend.py`; unsupported
ops (`clz`/`ctz`/`popcnt`, i64/f32/f64, `call_indirect`, `memory.size/grow`,
`unreachable`) raise `WasmError`.

`mnimost compile --stats` prints per-stage MLP unit counts, slots, hidden size,
and total parameter count. `mnimost verify program.py --args ...` compiles the
program in memory, executes the IR oracle, and compares greedy model execution
(return value, frame count, final memory, and EOS) for a differential check.
The same differential harness is exercised by `tests/test_diff_fuzz.py`, and
`tests/test_allocator.py` property-tests register allocation semantics.

The clang verification test compiles C with
`clang --target=wasm32 -O2 -nostdlib -Wl,--no-entry -Wl,--global-base=0
-Wl,--export-all -Wl,--allow-undefined -Wl,--initial-memory=131072` and runs
the resulting model through `LlamaForCausalLM.generate`.

## License

Mnimost is licensed under the Mozilla Public License 2.0.
See [LICENSE](LICENSE).

Models and other output generated by Mnimost are not covered by this
license and may be used, distributed, and licensed under terms of
your choice.
