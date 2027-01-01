# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
"""Command line interface for Mnimost."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from typing import Sequence


def _load_meta(model_dir: str) -> dict:
    path = os.path.join(model_dir, "mnimost_meta.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def cmd_compile(args: argparse.Namespace) -> int:
    from .frontend import compile_file
    from .llama_synth import synthesize

    if args.program.endswith(".wasm"):
        from .wasm_frontend import compile_wasm_file

        prog = compile_wasm_file(
            args.program, entry_name=getattr(args, "entry", None), ram_size=getattr(args, "ram_size", None)
        )
    else:
        prog = compile_file(args.program, ram_size=getattr(args, "ram_size", None))
    os.makedirs(args.output, exist_ok=True)
    model, tok, layout, circuit, meta = synthesize(
        prog, dtype=args.dtype, out_dir=args.output, head_dim=getattr(args, "head_dim", 16)
    )
    safe_cycles = layout.max_context_tokens // layout.num_slots if layout.num_slots else 0
    print(
        f"compiled {prog.name}: H={layout.hidden_size} layers={layout.num_layers} "
        f"heads={layout.num_heads} head_dim={layout.head_dim} slots={layout.num_slots} vocab={layout.vocab_size} "
        f"max_context={layout.max_context_tokens} safe_cycles~{safe_cycles} "
        f"dtype={args.dtype} -> {args.output}"
    )
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from .llama_synth import run_model

    meta = _load_meta(args.model_dir)
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, attn_implementation="eager")
    model.eval()
    ret, frames, gen = run_model(model, tok, meta, args.args or [], max_new_tokens=args.max_new_tokens)
    if args.trace:
        for i, fr in enumerate(frames):
            regs = fr[1 : 1 + meta["num_regs"]]
            mem = fr[1 + meta["num_regs"] :]
            print(f"cycle {i}: PC={fr[0]} regs={regs} mem={mem}")
    print(ret)
    return 0


def cmd_export_ollama(args: argparse.Namespace) -> int:
    """Convert a compiled model to GGUF and write a Modelfile for Ollama.

    Invokes ``convert_hf_to_gguf.py`` (or the console-script executable) when
    available via PATH or $MNIMOST_GGUF_CONVERTER.  If no GGUF is produced,
    prints the exact commands and returns an error instead of emitting a
    Modelfile that Ollama cannot load.
    """

    model_dir = os.path.abspath(args.model_dir)
    name = args.name
    out_dir = os.path.abspath(args.output or model_dir)
    os.makedirs(out_dir, exist_ok=True)
    gguf_path = os.path.join(out_dir, f"{name}.gguf")
    modelfile = os.path.join(out_dir, "Modelfile")
    converter = (
        os.environ.get("MNIMOST_GGUF_CONVERTER")
        or shutil.which("convert_hf_to_gguf.py")
        or shutil.which("convert_hf_to_gguf")
    )
    commands = []
    converted = False
    if args.outtype != "f32":
        print(
            f"warning: --outtype {args.outtype} can break exact dual-rail margins; f32 is recommended",
            file=sys.stderr,
        )
    if converter:
        if converter.endswith(".py"):
            cmd = [sys.executable, converter, model_dir, "--outfile", gguf_path, "--outtype", args.outtype]
        else:
            cmd = [converter, model_dir, "--outfile", gguf_path, "--outtype", args.outtype]
        commands.append(" ".join(cmd))
        proc = subprocess.run(cmd, cwd=out_dir)
        converted = proc.returncode == 0 and os.path.exists(gguf_path)
    else:
        commands.append(
            f"python3 /path/to/llama.cpp/convert_hf_to_gguf.py {model_dir} "
            f"--outfile {gguf_path} --outtype {args.outtype}"
        )
    commands.append(f"ollama create {name} -f {modelfile}")
    commands.append(f"ollama run {name}")

    if not converted:
        print("error: no GGUF was produced; cannot write a valid Modelfile.", file=sys.stderr)
        print("commands:")
        for c in commands:
            print("  " + c)
        return 1
    num_ctx = None
    meta_path = os.path.join(model_dir, "mnimost_meta.json")
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            num_ctx = json.load(f).get("max_context_tokens")
    with open(modelfile, "w", encoding="utf-8") as f:
        f.write(f"FROM {gguf_path}\n")
        f.write('PARAMETER stop "<EOS>"\n')
        f.write("PARAMETER temperature 0\n")
        if num_ctx:
            f.write(f"PARAMETER num_ctx {int(num_ctx)}\n")
    print(f"wrote {modelfile}")
    print(f"wrote {gguf_path}")
    print("commands:")
    for c in commands:
        print("  " + c)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="mnimost", description="Compile Python programs into LlamaForCausalLM weights")
    sub = p.add_subparsers(dest="command", required=True)

    c = sub.add_parser("compile", help="compile a restricted Python or wasm program into a model directory")
    c.add_argument("program", help="path to .py or .wasm program")
    c.add_argument("-o", "--output", required=True, help="output model directory")
    c.add_argument("--dtype", choices=["float16", "float32", "bfloat16"], default="float32")
    c.add_argument("--entry", default=None, help="exported wasm function name (default: first public export)")
    c.add_argument("--ram-size", type=int, default=None, help="RAM window size in bytes (power of two)")
    c.add_argument("--head-dim", type=int, choices=[16, 32], default=16,
                   help="attention head dimension (32 extends the safe recency window)")
    c.set_defaults(func=cmd_compile)

    r = sub.add_parser("run", help="run a compiled model greedily and print its return value")
    r.add_argument("model_dir")
    r.add_argument("--args", nargs="*", type=int, default=[])
    r.add_argument("--max-new-tokens", type=int, default=None)
    r.add_argument("--trace", action="store_true")
    r.set_defaults(func=cmd_run)

    e = sub.add_parser("export-ollama", help="write a Modelfile and optionally convert to GGUF for Ollama")
    e.add_argument("model_dir")
    e.add_argument("--name", required=True)
    e.add_argument("--output", default=None)
    e.add_argument("--outtype", default="f32", choices=["f32", "f16", "bf16", "q8_0", "q4_0"])
    e.set_defaults(func=cmd_export_ollama)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
