# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
"""Save compiled models to disk (safetensors + tokenizer.json), reload in fp16, and rerun."""

from __future__ import annotations

import json
import os

import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaForCausalLM

from mnimost.frontend import compile_source
from mnimost.ir import execute
from mnimost.llama_synth import run_model, synthesize


def test_save_reload_float16_exact(tmp_path):
    src = """
def add(a, b):
    return a + b
"""
    prog = compile_source(src, name="add")
    oracle = execute(prog, [7, 5])
    assert oracle.return_value == 12

    model, tok, layout, circuit, meta = synthesize(prog, dtype="float16", out_dir=str(tmp_path))
    model.eval()
    assert (tmp_path / "config.json").is_file()
    assert (tmp_path / "model.safetensors").is_file()
    assert (tmp_path / "tokenizer.json").is_file()
    assert (tmp_path / "tokenizer_config.json").is_file()
    assert (tmp_path / "mnimost_meta.json").is_file()
    # stored tensors are actually float16 and bias-free
    sd = load_file(str(tmp_path / "model.safetensors"))
    assert all(v.dtype == torch.float16 for k, v in sd.items())
    assert not any(k.endswith("bias") for k in sd)

    # Original generation produces exact oracle result.
    ret0, frames0, gen0 = run_model(model, tok, meta, [7, 5], max_new_tokens=(oracle.cycles + 2) * meta["num_slots"] + 4)
    assert ret0 == 12
    assert frames0[-1][0] == meta["halt"]

    # Reload using the public AutoModelForCausalLM path exactly as a user would.
    reloaded = AutoModelForCausalLM.from_pretrained(str(tmp_path))
    reloaded.eval()
    assert isinstance(reloaded, LlamaForCausalLM)
    tok2 = AutoTokenizer.from_pretrained(str(tmp_path))
    with open(tmp_path / "mnimost_meta.json", "r", encoding="utf-8") as f:
        meta2 = json.load(f)

    ret1, frames1, gen1 = run_model(
        reloaded, tok2, meta2, [7, 5], max_new_tokens=(oracle.cycles + 2) * meta2["num_slots"] + 4
    )
    assert ret1 == oracle.return_value == 12
    assert len(frames1) == oracle.cycles
    assert frames1[-1][0] == meta2["halt"]
    assert gen1 == gen0
    assert gen1[-1] == 1

    # Explicit greedy generate call on the reloaded model.
    from mnimost.llama_synth import encode_prompt_tokens

    prompt = encode_prompt_tokens(meta2, [7, 5])
    with torch.no_grad():
        out = reloaded.generate(
            torch.tensor([prompt], dtype=torch.long),
            max_new_tokens=(oracle.cycles + 2) * meta2["num_slots"] + 4,
            do_sample=False,
            temperature=0.0,
            eos_token_id=1,
            pad_token_id=1,
            use_cache=True,
        )
    assert out[0, len(prompt) :].tolist() == gen1
