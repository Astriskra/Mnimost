# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
"""Synthesize a real Hugging Face LlamaForCausalLM from compiled circuits."""

from __future__ import annotations

import json
import math
import os
from typing import Any

import torch

from .compiler import CompiledLayout, ProgramCompiler, HEAD_DIM
from .ir import Program


def make_tokenizer(slots: int):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    vocab: dict[str, int] = {"<BOS>": 0, "<EOS>": 1, "<PAD>": 2}
    id_to_token: dict[int, str] = {0: "<BOS>", 1: "<EOS>", 2: "<PAD>"}
    for s in range(slots):
        for p in range(2):
            for v in range(16):
                tid = 3 + ((s * 2 + p) * 16 + v)
                tok = f"<F_{s}_{p}_{v}>"
                vocab[tok] = tid
                id_to_token[tid] = tok
    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<PAD>"))
    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token="<BOS>",
        eos_token="<EOS>",
        pad_token="<PAD>",
        unk_token="<PAD>",
        add_bos_token=False,
        add_eos_token=False,
    )
    # ensure ids match our vocabulary exactly
    return tok, vocab, id_to_token


def token_id(slot: int, parity: int, nibble: int) -> int:
    return 3 + ((slot * 2 + parity) * 16 + nibble)


def build_embedding(layout: CompiledLayout, prog: Program) -> torch.Tensor:
    H = layout.hidden_size
    V = layout.vocab_size
    E = torch.zeros(V, H, dtype=torch.float64)
    # All pairs start inactive (0, 1), a valid dual rail.
    E[:, 0::2] = 0.0
    E[:, 1::2] = 1.0

    pairs = layout.embed_pairs

    def set_feature(tok: int, name: str, bit: int) -> None:
        r = pairs[name]
        E[tok, r.pos] = float(bit)
        E[tok, r.neg] = float(1 - bit)

    # Constants are present on every token so projections can synthesize
    # query constants without bias terms.
    for tok in range(V):
        set_feature(tok, "const1", 1)
        set_feature(tok, "const0", 0)

    S = layout.num_slots
    last_slot = S - 1
    for s in range(S):
        for p in range(2):
            for v in range(16):
                tid = token_id(s, p, v)
                # slot one-hot
                for ss in range(S):
                    set_feature(tid, f"slot{ss}", 1 if ss == s else 0)
                set_feature(tid, "par", p)
                target_par = p if s == last_slot else 1 - p
                set_feature(tid, "target_par", target_par)
                for b in range(4):
                    set_feature(tid, f"nib{b}", (v >> b) & 1)
    return E.float()


def build_lm_head(layout: CompiledLayout) -> torch.Tensor:
    H = layout.hidden_size
    V = layout.vocab_size
    S = layout.num_slots
    W_FEAT = 32.0
    W_EOS = W_FEAT * (S + 12)
    lm = torch.zeros(V, H, dtype=torch.float64)
    rms = math.sqrt(2.0)
    out = layout.out_signals

    def add_signed(tok: int, rail, target_bit: int, weight: float) -> None:
        # Final RMSNorm scales raw residual by sqrt2.  Signed value
        # (2b-1) = (z_pos - z_neg)/sqrt2.  Logit term is
        # weight * (2*target_bit - 1) * (2b - 1).
        coef = weight * (1.0 if target_bit else -1.0) / rms
        lm[tok, rail.pos] += coef
        lm[tok, rail.neg] -= coef

    # EOS token: fires on out_eos=1, heavily negative otherwise.
    add_signed(1, out["eos"], 1, W_EOS)
    for ss in range(S):
        add_signed(1, out[f"slot{ss}"], 0, W_FEAT)
    add_signed(1, out["par"], 0, W_FEAT)
    for b in range(4):
        add_signed(1, out[f"nib{b}"], 0, W_FEAT)

    # Frame tokens
    for s in range(S):
        for p in range(2):
            for v in range(16):
                tid = token_id(s, p, v)
                add_signed(tid, out["eos"], 0, W_FEAT)
                for ss in range(S):
                    add_signed(tid, out[f"slot{ss}"], 1 if ss == s else 0, W_FEAT)
                add_signed(tid, out["par"], p, W_FEAT)
                for b in range(4):
                    add_signed(tid, out[f"nib{b}"], (v >> b) & 1, W_FEAT)
    # BOS/PAD: zero logits (never selected vs matched tokens).
    return lm.float()


def synthesize(program: Program, *, dtype: str = "float32", out_dir: str | None = None, max_cycles: int = 10_000):
    compiler = ProgramCompiler(program)
    layout, attn_weights, circuit = compiler.build()
    prog = program
    from transformers import LlamaConfig, LlamaForCausalLM

    H = layout.hidden_size
    num_heads = layout.num_heads
    # Drop identity (zero-unit) MLP stages; attention still lives on layer 0.
    stages = [st for st in circuit.stages if int(st["gate"].shape[0]) > 0]
    if not stages:
        stages = [st for st in circuit.stages]
    num_layers = len(stages)
    layout.num_layers = num_layers
    # uniform intermediate size = max hidden units across stages
    I = max(int(st["gate"].shape[0]) for st in stages)
    if I < 1:
        I = 1
    max_context = max(64, int(layout.max_context_tokens))
    config = LlamaConfig(
        vocab_size=layout.vocab_size,
        hidden_size=H,
        intermediate_size=I,
        num_hidden_layers=num_layers,
        num_attention_heads=num_heads,
        num_key_value_heads=num_heads,
        head_dim=layout.head_dim,
        hidden_act="silu",
        max_position_embeddings=max_context,
        rms_norm_eps=1e-6,
        rope_parameters={"rope_theta": 1_000_000.0, "rope_type": "default"},
        attention_bias=False,
        mlp_bias=False,
        tie_word_embeddings=False,
        bos_token_id=0,
        eos_token_id=1,
        pad_token_id=2,
        use_cache=True,
        initializer_range=0.02,
        attention_dropout=0.0,
    )
    # exact eager attention is the clearest portable reference path
    config._attn_implementation = "eager"

    torch_dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[dtype]
    model = LlamaForCausalLM(config).to(torch_dtype)
    with torch.no_grad():
        # Embeddings / head / norms
        embedding = build_embedding(layout, prog).to(torch_dtype)
        lm_head = build_lm_head(layout).to(torch_dtype)
        model.model.embed_tokens.weight.copy_(embedding)
        model.lm_head.weight.copy_(lm_head)
        model.model.norm.weight.fill_(1.0)
        for layer_idx in range(num_layers):
            layer = model.model.layers[layer_idx]
            layer.input_layernorm.weight.fill_(1.0)
            layer.post_attention_layernorm.weight.fill_(1.0)
            # attention: only layer 0 carries the state-read heads
            if layer_idx == 0:
                layer.self_attn.q_proj.weight.copy_(attn_weights["q"].to(torch_dtype))
                layer.self_attn.k_proj.weight.copy_(attn_weights["k"].to(torch_dtype))
                layer.self_attn.v_proj.weight.copy_(attn_weights["v"].to(torch_dtype))
                layer.self_attn.o_proj.weight.copy_(attn_weights["o"].to(torch_dtype))
            else:
                for proj in (
                    layer.self_attn.q_proj,
                    layer.self_attn.k_proj,
                    layer.self_attn.v_proj,
                    layer.self_attn.o_proj,
                ):
                    proj.weight.zero_()
            st = stages[layer_idx]
            gate = st["gate"]  # [n_units, H]
            up = st["up"]
            down = st["down"]  # [H, n_units]
            n_units = gate.shape[0]
            if n_units < I:
                pad = torch.zeros(I - n_units, H, dtype=gate.dtype)
                gate = torch.cat([gate, pad], dim=0)
                up = torch.cat([up, pad], dim=0)
                dpad = torch.zeros(H, I - n_units, dtype=down.dtype)
                down = torch.cat([down, dpad], dim=1)
            layer.mlp.gate_proj.weight.copy_(gate.to(torch_dtype))
            layer.mlp.up_proj.weight.copy_(up.to(torch_dtype))
            layer.mlp.down_proj.weight.copy_(down.to(torch_dtype))
    model.eval()

    tok, vocab, id_to_token = make_tokenizer(layout.num_slots)
    meta = {
        "name": prog.name,
        "num_slots": layout.num_slots,
        "num_regs": layout.num_regs,
        "ram_size": layout.ram_size,
        "num_inputs": prog.num_inputs,
        "input_names": prog.inputs,
        "hidden_size": H,
        "num_layers": num_layers,
        "num_heads": num_heads,
        "intermediate_size": I,
        "vocab_size": layout.vocab_size,
        "dtype": dtype,
        "halt": 0xFFFF,
        "pc_bytes": 2,
        "token_id_base": 3,
        "program_code_len": len(prog.code),
        "mem_init": {str(k): int(v) & 0xFF for k, v in getattr(prog, "mem_init", {}).items()},
        "max_cycles": int(max_cycles),
        "max_context_tokens": max_context,
    }
    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
        model.save_pretrained(out_dir, safe_serialization=True)
        tok.save_pretrained(out_dir)
        with open(os.path.join(out_dir, "mnimost_meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
    return model, tok, layout, circuit, meta


def encode_prompt_tokens(meta: dict[str, Any], args: list[int]) -> list[int]:
    """Encode initial frame parity 0: BOS, then PC=0 and registers/mem slots."""

    S = meta["num_slots"]
    R = meta["num_regs"]
    M = meta["ram_size"]
    pc_bytes = int(meta.get("pc_bytes", 2))
    n_in = meta["num_inputs"]
    if len(args) < n_in:
        raise ValueError(f"expected {n_in} arguments, got {len(args)}")
    # state bytes: PC bytes, regs, mem (each byte becomes 2 nibble slots)
    state_bytes = [0] * (pc_bytes + R + M)
    for i in range(n_in):
        state_bytes[pc_bytes + i] = int(args[i]) & 0xFF
    mem_init = meta.get("mem_init", {})
    for k, v in mem_init.items():
        ki = int(k)
        if 0 <= ki < M:
            state_bytes[pc_bytes + R + ki] = int(v) & 0xFF
    # A leading BOS helps generation stop/start cleanly and is ignored by frame attention.
    tokens = [0]  # <BOS>
    slot = 0
    for val in state_bytes:
        lo = val & 0xF
        hi = (val >> 4) & 0xF
        tokens.append(token_id(slot, 0, lo)); slot += 1
        tokens.append(token_id(slot, 0, hi)); slot += 1
    assert slot == S
    return tokens


def decode_generated(meta: dict[str, Any], prompt_len: int, gen_ids: list[int], *, eos_id: int = 1):
    """Decode frames from generated ids; returns (frames, cycles, return_value)."""

    S = meta["num_slots"]
    R = meta["num_regs"]
    M = meta["ram_size"]
    pc_bytes = int(meta.get("pc_bytes", 2))
    base = meta["token_id_base"]
    frames: list[list[int]] = []
    vals = list(gen_ids)
    # drop everything after EOS
    if eos_id in vals:
        vals = vals[: vals.index(eos_id)]
    if len(vals) % S != 0:
        complete = len(vals) // S
        last_pc = None
        if complete > 0:
            off = (complete - 1) * S
            try:
                nibbles = []
                for t in range(2 * pc_bytes):
                    x = vals[off + t] - base
                    if x < 0:
                        raise ValueError
                    nibbles.append(x % 16)
                pcb = [nibbles[2 * j] | (nibbles[2 * j + 1] << 4) for j in range(pc_bytes)]
                last_pc = sum(b << (8 * j) for j, b in enumerate(pcb))
            except Exception:
                last_pc = None
        eos_index = gen_ids.index(eos_id) if eos_id in gen_ids else None
        raise ValueError(
            f"generated {len(vals)} frame tokens, not a multiple of {S} "
            f"(complete_frames={complete}, eos_index={eos_index}, last_complete_pc={last_pc}); "
            "fractional frame usually indicates precision drift in float16; try --dtype float32"
        )
    for off in range(0, len(vals), S):
        nibbles = []
        for tid in vals[off : off + S]:
            if tid < base:
                raise ValueError(f"unexpected special token {tid}")
            x = tid - base
            v = x % 16
            nibbles.append(v)
        # bytes: PC, regs, mem
        bytes_ = []
        for i in range(0, len(nibbles), 2):
            bytes_.append(nibbles[i] | (nibbles[i + 1] << 4))
        pc_val = 0
        for j in range(pc_bytes):
            pc_val |= bytes_[j] << (8 * j)
        frames.append([pc_val] + bytes_[pc_bytes:])
    # frame 0 is prompt initial; each generated frame is state after one step.
    # Last generated frame is HALT state (PC=HALT) with reg0 = return value.
    # If compiler ever stops before HALT frame, return last frame reg0.
    ret = frames[-1][1] if frames else None
    return frames, len(frames), ret


def run_model(model, tok, meta, args: list[int], *, max_new_tokens: int | None = None):
    prompt = encode_prompt_tokens(meta, args)
    S = meta["num_slots"]
    max_context = int(meta.get("max_context_tokens", 16384))
    budget = max_context - len(prompt)
    if budget < S:
        raise ValueError(f"context budget {budget} < one frame ({S} slots)")
    max_cycles = int(meta.get("max_cycles", 10000))
    if max_new_tokens is None:
        max_new_tokens = min((max_cycles + 1) * S, budget)
    else:
        max_new_tokens = min(int(max_new_tokens), budget)
    input_ids = torch.tensor([prompt], dtype=torch.long)
    with torch.no_grad():
        out = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=0.0,
            eos_token_id=1,
            pad_token_id=2,
            use_cache=True,
        )
    gen = out[0, len(prompt) :].tolist()
    if 1 not in gen:
        raise ValueError(
            f"no EOS after {len(gen)} tokens (budget {budget}); recency is monotonic "
            f"over {max_context} tokens, i.e. ~{max_context // S} cycles at {S} slots/frame"
        )
    frames, cycles, ret = decode_generated(meta, len(prompt), gen)
    return ret, frames, gen
