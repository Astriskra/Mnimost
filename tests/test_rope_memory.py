# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
"""Verify RoPE content-addressable and recency-ordered reads in real LlamaAttention."""

from __future__ import annotations

import math

import pytest
import torch
from transformers import LlamaConfig
from transformers.models.llama.modeling_llama import LlamaAttention, LlamaRMSNorm, LlamaRotaryEmbedding

from mnimost.attention import RamHeadSpec, ReadHeadSpec, recency_logit, min_attention_margin
from mnimost.compiler import (
    SMALL_RECENCY_PAIR, SMALL_RECENCY_AMP,
    SMALL_COARSE_RECENCY_PAIR, SMALL_COARSE_RECENCY_AMP,
)


def _make_attn(H: int, head_dim: int, dtype: torch.dtype):
    num_heads = H // head_dim
    cfg = LlamaConfig(
        hidden_size=H,
        intermediate_size=64,
        num_attention_heads=num_heads,
        num_key_value_heads=num_heads,
        head_dim=head_dim,
        max_position_embeddings=4096,
        rope_parameters={"rope_theta": 1_000_000.0, "rope_type": "default"},
        attention_bias=False,
        mlp_bias=False,
    )
    cfg._attn_implementation = "eager"
    attn = LlamaAttention(cfg, 0).to(dtype).eval()
    rot = LlamaRotaryEmbedding(cfg).to(dtype).eval()
    return attn, rot


def _raw_residual(H: int, pair_bits: dict[int, int], dtype: torch.dtype) -> torch.Tensor:
    x = torch.empty(1, H, dtype=torch.float32)
    for p in range(H // 2):
        b = int(pair_bits.get(p, 0))
        x[0, 2 * p] = float(b)
        x[0, 2 * p + 1] = float(1 - b)
    return x.to(dtype)


def _causal_mask(L: int, dtype: torch.dtype) -> torch.Tensor:
    mask = torch.full((1, 1, L, L), float("-inf"), dtype=torch.float32)
    mask = torch.triu(mask, diagonal=1).to(dtype)
    return mask


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_register_slot_parity_recency(dtype):
    H, DH, S = 256, 16, 4
    L = 320
    attn, rot = _make_attn(H, DH, dtype)
    norm = LlamaRMSNorm(H, eps=1e-6).to(dtype)
    with torch.no_grad():
        norm.weight.fill_(1.0)

    # pairs: const1=0, slot one-hot=1..4, parity=5, target_par=6, value bits=7..10
    # attention output pairs 20.. (4 slots * 4 bits)
    q = torch.zeros(H, H); k = torch.zeros(H, H); v = torch.zeros(H, H); o = torch.zeros(H, H)
    out_pos = {}
    specs = []
    for s in range(S):
        outs = []
        for b in range(4):
            pos = 2 * (20 + 4 * s + b)
            outs.append(pos)
        out_pos[s] = outs
        spec = ReadHeadSpec(
            head=s,
            slot=s,
            parity_mode="prev",
            slot_feature_channels={ss: 2 * (1 + ss) for ss in range(S)},
            parity_pair=(2 * 5, 2 * 5 + 1),
            q_parity_pair=(2 * 6, 2 * 6 + 1),
            value_feature_channels=[2 * (7 + b) for b in range(4)],
            output_channels=outs,
            const_channel=2 * 0,
            content_dims=[6, 7],
            recency_pair=4,
            content_amp=50.0,
            recency_amp=80.0,
        )
        spec.build(q, k, v, o, hidden_size=H, head_dim=DH, rms=math.sqrt(2.0))
        specs.append(spec)
    with torch.no_grad():
        attn.q_proj.weight.copy_(q.to(dtype)); attn.k_proj.weight.copy_(k.to(dtype))
        attn.v_proj.weight.copy_(v.to(dtype)); attn.o_proj.weight.copy_(o.to(dtype))

    # Build 320-token frame stream with overwrites (slots cycle 0..3, parity toggles/cycle).
    X = torch.empty(1, L, H, dtype=dtype)
    meta = []
    for t in range(L):
        cyc, slot = divmod(t, S)
        par = cyc % 2
        val = (t * 7 + 3) & 0xF
        target_par = par if slot == S - 1 else 1 - par
        pair_bits = {0: 1}
        for ss in range(S):
            pair_bits[1 + ss] = 1 if ss == slot else 0
        pair_bits[5] = par
        pair_bits[6] = target_par
        for b in range(4):
            pair_bits[7 + b] = (val >> b) & 1
        X[0, t] = _raw_residual(H, pair_bits, dtype)
        meta.append((slot, par, val, target_par))

    with torch.no_grad():
        z = norm(X)
        pos = torch.arange(L).unsqueeze(0)
        emb = rot(z, pos)
        out, weights = attn(z, position_embeddings=emb, attention_mask=_causal_mask(L, dtype), cache=None)
        Y = X + out

    # Verify several query positions, including the final last-slot transition.
    for qt in [210, 237, 263, 290, 317, 318, 319]:
        slot_q, par_q, val_q, target_par = meta[qt]
        for s in range(S):
            # latest token <= qt with slot s and parity target_par
            src = None
            for t in range(qt, -1, -1):
                if meta[t][0] == s and meta[t][1] == target_par:
                    src = t
                    break
            assert src is not None
            exp_val = meta[src][2]
            for b in range(4):
                exp = (exp_val >> b) & 1
                got = float(Y[0, qt, out_pos[s][b]])
                assert abs(got - exp) < 2e-3, (dtype, qt, s, b, got, exp, src)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_ram_content_addressable_overwrites(dtype):
    H, DH = 256, 64
    L = 320
    A = 8
    attn, rot = _make_attn(H, DH, dtype)
    norm = LlamaRMSNorm(H, eps=1e-6).to(dtype)
    with torch.no_grad():
        norm.weight.fill_(1.0)

    # embedding pairs:
    # 0 const1, 1 is_write, 2..9 write_addr onehot, 10..17 query_addr onehot,
    # 18..21 data bits; output pairs 30..33
    q = torch.zeros(H, H); k = torch.zeros(H, H); v = torch.zeros(H, H); o = torch.zeros(H, H)
    out_pos = [2 * (30 + b) for b in range(4)]
    ram = RamHeadSpec(
        head=0,
        query_addr_features={a: 2 * (10 + a) for a in range(A)},
        query_const_channel=2 * 0,
        addr_feature_channels={a: 2 * (2 + a) for a in range(A)},
        valid_channel=2 * 1,
        value_feature_channels=[2 * (18 + b) for b in range(4)],
        output_channels=out_pos,
        content_dims=list(range(20, 20 + A + 1)),
        recency_pair=16,
        content_amp=50.0,
        recency_amp=140.0,
    )
    ram.build(q, k, v, o, hidden_size=H, head_dim=DH, rms=math.sqrt(2.0))
    with torch.no_grad():
        attn.q_proj.weight.copy_(q.to(dtype)); attn.k_proj.weight.copy_(k.to(dtype))
        attn.v_proj.weight.copy_(v.to(dtype)); attn.o_proj.weight.copy_(o.to(dtype))

    # Deterministic stream of writes and queries; repeated writes overwrite same addr.
    X = torch.empty(1, L, H, dtype=dtype)
    events = []
    mem = [0] * A
    pending_queries = []
    for t in range(L):
        # Seed every address with an initial write in the first A tokens, then
        # interleave overwrites and queries.
        if t < A:
            addr = t
            data = (t * 5 + 1) & 0xF
            mem[addr] = data
            ev = ("write", addr, data)
            pair_bits = {0: 1, 1: 1}
            for a in range(A):
                pair_bits[2 + a] = 1 if a == addr else 0
                pair_bits[10 + a] = 0
            for b in range(4):
                pair_bits[18 + b] = (data >> b) & 1
        elif t % 3 != 2:
            addr = (t * 5 + 1) % A
            data = (t * 11 + addr * 7) & 0xF
            mem[addr] = data
            ev = ("write", addr, data)
            pair_bits = {0: 1, 1: 1}
            for a in range(A):
                pair_bits[2 + a] = 1 if a == addr else 0
                pair_bits[10 + a] = 0
            for b in range(4):
                pair_bits[18 + b] = (data >> b) & 1
        else:
            addr = (t * 3) % A
            expected = mem[addr]
            ev = ("query", addr, expected)
            pair_bits = {0: 1, 1: 0}
            for a in range(A):
                pair_bits[2 + a] = 0
                pair_bits[10 + a] = 1 if a == addr else 0
            for b in range(4):
                pair_bits[18 + b] = 0
            pending_queries.append((t, addr, expected))
        X[0, t] = _raw_residual(H, pair_bits, dtype)
        events.append(ev)

    with torch.no_grad():
        z = norm(X)
        pos = torch.arange(L).unsqueeze(0)
        emb = rot(z, pos)
        out, weights = attn(z, position_embeddings=emb, attention_mask=_causal_mask(L, dtype), cache=None)
        Y = X + out

    assert len(pending_queries) >= 100
    for qt, addr, expected in pending_queries:
        for b in range(4):
            exp = (expected >> b) & 1
            got = float(Y[0, qt, out_pos[b]])
            assert abs(got - exp) < 2e-3, (dtype, qt, addr, b, got, exp)


def test_coarse_plus_fine_recency_extends_long_window():
    """At ~4.7k tokens old equal amplitudes reverse; the new 40/128 pair restores latest-wins."""
    DH, ROPE = 16, 1_000_000.0
    L = 4700
    old_d = L - 11  # oldest matching candidate distance from query at L-1
    latest_d = 10
    fine_only = [(SMALL_RECENCY_PAIR, SMALL_RECENCY_AMP)]
    dual = [
        (SMALL_RECENCY_PAIR, SMALL_RECENCY_AMP),
        (SMALL_COARSE_RECENCY_PAIR, SMALL_COARSE_RECENCY_AMP),
    ]
    # Fine-only recency would prefer the old candidate (higher logit).
    assert recency_logit(old_d, head_dim=DH, rope_theta=ROPE, recency_pairs=fine_only) >         recency_logit(latest_d, head_dim=DH, rope_theta=ROPE, recency_pairs=fine_only)
    # Balanced coarse+fine strongly prefers the latest candidate.
    assert recency_logit(old_d, head_dim=DH, rope_theta=ROPE, recency_pairs=dual) <         recency_logit(latest_d, head_dim=DH, rope_theta=ROPE, recency_pairs=dual)
    margin = min_attention_margin(
        head_dim=DH, rope_theta=ROPE, content_pairs=[6, 7],
        recency_pairs=dual, content_amp=50.0, recency_amp=None,
        max_context=L, slots_per_cycle=15,
    )
    assert margin["monotonic_over_max_context"] is True
    assert margin["recency_logit_at_max_context"] < -100.0

    # End-to-end in real LlamaAttention over a 4700-token stream.
    H = 64
    attn, rot = _make_attn(H, DH, torch.float32)
    norm = LlamaRMSNorm(H, eps=1e-6)
    with torch.no_grad():
        norm.weight.fill_(1.0)
    q = torch.zeros(H, H); k = torch.zeros(H, H); v = torch.zeros(H, H); o = torch.zeros(H, H)
    out_pos = 2 * 10
    spec = ReadHeadSpec(
        head=0, slot=0, parity_mode="prev",
        slot_feature_channels={0: 2 * 1},
        parity_pair=(2 * 2, 2 * 2 + 1),
        q_parity_pair=(2 * 3, 2 * 3 + 1),
        value_feature_channels=[2 * 4],
        output_channels=[out_pos],
        const_channel=2 * 0,
        content_dims=[6, 7],
        recency_pair=SMALL_RECENCY_PAIR, recency_amp=SMALL_RECENCY_AMP,
        extra_recency_pairs=((SMALL_COARSE_RECENCY_PAIR, SMALL_COARSE_RECENCY_AMP),),
    )
    spec.build(q, k, v, o, hidden_size=H, head_dim=DH, rms=math.sqrt(2.0))
    with torch.no_grad():
        attn.q_proj.weight.copy_(q); attn.k_proj.weight.copy_(k)
        attn.v_proj.weight.copy_(v); attn.o_proj.weight.copy_(o)

    X = torch.empty(1, L, H, dtype=torch.float32)
    for t in range(L):
        if t == 10:
            bits = {0: 1, 1: 1, 2: 0, 3: 0, 4: 1}  # old match, value bit 1
        elif t == L - 11:
            bits = {0: 1, 1: 1, 2: 0, 3: 0, 4: 0}  # latest match, value bit 0
        elif t == L - 1:
            bits = {0: 1, 1: 1, 2: 1, 3: 0, 4: 0}  # query targets parity 0
        else:
            bits = {0: 1, 1: 1, 2: 1, 3: 0, 4: 0}  # parity mismatch
        X[0, t] = _raw_residual(H, bits, torch.float32)
    with torch.no_grad():
        z = norm(X)
        pos = torch.arange(L).unsqueeze(0)
        emb = rot(z, pos)
        out, _ = attn(z, position_embeddings=emb, attention_mask=_causal_mask(L, torch.float32), cache=None)
        Y = X + out
    got = float(Y[0, L - 1, out_pos])
    assert abs(got - 0.0) < 2e-3, got  # latest candidate (value 0) must win
