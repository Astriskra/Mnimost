# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
"""RoPE content-addressable and recency-ordered attention primitives.

The compiler reads machine registers from the previous (or current) cycle by
matching ``slot_id + parity`` and using a slow RoPE dimension as a strictly
monotonic recency tie-breaker.  The compiler's machine RAM is read through an
MLP MUX tree; ``RamHeadSpec`` is a standalone attention-head implementation of
content-addressed RAM used by the attention tests (write tokens + recency).
The geometric construction below was verified against HF's
``apply_rotary_pos_emb``: with ``q = (0, A)`` and ``k = (A, 0)`` on a RoPE pair,
the dot product is ``-A^2 sin(Delta * inv_freq)`` (strictly decreasing in Delta
for small positive Delta), so the most recent match wins.

All content dimensions use the slowest RoPE pairs (indices near head_dim/2-1),
where ``Delta * inv_freq`` is tiny over the context window, so matching features
add a positive constant while mismatches subtract it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import math
import torch


# Defaults for head_dim=64 primitives (standalone tests / RamHeadSpec).
# The compiler uses head_dim=16 and overrides these with SMALL_CONTENT_DIMS
# ([6, 7]), fine recency pair 4, and coarse recency pair 5 in compiler.py.
# For head_dim=64 and rope_theta=1e6, inv_freq[16] = 1e-3 and indices >=20
# have inv_freq <= 1.8e-4, so over 1000 tokens the content cosine stays >0.98.
CONTENT_PAIR_START = 20
RECENCY_PAIR = 16
CONTENT_AMP = 50.0
RECENCY_AMP = 80.0


@dataclass
class FeatureSource:
    """A linear source for one attention feature coordinate.

    For projections we need a linear form over *normalized residual* channels.
    Q/K rows are built from loops over embedding feature bits or constant rails.
    """

    # channel weights over residual x (before RMSNorm); normalized scale is
    # divided out by the caller using ``rms``.
    weights: dict[int, float] = field(default_factory=dict)

    def add(self, channel: int, weight: float) -> None:
        self.weights[channel] = self.weights.get(channel, 0.0) + weight

    def scaled(self, factor: float) -> dict[int, float]:
        return {c: w * factor for c, w in self.weights.items() if w != 0.0}


def build_attention_matrix(
    *,
    hidden_size: int,
    head_dim: int,
    num_heads: int,
    q_features: Mapping[tuple[int, int], Mapping[int, float]],
    k_features: Mapping[tuple[int, int], Mapping[int, float]],
    v_features: Mapping[tuple[int, int], Mapping[int, float]],
    o_features: Mapping[tuple[int, int], Mapping[int, float]],
    rms: float = math.sqrt(2.0),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build q/k/v/o projection matrices (all bias-free).

    ``x_features[(head, dim)]`` maps residual channel -> coefficient on the
    *normalized* hidden state; we divide by ``rms`` so the residual x produces
    the desired normalized value.
    """

    q = torch.zeros(num_heads * head_dim, hidden_size, dtype=torch.float64)
    k = torch.zeros(num_heads * head_dim, hidden_size, dtype=torch.float64)
    v = torch.zeros(num_heads * head_dim, hidden_size, dtype=torch.float64)
    o = torch.zeros(hidden_size, num_heads * head_dim, dtype=torch.float64)
    for (h, d), feats in q_features.items():
        row = h * head_dim + d
        for chan, w in feats.items():
            q[row, chan] += float(w) / rms
    for (h, d), feats in k_features.items():
        row = h * head_dim + d
        for chan, w in feats.items():
            k[row, chan] += float(w) / rms
    for (h, d), feats in v_features.items():
        row = h * head_dim + d
        for chan, w in feats.items():
            v[row, chan] += float(w) / rms
    for (h, d), feats in o_features.items():
        col = h * head_dim + d
        for chan, w in feats.items():
            o[chan, col] += float(w)
    return q.float(), k.float(), v.float(), o.float()


def recency_logit(
    delta: int | float,
    *,
    head_dim: int,
    rope_theta: float,
    recency_pairs: Sequence[tuple[int, float]],
) -> float:
    """Unscaled Q.K recency contribution at token distance ``delta``.

    Each ``(pair, amp)`` contributes ``-amp^2 * sin(delta * inv_freq[pair])``.
    With two pairs (fine + coarse), the coarse term remains strictly
    decreasing over a much longer context than the fine pair alone.
    """

    inv = [1.0 / (rope_theta ** (2 * i / head_dim)) for i in range(head_dim // 2)]
    return sum(-(amp**2) * math.sin(float(delta) * inv[pair]) for pair, amp in recency_pairs)


def recency_slope(
    delta: int | float,
    *,
    head_dim: int,
    rope_theta: float,
    recency_pairs: Sequence[tuple[int, float]],
) -> float:
    """Return -d/d(delta) recency_logit; positive while recency is monotonic.

    recency_logit(delta) = -sum(amp^2 * sin(delta * inv[pair])), so its
    derivative is negative and the recency ordering is strictly decreasing
    exactly while this positive slope term remains > 0.
    """

    inv = [1.0 / (rope_theta ** (2 * i / head_dim)) for i in range(head_dim // 2)]
    return sum((amp**2) * inv[pair] * math.cos(float(delta) * inv[pair]) for pair, amp in recency_pairs)


def recency_monotonic_limit(
    *,
    head_dim: int,
    rope_theta: float,
    recency_pairs: Sequence[tuple[int, float]],
    max_scan: int = 1 << 20,
    coarse_step: int = 16,
) -> int:
    """First distance where recency_logit stops being strictly decreasing.

    "Most recent match wins" only holds on this finite window; beyond it an
    older matching (slot, parity) token can outrank the correct one.
    """

    if not recency_pairs:
        raise ValueError("at least one recency pair is required")

    def slope(d: int) -> float:
        return recency_slope(
            d, head_dim=head_dim, rope_theta=rope_theta, recency_pairs=recency_pairs
        )

    d = 0
    while d <= max_scan:
        if slope(d) <= 0.0:
            for x in range(max(0, d - coarse_step), d + 1):
                if slope(x) <= 0.0:
                    return x
            return d
        d += coarse_step
    return max_scan


def min_attention_margin(
    *,
    head_dim: int,
    rope_theta: float,
    content_pairs: Sequence[int],
    recency_pair: int | None = None,
    content_amp: float,
    recency_amp: float | None = None,
    max_context: int,
    slots_per_cycle: int,
    recency_pairs: Sequence[tuple[int, float]] | None = None,
) -> dict[str, float]:
    """Report analytical logit margins used to validate a model configuration."""

    inv = [1.0 / (rope_theta ** (2 * i / head_dim)) for i in range(head_dim // 2)]
    scale = 1.0 / math.sqrt(head_dim)
    pairs = list(recency_pairs or [])
    if recency_pair is not None and recency_amp is not None:
        pairs = [(recency_pair, recency_amp)] + pairs
    if not pairs:
        raise ValueError("at least one recency pair is required")
    # Local slope of the recency logit near delta=0.
    rec = sum((amp**2) * inv[pair] for pair, amp in pairs) * scale
    content_match = len(content_pairs) * (content_amp**2) * scale * math.cos(
        max_context * max(inv[i] for i in content_pairs)
    )
    # Worst-case minimum recency penalty over a matching candidate at the
    # largest distance; using the minimum keeps the estimate conservative when
    # a single fast pair's sine has already turned over.
    max_drop = min(
        -(sum((amp**2) * math.sin(max_context * inv[pair]) for pair, amp in pairs)) * scale,
        rec * max_context * 0.5,
    )
    out = {
        "per_token_recency_logit": rec,
        "consecutive_cycle_gap": rec * slots_per_cycle,
        "content_match_logit": content_match,
        "max_recency_drop": max_drop,
        "recency_logit_at_max_context": sum(
            -(amp**2) * math.sin(max_context * inv[pair]) for pair, amp in pairs
        ) * scale,
    }
    mono = recency_monotonic_limit(
        head_dim=head_dim, rope_theta=rope_theta, recency_pairs=pairs
    )
    out["monotonic_limit"] = mono
    out["monotonic_over_max_context"] = bool(mono >= max_context)
    return out

# ---------------------------------------------------------------------------
# Concrete register/RAM read head construction used by the compiler.

@dataclass
class ReadHeadSpec:
    """One attention head reading a 4-bit nibble slot by (slot, parity)."""

    head: int
    slot: int
    parity_mode: str  # "prev" (target 1-p) or "cur" (target p)
    # channels in token embedding holding slot one-hot and parity
    slot_feature_channels: Mapping[int, int]  # slot -> residual channel (positive rail)
    parity_pair: tuple[int, int]  # token's own parity pair for K
    q_parity_pair: tuple[int, int] | None = None  # target-parity pair for Q (dynamic)
    value_feature_channels: Sequence[int] = ()  # 4 residual channels for nibble bits
    output_channels: Sequence[int] = ()  # 4 positive residual channels to write read bits
    const_channel: int = 0
    content_dims: Sequence[int] | None = None
    recency_pair: int = RECENCY_PAIR
    content_amp: float = CONTENT_AMP
    recency_amp: float = RECENCY_AMP
    # Additional slower pairs summed into the recency tie-breaker.  The
    # compiler uses pair 4 (fine) plus pair 5 (coarse) for head_dim=16.
    extra_recency_pairs: Sequence[tuple[int, float]] = ()

    def build(self, q, k, v, o, *, hidden_size: int, head_dim: int, rms: float) -> None:
        """Fill q/k/v/o matrices for this head."""

        base = self.head * head_dim
        # choose slow dims: by default use dims from pair indices CONTENT_PAIR_START onward
        if self.content_dims is None:
            # slot one-hot dims + parity dim + second coords for extra slots
            start = CONTENT_PAIR_START
            available = []
            for i in range(start, head_dim // 2):
                available.append(i)
                available.append(i + head_dim // 2)
            dims = available
        else:
            dims = list(self.content_dims)
        needed = 2
        if len(dims) < needed:
            raise ValueError("not enough slow content dims for this head")
        # A head targets one slot: one content dim carries the match of that
        # slot's one-hot embedding feature, another carries signed parity match.
        slot_dim, par_dim = dims[0], dims[1]
        A = self.content_amp
        if self.slot not in self.slot_feature_channels:
            raise KeyError(f"slot {self.slot} missing from slot_feature_channels")
        slot_chan = self.slot_feature_channels[self.slot]
        q[base + slot_dim, self.const_channel] += A / rms
        k[base + slot_dim, slot_chan] += A / rms
        # parity signed match.  Embedding pair holds (par, 1-par) -> channels
        # parity_pair=(pos,neg); normalized values rms*par, rms*(1-par).
        # For target parity = 1-p (prev): q = +A if target=0 else -A = A*(2p-1).
        # cur: target=p -> q = +A if p=0 else -A = A*(1-2p).
        pos_c, neg_c = self.parity_pair
        if self.q_parity_pair is not None:
            qp, qn = self.q_parity_pair
            # Q = +A if target parity is 0, -A if 1: A*((1-r)-r)
            q[base + par_dim, qp] += -A / rms
            q[base + par_dim, qn] += +A / rms
        elif self.parity_mode == "prev":
            # Q target = 1-p; q = A*(2p-1)
            q[base + par_dim, pos_c] += +A / rms
            q[base + par_dim, neg_c] += -A / rms
        elif self.parity_mode == "cur":
            # Q target = p; q = A*(1-2p)
            q[base + par_dim, pos_c] += -A / rms
            q[base + par_dim, neg_c] += +A / rms
        else:
            raise ValueError(self.parity_mode)
        # K encodes token parity: +A if par=0 else -A = A*((1-par)-par)
        k[base + par_dim, pos_c] += -A / rms
        k[base + par_dim, neg_c] += +A / rms
        # recency pairs: Q second coordinate=Ar, K first coordinate=Ar
        recency = [(self.recency_pair, self.recency_amp), *self.extra_recency_pairs]
        for rp, amp in recency:
            q[base + rp + head_dim // 2, self.const_channel] += amp / rms
            k[base + rp, self.const_channel] += amp / rms
        # V: value bits from token embedding (pos rail) -> head dims 0..3
        for b, chan in enumerate(self.value_feature_channels):
            v[base + b, chan] += 1.0 / rms
        # O: head dim b -> output positive channel and negative channel delta
        for b, out_pos in enumerate(self.output_channels):
            # output channel pair is (out_pos, out_pos+1); write y and -y
            o[out_pos, base + b] += 1.0
            o[out_pos + 1, base + b] += -1.0


@dataclass
class RamHeadSpec:
    """One attention head reading the most recent write to a content address.

    Write tokens are special vocabulary tokens whose embedding carries one-hot
    address features, a valid bit, and 4 data-nibble bits.
    """

    head: int
    # query address feature source: maps residual channel -> coefficient for
    # each one-hot address bit; query uses normalized residual channels from
    # the layer input (constants or previously read register bits).
    query_addr_features: Mapping[int, int]  # addr -> weight channel/coeff? see build
    query_const_channel: int
    addr_feature_channels: Mapping[int, int]  # addr -> residual channel (K)
    valid_channel: int  # channel positive rail =1 for real writes
    value_feature_channels: Sequence[int]
    output_channels: Sequence[int]
    parity_mode: str | None = None  # optional; RAM matching ignores parity
    content_dims: Sequence[int] | None = None
    recency_pair: int = RECENCY_PAIR
    content_amp: float = CONTENT_AMP
    recency_amp: float = RECENCY_AMP
    extra_recency_pairs: Sequence[tuple[int, float]] = ()

    def build(self, q, k, v, o, *, hidden_size: int, head_dim: int, rms: float) -> None:
        base = self.head * head_dim
        if self.content_dims is None:
            available = []
            for i in range(CONTENT_PAIR_START, head_dim // 2):
                available.append(i)
                available.append(i + head_dim // 2)
            dims = available
        else:
            dims = list(self.content_dims)
        # query_addr_features maps address -> residual channel that is 1 when
        # the dynamic address equals that value (already decoded).  If absent,
        # query target is addressed by one-hot from decoded bits.
        A = self.content_amp
        # Use one dim per address value for K; Q needs dynamic one-hot weights.
        # query_addr_features maps addr -> channel c where normalized c is +1
        # if addr matches, else 0 (a dual-rail bit pair positive rail).
        need = len(self.addr_feature_channels) + 1
        if len(dims) < need:
            raise ValueError("not enough slow content dims")
        addr_dims = dims[: len(self.addr_feature_channels)]
        valid_dim = dims[len(self.addr_feature_channels)]
        for (addr, kchan), dim in zip(self.addr_feature_channels.items(), addr_dims):
            k[base + dim, kchan] += A / rms
            if addr in self.query_addr_features:
                qchan = self.query_addr_features[addr]
                q[base + dim, qchan] += A / rms
        # valid/real-write feature: Q constant +A, K valid bit +A
        q[base + valid_dim, self.query_const_channel] += A / rms
        k[base + valid_dim, self.valid_channel] += A / rms
        # recency (fine + coarse)
        recency = [(self.recency_pair, self.recency_amp), *self.extra_recency_pairs]
        for rp, amp in recency:
            q[base + rp + head_dim // 2, self.query_const_channel] += amp / rms
            k[base + rp, self.query_const_channel] += amp / rms
        for b, chan in enumerate(self.value_feature_channels):
            v[base + b, chan] += 1.0 / rms
        for b, out_pos in enumerate(self.output_channels):
            o[out_pos, base + b] += 1.0
            o[out_pos + 1, base + b] += -1.0
