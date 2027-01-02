# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
"""Dual-rail boolean and arithmetic primitives synthesized into Llama SwiGLU MLPs.

The residual stream has H channels grouped into H/2 dual-rail pairs
``(b, 1 - b)``.  Every pair contributes squared norm 1, so if every pair is a
valid dual-rail value the pre-norm L2 norm is the constant sqrt(H/2) and a
Llama RMSNorm with unit weights simply scales by sqrt(2).

An MLP layer owns a disjoint range of *output pairs*.  Those channels enter the
layer as the inactive value ``(0, 1)``; the MLP writes the delta ``(y, -y)`` so
the pair becomes ``(y, 1 - y)``.  An inactive circuit writes zero and leaves
``(0, 1)`` untouched.  All pairs therefore remain valid dual-rail values and
the constant-norm invariant is preserved across layers and machine states.

A single SwiGLU hidden unit computes

    silu(gate_pre) * up_pre

and is used as an approximate boolean threshold gate.  With scale C, a linear
form whose true inputs have margin >= 0.5 (in units of C) produces ~1 when
true and ~0 when false.  ``DEFAULT_SCALE = 32.0`` gives extra fp16 margin;
threshold-gate verification lives in ``tests/test_gates.py``.  Outputs are
linear combinations of such threshold gates in down_proj, which lets one MLP
compute multi-bit functions such as ADD, SUB, CMP_LT and MUX without
intermediate layers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import math
import torch


DEFAULT_SCALE = 32.0


@dataclass(frozen=True)
class Rail:
    """Indices of a dual-rail pair in a residual vector."""

    pos: int  # rail holding b
    neg: int  # rail holding 1 - b

    @property
    def pair_index(self) -> int:
        assert self.pos % 2 == 0
        return self.pos // 2


def residual_from_bits(bits: Sequence[int]) -> torch.Tensor:
    """Create a float32 residual vector from a sequence of boolean bits."""

    out = torch.empty(2 * len(bits), dtype=torch.float32)
    for i, b in enumerate(bits):
        if b not in (0, 1, False, True):
            raise ValueError(f"bit must be 0 or 1, got {b!r}")
        b = int(bool(b))
        out[2 * i] = float(b)
        out[2 * i + 1] = float(1 - b)
    return out


def read_bits(residual: torch.Tensor, dims: Sequence[int] | None = None) -> list[int]:
    """Read dual-rail bits from a residual vector (each rail snapped to 0/1)."""

    if dims is not None:
        pairs = [(2 * (d // 2), 2 * (d // 2) + 1) for d in dims]
    else:
        pairs = [(i, i + 1) for i in range(0, residual.shape[-1], 2)]
    vals = residual.detach().float()
    return [1 if float(vals[p]) > 0.5 else 0 for p, _ in pairs]


def rms_scale(hidden_size: int) -> float:
    """The exact unweighted RMSNorm scale sqrt(2) for a fully valid dual-rail vector."""

    assert hidden_size % 2 == 0
    return math.sqrt(2.0)


class MLPBuilder:
    """Collects threshold-gate terms and emits a real LlamaMLP state dict.

    ``inputs`` maps bit names to dual-rail pairs in the residual vector at this
    layer.  Each output bit is a linear combination of gate terms:

    * ``Gate.relu(pre, threshold, scale=...)``: [pre >= threshold]
    * ``Gate.linear(pre)``: pass-through ``pre`` (one SwiGLU hidden unit that
      approximates the identity on the binary domain by a positive constant
      gate times ``pre``).

    Terms are stored as (hidden_unit_spec, output coefficients) and materialized
    into ``gate_proj``, ``up_proj`` and ``down_proj``.
    """

    def __init__(
        self,
        hidden_size: int | None,
        inputs: Mapping[str, Rail],
        *,
        scale: float = DEFAULT_SCALE,
        rms: float | None = None,
        intermediate_size: int | None = None,
    ) -> None:
        if hidden_size is not None and hidden_size % 2:
            raise ValueError("hidden_size must be even for dual-rail encoding")
        self.hidden_size = hidden_size
        self.inputs = dict(inputs)
        self.scale = float(scale)
        self.rms = float(rms if rms is not None else (rms_scale(hidden_size) if hidden_size is not None else math.sqrt(2.0)))
        self._units: list[dict] = []
        self._outputs: dict[str, Rail] = {}
        self.intermediate_size = intermediate_size

    # ------------------------------------------------------------------ layout
    def output_rail(self, name: str, pair_index: int) -> Rail:
        """Allocate an output pair at pair index ``pair_index``."""

        if pair_index < 0:
            raise ValueError(f"pair index {pair_index} out of range")
        if self.hidden_size is not None and pair_index >= self.hidden_size // 2:
            raise ValueError(f"pair index {pair_index} out of range")
        rail = Rail(2 * pair_index, 2 * pair_index + 1)
        if name in self._outputs and self._outputs[name] != rail:
            raise ValueError(f"output {name!r} already allocated at {self._outputs[name]}")
        for other, existing in self._outputs.items():
            if other != name and existing == rail:
                raise ValueError(f"output pair {pair_index} already used by {other!r}")
        self._outputs[name] = rail
        return rail

    def add_unit(
        self,
        gate: Mapping[int, float] | Sequence[float],
        up: Mapping[int, float] | Sequence[float] | float,
        coeffs: Mapping[str, float] | None = None,
    ) -> int:
        """Add one SwiGLU hidden unit and its linear contribution to outputs.

        ``gate``/``up`` are linear forms over normalized residual channels.
        A float ``up`` means a constant (synthesized from a valid pair sum).
        ``coeffs`` scales the unit's activation into each named output pair:
        positive coefficient writes ``+coeff * a`` to the positive rail and
        ``-coeff * a`` to the negative rail (a delta on the inactive (0,1)).
        """

        idx = len(self._units)
        self._units.append({
            "gate": list(gate) if not isinstance(gate, Mapping) else dict(gate),
            "up": up,
            "coeffs": dict(coeffs or {}),
        })
        return idx

    def _emit_term(
        self,
        out_name: str,
        coeff: float,
        gate: Mapping[int, float] | Sequence[float],
        up: Mapping[int, float] | Sequence[float] | float,
    ) -> None:
        if out_name not in self._outputs:
            raise KeyError(out_name)
        if coeff == 0:
            return
        self.add_unit(gate, up, {out_name: coeff})

    # ------------------------------------------------------------ gate helpers
    def linear_form(self, terms: Mapping[str, float], bias: float = 0.0) -> dict[int, float]:
        """Linear form over *bit values* ``b`` in the normalized residual.

        Since normalized rail 0 equals ``rms * b``, a coefficient ``a`` on bit
        ``b`` becomes ``a / rms`` on the positive rail of the input pair.
        Bias is synthesized from a valid dual-rail pair: normalized pair sum is
        ``rms``, so weights ``bias / rms`` on both rails of the first input
        give exactly ``bias``.
        """

        form: dict[int, float] = {}
        for name, a in terms.items():
            if name not in self.inputs:
                raise KeyError(f"unknown input bit {name!r}")
            rail = self.inputs[name]
            form[rail.pos] = form.get(rail.pos, 0.0) + a / self.rms
        if bias != 0.0:
            if not self.inputs:
                raise ValueError("cannot synthesize bias without an input pair")
            rail = next(iter(self.inputs.values()))
            form[rail.pos] = form.get(rail.pos, 0.0) + bias / self.rms
            form[rail.neg] = form.get(rail.neg, 0.0) + bias / self.rms
        return form

    def constant_form(self, value: float) -> dict[int, float]:
        """Linear form that evaluates to constant ``value`` on any valid input."""

        if not self.inputs:
            raise ValueError("cannot synthesize constant without an input pair")
        rail = next(iter(self.inputs.values()))
        w = value / self.rms
        return {rail.pos: w, rail.neg: w}

    def _emit_unit(self, out_name: str, coeff: float, gate: Mapping[int, float], up) -> None:
        if out_name not in self._outputs:
            raise KeyError(out_name)
        if coeff == 0:
            return
        self.add_unit(gate, up, {out_name: coeff})

    def conjunction(
        self,
        out_name: str,
        literals: Sequence[tuple[str, bool]],
        *,
        coeff: float = 1.0,
    ) -> None:
        """Saturating AND of boolean literals ``(bit_name, negated)``.

        For n literals, L = sum literals has maximum n and drops by at least 1
        when any literal is false.  Thresholding L at n-0.5 therefore has a
        fixed 0.5 margin on every input: the SwiGLU threshold output is ~1 when
        all literals hold and ~0 otherwise, with no growth for larger margins.
        """

        if not literals:
            # empty conjunction is constant 1: use a fixed-margin single bit
            # with its literal replaced by an always-true form
            raise ValueError("empty conjunction not supported")
        n = len(literals)
        # L = sum pos bits + sum (1 - neg bit) = const + sum signed bits
        terms: dict[str, float] = {}
        const = 0.0
        for name, neg in literals:
            if neg:
                const += 1.0
                terms[name] = terms.get(name, 0.0) - 1.0
            else:
                terms[name] = terms.get(name, 0.0) + 1.0
        # gate_pre = C * (L - (n - 0.5)) = C * (sum bits - threshold + 0.5)
        threshold = n - 0.5
        form = self.linear_form(terms, bias=const - threshold)
        form = {i: self.scale * w for i, w in form.items()}
        up = self.constant_form(2.0 / self.scale)
        self._emit_unit(out_name, coeff, form, up)

    def gate_not(self, out_name: str, a: str) -> None:
        self.conjunction(out_name, [(a, True)])

    def gate_and(self, out_name: str, a: str, b: str) -> None:
        self.conjunction(out_name, [(a, False), (b, False)])

    def gate_or(self, out_name: str, a: str, b: str) -> None:
        # a OR b = a + b - (a AND b)
        self.conjunction(out_name, [(a, False)], coeff=1.0)
        self.conjunction(out_name, [(b, False)], coeff=1.0)
        self.conjunction(out_name, [(a, False), (b, False)], coeff=-1.0)

    def gate_xor(self, out_name: str, a: str, b: str) -> None:
        # a XOR b = a + b - 2*(a AND b)
        self.conjunction(out_name, [(a, False)], coeff=1.0)
        self.conjunction(out_name, [(b, False)], coeff=1.0)
        self.conjunction(out_name, [(a, False), (b, False)], coeff=-2.0)

    def gate_copy(self, out_name: str, a: str) -> None:
        self.conjunction(out_name, [(a, False)])

    def gate_mux(self, out_name: str, sel: str, a: str, b: str) -> None:
        # out = b + sel*a - sel*b
        self.conjunction(out_name, [(b, False)], coeff=1.0)
        self.conjunction(out_name, [(sel, False), (a, False)], coeff=1.0)
        self.conjunction(out_name, [(sel, False), (b, False)], coeff=-1.0)

    def gate_xor3(self, out_name: str, a: str, b: str, c: str) -> None:
        # a+b+c - 2(ab+ac+bc) + 4abc
        for x, coeff in [(a, 1.0), (b, 1.0), (c, 1.0)]:
            self.conjunction(out_name, [(x, False)], coeff=coeff)
        for x, y in [(a, b), (a, c), (b, c)]:
            self.conjunction(out_name, [(x, False), (y, False)], coeff=-2.0)
        self.conjunction(out_name, [(a, False), (b, False), (c, False)], coeff=4.0)

    def gate_maj3(self, out_name: str, a: str, b: str, c: str) -> None:
        # majority = ab + ac + bc - 2abc
        for x, y in [(a, b), (a, c), (b, c)]:
            self.conjunction(out_name, [(x, False), (y, False)], coeff=1.0)
        self.conjunction(out_name, [(a, False), (b, False), (c, False)], coeff=-2.0)

    # -------------------------------------------------------------- materialize
    def build_weights(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (gate_proj, up_proj, down_proj) with shapes for LlamaMLP."""

        if self.hidden_size is None:
            raise ValueError("LayeredCircuit.finalize must set hidden_size before build_weights()")
        if not self._units:
            intermediate = max(1, self.intermediate_size or 1)
            z = torch.zeros(intermediate, self.hidden_size)
            d = torch.zeros(self.hidden_size, intermediate)
            return z, z.clone(), d
        intermediate = self.intermediate_size or len(self._units)
        if intermediate < len(self._units):
            raise ValueError("intermediate_size smaller than number of hidden units")
        gate = torch.zeros(intermediate, self.hidden_size, dtype=torch.float64)
        up = torch.zeros(intermediate, self.hidden_size, dtype=torch.float64)
        down = torch.zeros(self.hidden_size, intermediate, dtype=torch.float64)

        # If we need a constant up, derive it from the first input pair at run
        # time.  "up" floats are represented as constant forms.
        for u, spec in enumerate(self._units):
            def fill(row: torch.Tensor, form):
                if isinstance(form, Mapping) or isinstance(form, dict):
                    for idx, w in form.items():
                        row[idx] += float(w)
                else:
                    # constant scalar
                    rail = next(iter(self.inputs.values()))
                    w = float(form) / self.rms
                    row[rail.pos] += w
                    row[rail.neg] += w

            fill(gate[u], spec["gate"])
            fill(up[u], spec["up"])

            # Output pair rails: for coefficient c on output y, add +c to pos
            # rail and -c to neg rail.  The unit activation a is multiplied by
            # c; for a≈1 this writes delta (c, -c).
            for out_name, coeff in spec["coeffs"].items():
                rail = self._outputs[out_name]
                down[rail.pos, u] += float(coeff)
                down[rail.neg, u] += -float(coeff)
        if intermediate == len(self._units):
            gate, up, down = merge_duplicate_units(gate, up, down)
        return gate.float(), up.float(), down.float()


def merge_duplicate_units(
    gate: torch.Tensor, up: torch.Tensor, down: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Collapse SwiGLU units with identical (gate, up) rows.

    A hidden unit contributes ``a_i * down[:, i]`` to the residual, so two
    units computing the same activation are exactly equivalent to one unit
    whose down-projection column is the sum of theirs.  The compiler emits
    many identical conjunctions (one per output bit), so this typically cuts
    the intermediate size substantially without changing any logit.
    """

    if gate.shape[0] != up.shape[0] or down.shape[1] != gate.shape[0]:
        raise ValueError("gate/up/down shapes are inconsistent")
    groups: dict[tuple, list[int]] = {}
    for i in range(gate.shape[0]):
        key = (tuple(gate[i].tolist()), tuple(up[i].tolist()))
        groups.setdefault(key, []).append(i)
    if len(groups) == gate.shape[0]:
        return gate, up, down
    ids = list(groups.values())
    return (
        torch.stack([gate[g[0]] for g in ids]),
        torch.stack([up[g[0]] for g in ids]),
        torch.stack([down[:, g].sum(dim=1) for g in ids], dim=1),
    )


class BooleanMLP:
    """Reference/test helper for a single-MLP gate computation (not used by the compiler)."""

    def __init__(self, hidden_size: int, input_pairs: Sequence[int], *, scale: float = DEFAULT_SCALE):
        inputs = {}
        for i, pair in enumerate(input_pairs):
            inputs[f"x{i}"] = Rail(2 * pair, 2 * pair + 1)
        self.builder = MLPBuilder(hidden_size, inputs, scale=scale)
        self._next_pair = 0
        self._used = set(input_pairs)
        self.names: list[str] = []

    def new(self, name: str) -> str:
        while self._next_pair in self._used:
            self._next_pair += 1
        self._used.add(self._next_pair)
        self.builder.output_rail(name, self._next_pair)
        self.names.append(name)
        return name

    def weights(self):
        return self.builder.build_weights()


class Stage:
    """One MLP computation stage in a :class:`LayeredCircuit`."""

    def __init__(self, circuit: "LayeredCircuit", builder: MLPBuilder) -> None:
        self.circuit = circuit
        self.builder = builder
        self.outputs: dict[str, Rail] = {}

    def new(self, name: str) -> str:
        if name in self.circuit.available:
            raise ValueError(f"signal {name!r} already exists")
        pair = self.circuit.next_pair
        self.circuit.next_pair += 1
        rail = self.builder.output_rail(name, pair)
        self.outputs[name] = rail
        return name

    def __enter__(self) -> "Stage":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is not None:
            return
        self.circuit.stages.append({
            "inputs": dict(self.builder.inputs),
            "outputs": dict(self.outputs),
            "builder": self.builder,
        })
        self.circuit.available.update(self.outputs)


class LayeredCircuit:
    """A boolean circuit spread over several SwiGLU MLP stages.

    Inputs already occupy dual-rail pairs in the residual stream (for example
    token embedding features).  Each stage allocates fresh output pairs, which
    enter that stage inactive as ``(0, 1)`` and become valid dual rails after
    the stage's MLP adds its delta.  Running the stages in order is exactly a
    stack of Llama ``LlamaRMSNorm + LlamaMLP`` layers.
    """

    def __init__(
        self,
        hidden_size: int | None,
        input_signals: Mapping[str, Rail],
        *,
        first_free_pair: int | None = None,
        scale: float = DEFAULT_SCALE,
    ) -> None:
        if hidden_size is not None and hidden_size % 2:
            raise ValueError("hidden_size must be even")
        self.hidden_size = hidden_size
        self.scale = float(scale)
        self.available: dict[str, Rail] = dict(input_signals)
        used = {r.pos // 2 for r in input_signals.values()}
        if first_free_pair is None:
            first_free_pair = max(used) + 1 if used else 0
        if used and first_free_pair <= max(used):
            raise ValueError("first_free_pair overlaps input pairs")
        self.next_pair = int(first_free_pair)
        self.stages: list[dict] = []

    def stage(self) -> Stage:
        if self.hidden_size is not None and self.next_pair >= self.hidden_size // 2:
            raise ValueError("out of residual dual-rail pairs")
        builder = MLPBuilder(self.hidden_size, self.available, scale=self.scale)
        return Stage(self, builder)

    def finalize(self, hidden_size: int | None = None) -> None:
        """Build all stage MLP matrices at the final residual width."""
        if hidden_size is not None:
            self.hidden_size = int(hidden_size)
        if self.hidden_size is None or self.hidden_size % 2:
            raise ValueError("finalize requires an even hidden_size")
        if self.next_pair > self.hidden_size // 2:
            raise ValueError(
                f"circuit needs {self.next_pair} dual-rail pairs but hidden_size={self.hidden_size} has {self.hidden_size // 2}"
            )
        for stg in self.stages:
            for rail in stg["outputs"].values():
                if rail.pos // 2 >= self.hidden_size // 2:
                    raise ValueError(f"output pair {rail.pos // 2} out of range for hidden_size={self.hidden_size}")
            if "gate" in stg:
                continue
            b: MLPBuilder = stg["builder"]
            b.hidden_size = self.hidden_size
            gate, up, down = b.build_weights()
            stg["gate"] = gate
            stg["up"] = up
            stg["down"] = down
            stg["num_units"] = int(gate.shape[0])
            # drop builder reference so large matrices are not duplicated
            del stg["builder"]

    def _used_signals(self, stage: dict) -> set[str]:
        """Signals whose residual channels are actually read by a finalized stage.

        Fused-stage scheduling needs the real dependency set: a stage's builder
        captured *all* signals available at construction time, but only the
        nonzero columns of ``gate``/``up`` are genuine inputs.
        """

        if "gate" not in stage:
            raise ValueError("fused_stages() requires finalize() first")
        channels: set[int] = set()
        for mat in (stage["gate"], stage["up"]):
            nz = torch.nonzero(mat)
            if nz.numel():
                channels.update(int(c) for c in nz[:, 1].tolist())
        return {
            name for name, rail in stage["inputs"].items()
            if rail.pos in channels or rail.neg in channels
        }

    def fused_stages(self) -> list[dict]:
        """ASAP-schedule independent stages into as few Llama layers as possible.

        A SwiGLU layer computes every hidden unit from the *input* residual, so
        two stages may share a layer only when the later one does not read any
        signal the earlier one defines.  Stage matrices have disjoint output
        pairs, so concatenating their gate/up rows and down columns is exact.
        Zero-unit stages are dropped (except the first, which anchors layer 0).
        """

        if any("gate" not in st for st in self.stages):
            self.finalize()
        live = [
            (i, st) for i, st in enumerate(self.stages)
            if i == 0 or int(st.get("num_units", 0)) > 0
        ]
        uses = [self._used_signals(st) for _, st in live]
        defs = [set(st["outputs"]) for _, st in live]
        layer_of: list[int] = []
        for i, (_, st) in enumerate(live):
            dep_layers = [
                layer_of[j] for j in range(i) if uses[i] & defs[j]
            ]
            layer_of.append(max(dep_layers) + 1 if dep_layers else 0)
        groups: list[list[tuple[int, dict]]] = []
        for (orig, st), li in zip(live, layer_of):
            while len(groups) <= li:
                groups.append([])
            groups[li].append((orig, st))
        fused: list[dict] = []
        for li, group in enumerate(groups):
            gate = torch.cat([st["gate"] for _, st in group], dim=0)
            up = torch.cat([st["up"] for _, st in group], dim=0)
            down = torch.cat([st["down"] for _, st in group], dim=1)
            gate, up, down = merge_duplicate_units(gate, up, down)
            fused.append({
                "gate": gate,
                "up": up,
                "down": down,
                "num_units": int(gate.shape[0]),
                "source_stages": [orig for orig, _ in group],
                "layer": li,
            })
        return fused

    # Convenience single-gate stage operations
    def gate_and(self, out: str, a: str, b: str) -> str:
        with self.stage() as st:
            st.new(out)
            st.builder.gate_and(out, a, b)
        return out

    def gate_or(self, out: str, a: str, b: str) -> str:
        with self.stage() as st:
            st.new(out)
            st.builder.gate_or(out, a, b)
        return out

    def gate_xor(self, out: str, a: str, b: str) -> str:
        with self.stage() as st:
            st.new(out)
            st.builder.gate_xor(out, a, b)
        return out

    def gate_not(self, out: str, a: str) -> str:
        with self.stage() as st:
            st.new(out)
            st.builder.gate_not(out, a)
        return out

    def gate_mux(self, out: str, sel: str, a: str, b: str) -> str:
        with self.stage() as st:
            st.new(out)
            st.builder.gate_mux(out, sel, a, b)
        return out

    def finalize_layer(self, stage: dict) -> None:
        """Hook used by the compiler to record allocated channel ranges."""


def _lit(name: str, neg: bool = False) -> tuple[str, bool]:
    return (name, neg)


def full_adder_stage(
    circuit: LayeredCircuit,
    out_sum: str,
    out_carry: str,
    a: tuple[str, bool],
    b: tuple[str, bool],
    c: tuple[str, bool],
) -> tuple[str, str]:
    """One stage computing sum and carry of three literals (saturating gates)."""

    with circuit.stage() as st:
        st.new(out_sum)
        st.new(out_carry)
        bld = st.builder
        # xor3(l1,l2,l3) = sum l - 2 sum pair-products + 4 triple-product
        for lit in (a, b, c):
            bld.conjunction(out_sum, [lit], coeff=1.0)
        for x, y in ((a, b), (a, c), (b, c)):
            bld.conjunction(out_sum, [x, y], coeff=-2.0)
        bld.conjunction(out_sum, [a, b, c], coeff=4.0)
        # majority = pair-products - 2 triple-product
        for x, y in ((a, b), (a, c), (b, c)):
            bld.conjunction(out_carry, [x, y], coeff=1.0)
        bld.conjunction(out_carry, [a, b, c], coeff=-2.0)
    return out_sum, out_carry


def half_adder_stage(
    circuit: LayeredCircuit,
    out_sum: str,
    out_carry: str,
    a: tuple[str, bool],
    b: tuple[str, bool],
) -> tuple[str, str]:
    with circuit.stage() as st:
        st.new(out_sum)
        st.new(out_carry)
        bld = st.builder
        for lit in (a, b):
            bld.conjunction(out_sum, [lit], coeff=1.0)
        bld.conjunction(out_sum, [a, b], coeff=-2.0)
        bld.conjunction(out_carry, [a, b], coeff=1.0)
    return out_sum, out_carry


def ripple_add(
    circuit: LayeredCircuit,
    out_prefix: str,
    a_bits: Sequence[str],
    b_bits: Sequence[tuple[str, bool] | str],
    *,
    carry_in: tuple[str, bool] | str | None = None,
    width: int | None = None,
    need_sum: bool = True,
    need_carry: bool = True,
    a_neg: bool = False,
) -> tuple[list[str], str | None]:
    """Ripple-carry add over saturating gate stages (reference/test helper; the compiler uses Kogge-Stone).

    Returns (sum bit names, final carry name).  One stage per bit, all gates
    in a stage use only signals available before that stage.
    """

    n = width if width is not None else len(a_bits)
    if len(a_bits) != n or len(b_bits) != n:
        raise ValueError("bit widths must match")
    blits: list[tuple[str, bool]] = []
    for b in b_bits:
        if isinstance(b, str):
            blits.append((b, False))
        else:
            blits.append((b[0], bool(b[1])))
    alits = [(a, bool(a_neg)) for a in a_bits]

    cin: tuple[str, bool] | None
    if carry_in is None:
        cin = None
    elif isinstance(carry_in, str):
        cin = (carry_in, False)
    else:
        cin = (carry_in[0], bool(carry_in[1]))

    sums: list[str] = []
    carry: str | None = None
    if cin is None:
        # bit 0 halved
        sname = f"{out_prefix}_sum0"
        cname = f"{out_prefix}_carry1"
        if need_sum:
            _, carry = half_adder_stage(circuit, sname, cname, alits[0], blits[0])
            sums.append(sname)
        else:
            with circuit.stage() as st:
                st.new(cname)
                st.builder.conjunction(cname, [alits[0], blits[0]], coeff=1.0)
            carry = cname
        start = 1
    else:
        start = 0
        # carry into bit 0 comes from a previous stage or an input constant
        carry = cin[0]
        # If cin is negated, materialize its complement first.
        if cin[1]:
            with circuit.stage() as st:
                cname = f"{out_prefix}_cin"
                st.new(cname)
                st.builder.conjunction(cname, [cin], coeff=1.0)
            carry = cname

    for i in range(start, n):
        sname = f"{out_prefix}_sum{i}"
        cname = f"{out_prefix}_carry{i + 1}"
        if need_sum:
            if carry is None:
                raise RuntimeError("carry missing")
            _, carry = full_adder_stage(
                circuit, sname, cname, alits[i], blits[i], (carry, False)
            )
            sums.append(sname)
        else:
            if carry is None:
                raise RuntimeError("carry missing")
            with circuit.stage() as st:
                st.new(cname)
                bld = st.builder
                # carry = maj(a_i, b_i, carry)
                for x, y in ((alits[i], blits[i]), (alits[i], (carry, False)), (blits[i], (carry, False))):
                    bld.conjunction(cname, [x, y], coeff=1.0)
                bld.conjunction(cname, [alits[i], blits[i], (carry, False)], coeff=-2.0)
            carry = cname

    if carry is None:
        raise RuntimeError("no carry generated")
    return sums, carry if need_carry else None


def subtract_bits(
    circuit: LayeredCircuit,
    out_prefix: str,
    a_bits: Sequence[str],
    b_bits: Sequence[str],
    *,
    width: int,
) -> list[str]:
    """Modular A - B = A + (~B) + 1."""

    blits = [(b, True) for b in b_bits]
    sums, _ = ripple_add(
        circuit,
        out_prefix,
        a_bits,
        blits,
        carry_in="const1",
        width=width,
        need_sum=True,
        need_carry=False,
    )
    return sums


def less_than_bit(
    circuit: LayeredCircuit,
    out_name: str,
    a_bits: Sequence[str],
    b_bits: Sequence[str],
    *,
    width: int,
) -> str:
    """Unsigned A < B = NOT(carry_out of A + ~B + 1)."""

    blits = [(b, True) for b in b_bits]
    tmp_prefix = f"{out_name}_cmp"
    _, carry = ripple_add(
        circuit,
        tmp_prefix,
        a_bits,
        blits,
        carry_in="const1",
        width=width,
        need_sum=False,
        need_carry=True,
    )
    if carry is None:
        raise RuntimeError("carry missing")
    with circuit.stage() as st:
        st.new(out_name)
        st.builder.conjunction(out_name, [(carry, True)], coeff=1.0)
    return out_name


def mux_bits(
    circuit: LayeredCircuit,
    out_prefix: str,
    sel: str,
    a_bits: Sequence[str],
    b_bits: Sequence[str],
    *,
    width: int,
) -> list[str]:
    """Select ``a`` when sel=1, else ``b`` (bitwise, one stage)."""

    outs: list[str] = []
    with circuit.stage() as st:
        for i in range(width):
            name = f"{out_prefix}{i}"
            st.new(name)
            st.builder.gate_mux(name, sel, a_bits[i], b_bits[i])
            outs.append(name)
    return outs


# ---------------------------------------------------------------- standalone API
# These helpers make unit tests and the compiler share exactly the same
# synthesized boolean functions.  They are pure-Python reference evaluators
# used only to build/check tests; execution in tests always goes through real
# LlamaRMSNorm + LlamaMLP.

def eval_threshold_gate(bits: Sequence[int], terms: Sequence[tuple[float, Mapping[str, float], float]]) -> float:
    out = 0.0
    for coeff, wterms, threshold in terms:
        s = sum(w * bits[i] for i, w in wterms.items())
        out += coeff * (1.0 if s >= threshold else 0.0)
    return out
