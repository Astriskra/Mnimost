# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
#
"""Program-in-weights compiler: IR -> layered circuits -> Llama weights.

Machine state is a fixed frame of nibble tokens stored in the KV cache:

    slots 0..3      : 16-bit PC as four nibbles (0xFFFF = HALT sentinel;
                      the IR halt_pc is mapped to 0xFFFF when a transition targets it)
    slots 4..       : each 8-bit register as low/high nibbles
    subsequent      : each 8-bit RAM word as low/high nibbles

Frame parity toggles every cycle.  Attention layer 0 reads the source frame's
slots for the next step (previous frame normally; current frame on the final
slot, encoded in each token's ``target_parity`` embedding feature).  Layered
SwiGLU MLPs implement the datapath (PC decode, operand mux, ALU, RAM, writeback)
and the next-token nibble selection.  ``lm_head`` emits the next frame token.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import math
import torch

from .attention import ReadHeadSpec, recency_monotonic_limit
from .ir import Instr, Program
from .primitives import (
    LayeredCircuit,
    Rail,
)

HALT = 0xFFFF
HEAD_DIM = 16
ROPE_THETA = 1_000_000.0
# head_dim=16 RoPE pair indices: fine recency at 4 (inv_freq=1e-3), coarse
# recency at 5 (inv_freq~1.78e-4), slow content at 6,7.  The coarse amplitude
# must dominate the fine pair's worst-case negative slope:
# amp_c^2*inv_c > amp_f^2*inv_f.  With 40/128 this is monotone to ~8.1k tokens
# (vs ~1.7k with equal amplitudes, where stale matches can outrank newer ones).
SMALL_RECENCY_PAIR = 4
SMALL_RECENCY_AMP = 40.0
SMALL_COARSE_RECENCY_PAIR = 5
SMALL_COARSE_RECENCY_AMP = 128.0
SMALL_CONTENT_DIMS = [6, 7]

# Optional geometry presets.  head_dim=32 uses slower content pairs [14,15] and
# three recency pairs (8: inv=1e-3, amp=20; 10: inv=1.78e-4, amp=48;
# 12: inv=3.16e-5, amp=224), giving an analytical monotonic limit of ~45.8k
# tokens with enough softmax slope for sharp latest-match selection.  Its
# worst-case q.k bound is ~57.9k, so the fp16 guard restricts it to float32.
HEAD_DIM_GEOMETRIES: dict[int, tuple[list[int], list[tuple[int, float]]]] = {
    16: (list(SMALL_CONTENT_DIMS), [(SMALL_RECENCY_PAIR, SMALL_RECENCY_AMP),
                                    (SMALL_COARSE_RECENCY_PAIR, SMALL_COARSE_RECENCY_AMP)]),
    32: ([14, 15], [(8, 20.0), (10, 48.0), (12, 224.0)]),
}


def head_dim_geometry(head_dim: int) -> tuple[list[int], list[tuple[int, float]]]:
    if head_dim not in HEAD_DIM_GEOMETRIES:
        raise ValueError(f"unsupported head_dim {head_dim}; choose one of {sorted(HEAD_DIM_GEOMETRIES)}")
    content, recency = HEAD_DIM_GEOMETRIES[head_dim]
    return list(content), list(recency)


@dataclass
class CompiledLayout:
    num_slots: int
    num_regs: int
    ram_size: int
    hidden_size: int
    head_dim: int
    num_heads: int
    vocab_size: int
    embed_pairs: dict[str, Rail]
    embed_pair_count: int
    read_pairs: list[list[Rail]]  # [slot][nibble_bit]
    signals: dict[str, Rail]  # all circuit signals available after the final stage
    out_signals: dict[str, Rail]  # final token prediction bits
    num_layers: int
    pair_to_slot: dict[int, str] = field(default_factory=dict)
    max_context_tokens: int = 0

    @property
    def clean_bits(self) -> dict[str, Rail]:
        """Backward-compatible alias for :attr:`signals`."""
        return self.signals

    @clean_bits.setter
    def clean_bits(self, value: dict[str, Rail]) -> None:
        self.signals = value


def _token_id(slot: int, parity: int, nibble: int) -> int:
    return 3 + ((slot * 2 + parity) * 16 + nibble)


class ProgramCompiler:
    def __init__(self, program: Program, head_dim: int = HEAD_DIM):
        self.head_dim = int(head_dim)
        self.content_dims, self.recency_pairs = head_dim_geometry(self.head_dim)
        self.prog = program
        self.R = program.num_regs
        self.M = program.ram_size
        self.N = len(program.code)
        if program.entry != 0:
            raise ValueError("compiler assumes entry == 0: the initial frame encodes PC=0")
        if self.N == 0:
            raise ValueError("empty program: PC=0 never reaches the HALT sentinel 0xFFFF")
        if self.N >= HALT:
            raise ValueError("program has too many instructions for 16-bit PC")
        # state slots: PC(4 nibbles), regs(2 each), mem(2 each)
        self.S = 4 + 2 * self.R + 2 * self.M
        self.last_slot = self.S - 1
        self.vocab_size = 3 + self.S * 32
        self.next_pair = 0
        self.embed_pairs: dict[str, Rail] = {}
        self.read_pairs: list[list[Rail]] = [[] for _ in range(self.S)]

    def alloc_pair(self) -> int:
        p = self.next_pair
        self.next_pair += 1
        return p

    def rail(self, pair: int) -> Rail:
        return Rail(2 * pair, 2 * pair + 1)

    # ------------------------------------------------------------ embedding map
    def build_embedding_layout(self) -> None:
        self.const1 = self.alloc_pair()
        self.embed_pairs["const1"] = self.rail(self.const1)
        self.const0 = self.alloc_pair()
        self.embed_pairs["const0"] = self.rail(self.const0)
        self.slot_pairs: list[int] = []
        for s in range(self.S):
            p = self.alloc_pair()
            self.slot_pairs.append(p)
            self.embed_pairs[f"slot{s}"] = self.rail(p)
        self.par_pair = self.alloc_pair()
        self.embed_pairs["par"] = self.rail(self.par_pair)
        self.target_par_pair = self.alloc_pair()
        self.embed_pairs["target_par"] = self.rail(self.target_par_pair)
        self.nib_pairs: list[int] = []
        for b in range(4):
            p = self.alloc_pair()
            self.nib_pairs.append(p)
            self.embed_pairs[f"nib{b}"] = self.rail(p)
        self.embed_pair_count = self.next_pair
        # attention output pairs: 4 bits per state slot
        for s in range(self.S):
            bits = []
            for b in range(4):
                p = self.alloc_pair()
                bits.append(self.rail(p))
            self.read_pairs[s] = bits

    def token_features(self, slot: int | None, parity: int, nibble: int) -> dict[str, int]:
        feats = {"const1": 1, "const0": 0, "par": parity, "target_par": 0}
        for s in range(self.S):
            feats[f"slot{s}"] = 0
        for b in range(4):
            feats[f"nib{b}"] = 0
        if slot is not None:
            feats[f"slot{slot}"] = 1
            feats["par"] = parity
            feats["target_par"] = parity if slot == self.last_slot else 1 - parity
            for b in range(4):
                feats[f"nib{b}"] = (nibble >> b) & 1
        return feats

    # ------------------------------------------------------------- attention
    def build_attention(self):
        # Matrices are allocated after the final hidden size is known.
        specs: list[ReadHeadSpec] = []
        slot_feature_channels = {s: 2 * self.slot_pairs[s] for s in range(self.S)}
        par_pair = (2 * self.par_pair, 2 * self.par_pair + 1)
        target_pair = (2 * self.target_par_pair, 2 * self.target_par_pair + 1)
        val_chans = [2 * p for p in self.nib_pairs]  # positive rail channels
        for s in range(self.S):
            out_chans = [r.pos for r in self.read_pairs[s]]
            spec = ReadHeadSpec(
                head=s,
                slot=s,
                parity_mode="target",
                slot_feature_channels=slot_feature_channels,
                parity_pair=par_pair,
                q_parity_pair=target_pair,
                value_feature_channels=val_chans,
                output_channels=out_chans,
                const_channel=2 * self.const1,
                content_dims=self.content_dims,
                recency_pair=self.recency_pairs[0][0],
                recency_amp=self.recency_pairs[0][1],
                extra_recency_pairs=tuple(self.recency_pairs[1:]),
            )
            specs.append(spec)
        return specs

    # --------------------------------------------------------------- circuit
    def build(self) -> tuple[CompiledLayout, dict[str, Any], LayeredCircuit]:
        self.build_embedding_layout()
        self.attention_specs = self.build_attention()
        prog = self.prog
        S = self.S
        R = self.R
        M = self.M

        # Input signals to the circuit: embedding features + attention-read bits
        inputs: dict[str, Rail] = dict(self.embed_pairs)
        # Alias exact embedding features and attention reads to downstream names.
        # With sharply peaked recency softmax these read bits are already 0/1
        # (to float32 precision) and are re-thresholded by every gate.
        for name, rail in self.embed_pairs.items():
            inputs[f"_e_{name}"] = rail
        for s in range(S):
            for b in range(4):
                inputs[f"_rs{s}_{b}"] = self.read_pairs[s][b]
        # Defer the final hidden width until all circuit pairs are allocated;
        # LayeredCircuit.finalize validates every output pair against the
        # chosen Llama hidden_size and materializes the stage matrices.
        circuit = LayeredCircuit(None, inputs, first_free_pair=self.next_pair)

        # state bit names
        def pc_bit(i: int) -> str: return f"_rs{i // 4}_{i % 4}"
        def reg_bit(r: int, i: int) -> str: return f"_rs{4 + 2*r + (0 if i < 4 else 1)}_{i % 4}"
        def mem_bit(m: int, i: int) -> str: return f"_rs{4 + 2*R + 2*m + (0 if i < 4 else 1)}_{i % 4}"

        # Stage: PC equality with each instruction and HALT, plus whole-register
        # BR_IF zero tests.
        # PC bits after cleanup are pc_bit(0..15).
        pc_bits = [pc_bit(i) for i in range(16)]
        with circuit.stage() as st:
            pc_eq_ins: list[str] = []
            for i in range(self.N):
                name = f"pc_eq_{i}"
                st.new(name)
                lits = [(pc_bits[k], not ((i >> k) & 1)) for k in range(16)]
                st.builder.conjunction(name, lits, coeff=1.0)
                pc_eq_ins.append(name)
            pc_eq_halt = "pc_eq_halt"
            st.new(pc_eq_halt)
            lits = [(pc_bits[k], not ((HALT >> k) & 1)) for k in range(16)]
            st.builder.conjunction(pc_eq_halt, lits, coeff=1.0)
            # BR_IF takes the branch iff the whole 8-bit register is nonzero.
            cond_zero: dict[int, str] = {}
            for r in sorted({int(ins.a) for ins in prog.code if ins.op == "BR_IF"}):
                cz = f"cond_zero_{r}"
                st.new(cz)
                st.builder.conjunction(cz, [(reg_bit(r, k), True) for k in range(8)], coeff=1.0)
                cond_zero[r] = cz

        # ---- Compute instruction control and target PC bits ----
        # Next PC selection: because pc_eq_ins mutually exclusive and
        # pc_eq_halt, compute each bit via sum of ANDs.
        with circuit.stage() as st:
            next_pc_names = []
            for k in range(16):
                name = f"npc_{k}"
                st.new(name)
                next_pc_names.append(name)
                for i, ins in enumerate(prog.code):
                    sel = pc_eq_ins[i]
                    if ins.op == "JMP":
                        target = int(ins.a)
                        if target == self.N:
                            target = HALT
                        if (target >> k) & 1:
                            st.builder.conjunction(name, [(sel, False)], coeff=1.0)
                    elif ins.op == "BR_IF":
                        tb, eb = int(ins.b), int(ins.c)
                        if tb == self.N:
                            tb = HALT
                        if eb == self.N:
                            eb = HALT
                        cz = cond_zero[int(ins.a)]
                        # branch taken (reg != 0) if not cz; not taken if cz
                        if (tb >> k) & 1:
                            st.builder.conjunction(name, [(sel, False), (cz, True)], coeff=1.0)
                        if (eb >> k) & 1:
                            st.builder.conjunction(name, [(sel, False), (cz, False)], coeff=1.0)
                    elif ins.op == "RET":
                        target = HALT
                        if (target >> k) & 1:
                            st.builder.conjunction(name, [(sel, False)], coeff=1.0)
                    else:
                        target = i + 1
                        if target == self.N:
                            target = HALT
                        if (target >> k) & 1:
                            st.builder.conjunction(name, [(sel, False)], coeff=1.0)
                # halt stays halt
                if (HALT >> k) & 1:
                    st.builder.conjunction(name, [(pc_eq_halt, False)], coeff=1.0)

        # ---- Per-instruction operand selection A and B (8-bit) ----
        # Define operand bits for each instruction:
        #  only instructions that write/use A: ADD,SUB,AND,OR,XOR,CMP_EQ,CMP_LT,LOAD,STORE,MOV,BR_IF(cond),RET(return reg),CONST
        # A = first source register or immediate; B = second source register or immediate
        def ins_a_bits(ins: Instr) -> list[str]:
            if ins.op == "CONST":
                v = int(ins.a) & 0xFF
                return ["const1" if (v >> k) & 1 else "const0" for k in range(8)]
            if ins.op == "MOV":
                return [reg_bit(int(ins.a), k) for k in range(8)]
            if ins.op in ("SHR", "SHL"):
                return [reg_bit(int(ins.a), k) for k in range(8)]
            if ins.op in ("ADD", "SUB", "AND", "OR", "XOR", "CMP_EQ", "CMP_LT"):
                return [reg_bit(int(ins.a), k) for k in range(8)]
            if ins.op == "LOAD":
                return [reg_bit(int(ins.a), k) for k in range(8)]  # address
            if ins.op == "STORE":
                return [reg_bit(int(ins.a), k) for k in range(8)]  # address
            if ins.op == "BR_IF":
                return [reg_bit(int(ins.a), k) for k in range(8)]
            if ins.op == "RET":
                return [reg_bit(int(ins.a), k) for k in range(8)]
            return ["const0" for _ in range(8)]

        def ins_b_bits(ins: Instr) -> list[str]:
            if ins.op in ("ADD", "SUB", "AND", "OR", "XOR", "CMP_EQ", "CMP_LT"):
                return [reg_bit(int(ins.b), k) for k in range(8)]
            if ins.op == "STORE":
                return [reg_bit(int(ins.b), k) for k in range(8)]
            return ["const0" for _ in range(8)]

        # Select A/B bits via sum of AND(sel_i, bit_i) in one stage.  These bits
        # are selected by PC; for instructions with no use they are 0.
        with circuit.stage() as st:
            sel_a = []
            sel_b = []
            pre_a = [ins_a_bits(ins) for ins in prog.code]
            pre_b = [ins_b_bits(ins) for ins in prog.code]
            for k in range(8):
                n = f"opA_{k}"; st.new(n); sel_a.append(n)
                nb = f"opB_{k}"; st.new(nb); sel_b.append(nb)
                for i, ins in enumerate(prog.code):
                    sel = pc_eq_ins[i]
                    ab = pre_a[i][k]
                    bb = pre_b[i][k]
                    # Skip terms that can only contribute 0; this keeps the
                    # MLP width proportional to real datapath uses.
                    if ab != "const0":
                        lits = [(sel, False)] if ab == "const1" else [(sel, False), (ab, False)]
                        st.builder.conjunction(n, lits, coeff=1.0)
                    if bb != "const0":
                        lits = [(sel, False)] if bb == "const1" else [(sel, False), (bb, False)]
                        st.builder.conjunction(nb, lits, coeff=1.0)
        # Wait: if ab is const0, conjunction(sel, const0) yields 0 (valid). If bit_i is 1 then exact 1.

        # ---- Shared ALU: bitwise + parallel-prefix ADD/SUB + CMP_EQ/CMP_LT ----
        with circuit.stage() as st:
            and_bits, or_bits, xor_bits = [], [], []
            sub_p_bits, sub_g_bits = [], []
            for k in range(8):
                a = f"and_{k}"; st.new(a); st.builder.gate_and(a, sel_a[k], sel_b[k]); and_bits.append(a)
                o = f"or_{k}"; st.new(o); st.builder.gate_or(o, sel_a[k], sel_b[k]); or_bits.append(o)
                x = f"xor_{k}"; st.new(x); st.builder.gate_xor(x, sel_a[k], sel_b[k]); xor_bits.append(x)
                # A + (~B) + 1: propagate = XNOR(A,B), generate = A & ~B
                sp = f"sub_p_{k}"; st.new(sp)
                st.builder.conjunction(sp, [(sel_a[k], False), (sel_b[k], False)], coeff=1.0)
                st.builder.conjunction(sp, [(sel_a[k], True), (sel_b[k], True)], coeff=1.0)
                sub_p_bits.append(sp)
                sg = f"sub_g_{k}"; st.new(sg)
                st.builder.conjunction(sg, [(sel_a[k], False), (sel_b[k], True)], coeff=1.0)
                sub_g_bits.append(sg)
            # subtraction carry-in is 1: fold c0 into bit-0 generate: g0 | p0 = A0 | ~B0
            folded = "sub_g_init0"; st.new(folded)
            st.builder.conjunction(folded, [(sel_a[0], False)], coeff=1.0)
            st.builder.conjunction(folded, [(sel_b[0], True)], coeff=1.0)
            st.builder.conjunction(folded, [(sel_a[0], False), (sel_b[0], True)], coeff=-1.0)

        # Kogge-Stone parallel prefix for both ADD (c0=0) and SUB (c0=1 folded).
        add_G = list(and_bits)
        add_P = list(xor_bits)
        sub_G = [folded] + list(sub_g_bits[1:])
        sub_P = list(sub_p_bits)

        def _prefix_round(G, P, d, tag):
            newG, newP = [], []
            for i in range(8):
                gn = f"{tag}_G{d}_{i}"; st.new(gn)
                pn = f"{tag}_P{d}_{i}"; st.new(pn)
                if i < d:
                    st.builder.conjunction(gn, [(G[i], False)], coeff=1.0)
                    st.builder.conjunction(pn, [(P[i], False)], coeff=1.0)
                else:
                    # G_new = G_i OR (P_i AND G_prev)
                    st.builder.conjunction(gn, [(G[i], False)], coeff=1.0)
                    st.builder.conjunction(gn, [(P[i], False), (G[i - d], False)], coeff=1.0)
                    st.builder.conjunction(gn, [(G[i], False), (P[i], False), (G[i - d], False)], coeff=-1.0)
                    st.builder.conjunction(pn, [(P[i], False), (P[i - d], False)], coeff=1.0)
                newG.append(gn); newP.append(pn)
            return newG, newP

        for d in (1, 2, 4):
            with circuit.stage() as st:
                add_G, add_P = _prefix_round(add_G, add_P, d, "ap")
                sub_G, sub_P = _prefix_round(sub_G, sub_P, d, "sp")

        # Sum bits and comparison in one final ALU stage.
        with circuit.stage() as st:
            add_sums, sub_sums = [], []
            for k in range(8):
                sa = f"alu_add_{k}"; st.new(sa); add_sums.append(sa)
                carry_a = "const0" if k == 0 else add_G[k - 1]
                st.builder.gate_xor(sa, xor_bits[k], carry_a)
                ss = f"alu_sub_{k}"; st.new(ss); sub_sums.append(ss)
                carry_s = "const1" if k == 0 else sub_G[k - 1]
                st.builder.gate_xor(ss, sub_p_bits[k], carry_s)
            # A < B iff subtraction produce no carry out (G final of bit 7 == 0)
            cmplt = "cmp_lt"; st.new(cmplt)
            st.builder.conjunction(cmplt, [(sub_G[7], True)], coeff=1.0)
            cmpeq = "cmp_eq"; st.new(cmpeq)
            # equality = all bits equal; build AND of XNOR terms directly via gate facts:
            # XOR=0 for every bit: conjunction of NOT xor bits.
            st.builder.conjunction(cmpeq, [(xor_bits[k], True) for k in range(8)], coeff=1.0)

        # ---- RAM dynamic load: MUX tree over M words using address sel_a ----
        # Build bitwise selection of M words by address bits. M should be power of two 16.
        # Level 0 words: mem_bit(m,k). At level l select by sel_a[l] (LSB first) using MUX.
        if M > 0:
            if M & (M - 1) != 0:
                raise ValueError("RAM size must be power of two")
            mem_val_names = [[mem_bit(m, k) for k in range(8)] for m in range(M)]
            levels = int(math.log2(M))
            cur = mem_val_names
            for l in range(levels):
                nxt = []
                with circuit.stage() as st:
                    for idx in range(len(cur) // 2):
                        pair_bits = []
                        for k in range(8):
                            name = f"ld_l{l}_{idx}_{k}"
                            st.new(name)
                            st.builder.gate_mux(name, sel_a[l], cur[2 * idx + 1][k], cur[2 * idx][k])
                            pair_bits.append(name)
                        nxt.append(pair_bits)
                cur = nxt
            load_bits = cur[0]  # 8 bits

            # ---- Memory writeback: for each word m, if STORE and addr==m then B ----
            with circuit.stage() as st:
                store_names = []
                for i, ins in enumerate(prog.code):
                    if ins.op == "STORE":
                        store_names.append(pc_eq_ins[i])
                addr_eq = []
                for m in range(M):
                    name = f"we_m{m}"; st.new(name)
                    lits = [(sel_a[k], not ((m >> k) & 1)) for k in range(8)]
                    for sn in store_names:
                        st.builder.conjunction(name, [(sn, False)] + lits, coeff=1.0)
                    addr_eq.append(name)
            with circuit.stage() as st:
                new_mem = {}
                for m in range(M):
                    for k in range(8):
                        name = f"nmem_{m}_{k}"; st.new(name)
                        st.builder.gate_mux(name, addr_eq[m], sel_b[k], mem_bit(m, k))
                        new_mem[(m, k)] = name
        else:
            load_bits = ["const0"] * 8
            new_mem = {}

        # ---- Register writeback ----
        # For each reg r and bit k: new value = if any instruction writes r then result_bit else old.
        # Compute write enable per reg (OR of pc_eq for instructions with dst==r and result op).
        # result_bits per opcode selected into a single `wb_bits` per word? Since only one instruction executes,
        # compute result_bit[k] = OR_i (pc_eq_i AND result_i[k]) for all instructions that write a register.
        def ins_result_bits(ins: Instr) -> list[str] | None:
            if ins.op == "MOV":
                return [reg_bit(int(ins.a), k) for k in range(8)]
            if ins.op == "CONST":
                v = int(ins.a) & 0xFF
                return ["const1" if (v >> k) & 1 else "const0" for k in range(8)]
            if ins.op == "ADD":
                return add_sums
            if ins.op == "SUB":
                return sub_sums
            if ins.op == "AND":
                return and_bits
            if ins.op == "OR":
                return or_bits
            if ins.op == "XOR":
                return xor_bits
            if ins.op == "SHR":
                sh = int(ins.b)
                return [reg_bit(int(ins.a), k + sh) if k + sh < 8 else "const0" for k in range(8)]
            if ins.op == "SHL":
                sh = int(ins.b)
                return [reg_bit(int(ins.a), k - sh) if k - sh >= 0 else "const0" for k in range(8)]
            if ins.op == "CMP_EQ":
                return [cmpeq] + ["const0"] * 7
            if ins.op == "CMP_LT":
                return [cmplt] + ["const0"] * 7
            if ins.op == "LOAD":
                return load_bits
            if ins.op in ("STORE", "JMP", "BR_IF"):
                # STORE writes no register; branches none
                return None
            if ins.op == "RET":
                return None
            return None

        # RET semantics: return value goes to reg 0 (IR oracle returns regs[0] after setting regs[0]=regs[a]).
        # We handle RET as writing reg 0 = operand A.
        result_bits_by_ins: list[list[str] | None] = []
        for i, ins in enumerate(prog.code):
            if ins.op == "RET":
                result_bits_by_ins.append([reg_bit(int(ins.a), k) for k in range(8)])
            else:
                result_bits_by_ins.append(ins_result_bits(ins))

        writers_by_reg: dict[int, list[tuple[list[str], str]]] = {r: [] for r in range(R)}
        for i, ins in enumerate(prog.code):
            rb = result_bits_by_ins[i]
            if rb is None:
                continue
            dst = 0 if ins.op == "RET" else ins.dst
            if dst is None:
                continue
            dr = int(dst)
            if 0 <= dr < R:
                writers_by_reg[dr].append((rb, pc_eq_ins[i]))
        with circuit.stage() as st:
            next_reg = {}
            for r in range(R):
                writers = writers_by_reg[r]
                writer_eqs = [w for _, w in writers]
                for k in range(8):
                    name = f"nreg_{r}_{k}"; st.new(name)
                    next_reg[(r, k)] = name
                    for rb, w in writers:
                        bit = rb[k]
                        if bit == "const0":
                            continue
                        if bit == "const1":
                            st.builder.conjunction(name, [(w, False)], coeff=1.0)
                        else:
                            st.builder.conjunction(name, [(w, False), (bit, False)], coeff=1.0)
                    # preserve old value when none of the writers is selected
                    lits = [(reg_bit(r, k), False)] + [(w, True) for w in writer_eqs]
                    st.builder.conjunction(name, lits, coeff=1.0)
        # Need old-value preservation also for memory when no STORE selected handled by MUX addr_eq (if addr_eq=0 then old), fine.
        # PC next bits already computed.

        # ---- Assemble final next-state bits ----
        # State slots: PC low/high, regs low/high, mem low/high; next_state_bits[slot][nibble_bit]
        next_state: list[list[str]] = []
        # 16-bit PC split into four nibble slots.
        for ps in range(4):
            next_state.append([next_pc_names[4 * ps + k] for k in range(4)])
        for r in range(R):
            next_state.append([next_reg[(r, k)] for k in range(4)])
            next_state.append([next_reg[(r, 4 + k)] for k in range(4)])
        for m in range(M):
            next_state.append([new_mem[(m, k)] for k in range(4)])
            next_state.append([new_mem[(m, 4 + k)] for k in range(4)])

        # ---- Next-token prediction bits ----
        # Current token metadata (exact embedding, cleaned aliases):
        # slot_s = _e_slot{s}, target_par/par, nibble bits _e_nib{b}
        # Output token:
        #  if current slot < last: slot_next = slot+1, parity_next = par, nibble = next_state[slot+1]
        #  if current slot == last: if old PC == HALT -> EOS; else slot_next=0, parity_next=1-par, nibble=next_state[0]
        # Note old PC source at last slot via cur read = current frame's PC; pc_eq_halt is based on source old PC bits
        # for current position (which is cur at last slot, prev elsewhere). At last slot pc_eq_halt tells HALT.
        # Build output feature bits: out_eos, out_slot_s (one-hot), out_par, out_nibble[4].
        # We can compute a compact "output token index" directly? lm_head needs features; allocate final signals.
        with circuit.stage() as st:
            # is_last = slot_last embedding
            is_last = "_e_slot" + str(self.last_slot)
            out_eos = "out_eos"; st.new(out_eos)
            st.builder.conjunction(out_eos, [(is_last, False), (pc_eq_halt, False)], coeff=1.0)
            # For nibble bit b: select next_state slot based on current slot (one-hot) and slot_after_last.
            out_nib = []
            for b in range(4):
                name = f"out_nib{b}"; st.new(name); out_nib.append(name)
                for s in range(S):
                    cur_slot = f"_e_slot{s}"
                    if s < self.last_slot:
                        # current slot s -> next slot s+1, only if not EOS (s<last so not eos)
                        st.builder.conjunction(name, [(cur_slot, False), (next_state[s + 1][b], False)], coeff=1.0)
                    else:
                        # last slot -> next slot0, only when not halt
                        st.builder.conjunction(name, [(cur_slot, False), (pc_eq_halt, True), (next_state[0][b], False)], coeff=1.0)
            # Output parity: same as current par except last slot toggles when not eos.
            out_par = "out_par"; st.new(out_par)
            # if not last and par=1 ->1 ; if last and not halt and 1-par=1 -> par=0
            # compute using conditions: out_par = (not last)*par + last*not_halt*(1-par)
            # DNF terms
            for s in range(self.last_slot):
                cur = f"_e_slot{s}"
                st.builder.conjunction(out_par, [(cur, False), ("_e_par", False)], coeff=1.0)
            st.builder.conjunction(out_par, [(is_last, False), (pc_eq_halt, True), ("_e_par", True)], coeff=1.0)
            # Output slot one-hot: next slot after current slot, or 0 at last (unless eos -> all 0)
            out_slots = []
            for ns in range(S):
                name = f"out_slot{ns}"; st.new(name); out_slots.append(name)
                # previous current slot = ns-1 (for ns>=1, current slot ns-1 normal)
                if ns >= 1:
                    prev_slot = ns - 1
                    if prev_slot != self.last_slot:
                        st.builder.conjunction(name, [(f"_e_slot{prev_slot}", False)], coeff=1.0)
                # ns=0 after last slot when not halt
                if ns == 0:
                    st.builder.conjunction(name, [(is_last, False), (pc_eq_halt, True)], coeff=1.0)

        out_signals: dict[str, Rail] = {"eos": circuit.available[out_eos], "par": circuit.available[out_par]}
        for ns in range(S):
            out_signals[f"slot{ns}"] = circuit.available[out_slots[ns]]
        for b in range(4):
            out_signals[f"nib{b}"] = circuit.available[out_nib[b]]

        # Determine final hidden size from all pairs allocated by circuit stages.
        pair_count = circuit.next_pair
        self.next_pair = pair_count
        min_h = max(pair_count * 2, self.S * self.head_dim + self.head_dim)
        # Llama hidden_size must be divisible by head_dim; choose enough pairs.
        num_heads = max(self.S + 1, (min_h + self.head_dim - 1) // self.head_dim)
        H = num_heads * self.head_dim
        # round pair capacity up to even and ensure all H/2 pairs exist
        circuit.finalize(H)

        layout = CompiledLayout(
            num_slots=S,
            num_regs=R,
            ram_size=M,
            hidden_size=H,
            head_dim=self.head_dim,
            num_heads=num_heads,
            vocab_size=self.vocab_size,
            embed_pairs=dict(self.embed_pairs),
            embed_pair_count=self.embed_pair_count,
            read_pairs=[list(x) for x in self.read_pairs],
            signals={},  # populated below
            out_signals=out_signals,
            num_layers=len(circuit.stages),
            max_context_tokens=recency_monotonic_limit(
                head_dim=self.head_dim,
                rope_theta=ROPE_THETA,
                recency_pairs=self.recency_pairs,
            ),
        )
        # record all available circuit signals for tests/debugging
        layout.signals = dict(circuit.available)
        # attention projections at final H
        q = torch.zeros(H, H, dtype=torch.float64)
        k = torch.zeros(H, H, dtype=torch.float64)
        v = torch.zeros(H, H, dtype=torch.float64)
        o = torch.zeros(H, H, dtype=torch.float64)
        rms = math.sqrt(2.0)
        for spec in self.attention_specs:
            spec.build(q, k, v, o, hidden_size=H, head_dim=self.head_dim, rms=rms)
        attn_weights = {
            "q": q.float(), "k": k.float(), "v": v.float(), "o": o.float(),
        }
        return layout, attn_weights, circuit
