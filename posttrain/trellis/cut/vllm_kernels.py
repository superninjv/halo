# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Portable SM80+ Triton kernels for Inkling 2 Mini BF16 prefill/eval.

Adapted from vLLM's Inkling 2 integration (pull request 69028, commit b426b46):
- `grouped_gemm` from `vllm/models/inkling2/nvidia/ops/grouped_gemm.py` (extended with int64
  index arithmetic and configurable tile sizes).
- `rel_attention_varlen` adapted from `vllm/models/inkling2/nvidia/ops/attention_sm90.py`
  for unpaged contiguous varlen batches with direct `bias_table[token, head, dist]` indexing,
  fused attention sink (`sigmoid(lse - sink)`), and fused output gate (`sigmoid(gate)`).
- `softcapped_swiglu`, `combine_experts`, and `short_conv_varlen` are portable pure-Triton
  kernels matching Inkling 2 Mini's reference equations with zero PTX assembly or SM90+ ops.
"""

import math
import os

import torch
import triton
import triton.language as tl

# Natural log of 2 and its reciprocal, for base-2 online softmax in Triton.
_LN2 = tl.constexpr(0.6931471805599453)
_LOG2E = tl.constexpr(1.4426950408889634)


@triton.jit
def _tanh_exact(x):
    """Overflow-safe tanh(x) in fp32 without NVIDIA-only libdevice calls."""
    ax = tl.abs(x)
    e = tl.exp(-2.0 * ax)
    t = (1.0 - e) / (1.0 + e)
    return tl.where(x >= 0.0, t, -t)


@triton.jit
def _sigmoid(x):
    """fp32 logistic sigmoid."""
    return 1.0 / (1.0 + tl.exp(-x))


# ----------------------------------------------------------------------------------------
# 1. BF16 grouped GEMM over expert-sorted rows (from vLLM grouped_gemm.py)
# ----------------------------------------------------------------------------------------


def _is_rocm() -> bool:
    return getattr(torch.version, "hip", None) is not None


def _default_grouped_gemm_cfg(
    device: torch.device,
    num_rows: int,
    num_experts: int,
    n: int,
    k: int,
) -> tuple[int, int, int, int, int]:
    """SM-aware default (BM, BN, BK, num_warps, num_stages), strictly <= 64 KB smem on SM80/SM90/SM120."""
    avg_rows = num_rows // max(num_experts, 1)
    if _is_rocm():
        bm = 32 if avg_rows < 48 else 64
        bn = 64 if n <= 64 else 128
        return bm, bn, 64, 4, 2
    if avg_rows < 48:
        return 32, min(128, max(32, triton.next_power_of_2(n))), 64, 4, 3
    if avg_rows >= 256 and n >= 128 and k >= 64:
        return 128, 128, 64, 8, 2
    return 64, 128, 64, 4, 2


@triton.jit
def _grouped_gemm_kernel(
    X,
    W,
    Y,
    Perm,
    Offsets,
    num_rows,
    N: tl.constexpr,
    K: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    EXPERTS_POW2: tl.constexpr,
    TOPK: tl.constexpr,
    GATHER: tl.constexpr,
    ACCUMULATE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    # 1D L2-swizzled grid over (row block, n tile): eliminates grid.y > 65535 at T=1M and
    # keeps W[expert, cols, :] and X[rows, :] hot in L2 across GROUP_SIZE_M consecutive blocks.
    pid = tl.program_id(0)
    num_rows_i32 = tl.zeros((), dtype=tl.int32) + num_rows
    max_blocks = tl.cdiv(num_rows_i32, BM) + tl.minimum(NUM_EXPERTS, num_rows_i32) - 1
    num_pid_n = tl.cdiv(N, BN)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = tl.minimum(max_blocks - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    experts = tl.arange(0, EXPERTS_POW2)
    starts = tl.load(Offsets + experts, experts < NUM_EXPERTS, other=0)
    ends = tl.load(Offsets + experts + 1, experts < NUM_EXPERTS, other=0)
    blocks = tl.cumsum(tl.cdiv(ends - starts, BM), 0)
    expert = tl.sum((blocks <= pid_m).to(tl.int32), 0)
    if expert >= NUM_EXPERTS:
        return
    block = pid_m - tl.max(tl.where(blocks <= pid_m, blocks, 0), 0)
    rows = tl.load(Offsets + expert).to(tl.int64) + block.to(tl.int64) * BM + tl.arange(0, BM)
    row_mask = rows < tl.load(Offsets + expert + 1).to(tl.int64)
    if GATHER:
        x_rows = (tl.load(Perm + rows, row_mask, other=0) // TOPK).to(tl.int64)
    else:
        x_rows = rows
    cols = (pid_n * BN + tl.arange(0, BN)).to(tl.int64)
    col_mask = cols < N
    ks = tl.arange(0, BK)
    x_ptrs = X + x_rows[:, None] * K + ks[None, :]
    w_ptrs = W + (expert.to(tl.int64) * N + cols[None, :]) * K + ks[:, None]
    acc = tl.zeros((BM, BN), tl.float32)
    if (K % BK == 0) and (N % BN == 0):
        for _ in range(0, K, BK):
            x = tl.load(x_ptrs, row_mask[:, None], other=0.0)
            w = tl.load(w_ptrs)
            acc = tl.dot(x, w, acc)
            x_ptrs += BK
            w_ptrs += BK
    else:
        for k in range(0, K, BK):
            k_mask = (k + ks) < K
            x = tl.load(x_ptrs, row_mask[:, None] & k_mask[None, :], other=0.0)
            w = tl.load(w_ptrs, k_mask[:, None] & col_mask[None, :], other=0.0)
            acc = tl.dot(x, w, acc)
            x_ptrs += BK
            w_ptrs += BK
    y_ptrs = Y + rows[:, None] * N + cols[None, :]
    mask = row_mask[:, None] & col_mask[None, :]
    if ACCUMULATE:
        acc += tl.load(y_ptrs, mask, other=0.0).to(tl.float32)
    tl.store(y_ptrs, acc.to(Y.dtype.element_ty), mask)


_GROUPED_GEMM_FWD_CONFIGS = [
    triton.Config({"BM": 128, "BN": 128, "BK": 32, "GROUP_SIZE_M": 8}, num_warps=4, num_stages=3),
    triton.Config({"BM": 128, "BN": 128, "BK": 64, "GROUP_SIZE_M": 8}, num_warps=4, num_stages=2),
    triton.Config({"BM": 128, "BN": 128, "BK": 64, "GROUP_SIZE_M": 8}, num_warps=8, num_stages=2),
    triton.Config({"BM": 128, "BN": 128, "BK": 32, "GROUP_SIZE_M": 8}, num_warps=8, num_stages=3),
    triton.Config({"BM": 64, "BN": 128, "BK": 64, "GROUP_SIZE_M": 8}, num_warps=4, num_stages=2),
    triton.Config({"BM": 64, "BN": 128, "BK": 64, "GROUP_SIZE_M": 8}, num_warps=4, num_stages=3),
    triton.Config({"BM": 128, "BN": 64, "BK": 64, "GROUP_SIZE_M": 8}, num_warps=4, num_stages=3),
    triton.Config({"BM": 64, "BN": 64, "BK": 64, "GROUP_SIZE_M": 8}, num_warps=4, num_stages=4),
]

_grouped_gemm_kernel_autotuned = triton.autotune(
    configs=_GROUPED_GEMM_FWD_CONFIGS,
    key=["N", "K", "NUM_EXPERTS", "GATHER"],
)(_grouped_gemm_kernel)


def grouped_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    perm: torch.Tensor,
    offsets: torch.Tensor,
    num_rows: int,
    topk: int,
    gather: bool,
    out: torch.Tensor | None = None,
    block_m: int | None = None,
    block_n: int | None = None,
    block_k: int | None = None,
    num_warps: int | None = None,
    num_stages: int | None = None,
) -> torch.Tensor:
    """Compute `out[r] = x[src] @ weight[expert(r)].T` in BF16 with FP32 accumulation.

    Inputs:
      x: [T, K] BF16 (when gather=True) or [num_rows, K] BF16 (when gather=False).
      weight: [E, N, K] BF16 row-major expert matrices.
      perm: [num_rows] int32 mapping sorted row r -> flat slot (token * topk + slot).
      offsets: [E + 1] int32 cumulative counts per expert.
    Output: [num_rows, N] BF16.
    """
    num_experts, n, k = weight.shape
    accumulate = out is not None
    if out is None:
        out = x.new_empty(num_rows, n)
    if num_rows == 0:
        return out
    assert out.is_contiguous() and out.shape == (num_rows, n)

    explicit = any(v is not None for v in (block_m, block_n, block_k, num_warps, num_stages))
    use_autotune = (
        not explicit
        and not accumulate
        and not _is_rocm()
        and os.environ.get("TRITON_INTERPRET") != "1"
        and num_rows >= 32 * max(num_experts, 1)
        and n >= 64
        and k >= 64
    )
    if use_autotune:
        def _grid(meta):
            mb = triton.cdiv(num_rows, meta["BM"]) + min(num_experts, num_rows) - 1
            return (triton.cdiv(n, meta["BN"]) * mb,)

        _grouped_gemm_kernel_autotuned[_grid](
            x,
            weight,
            out,
            perm,
            offsets,
            num_rows,
            N=n,
            K=k,
            NUM_EXPERTS=num_experts,
            EXPERTS_POW2=triton.next_power_of_2(num_experts),
            TOPK=topk,
            GATHER=gather,
            ACCUMULATE=False,
        )
        return out

    def_bm, def_bn, def_bk, def_nw, def_ns = _default_grouped_gemm_cfg(x.device, num_rows, num_experts, n, k)
    bm = def_bm if block_m is None else int(block_m)
    bn = min(def_bn if block_n is None else int(block_n), max(16, triton.next_power_of_2(n)))
    bk = def_bk if block_k is None else int(block_k)
    nw = def_nw if num_warps is None else int(num_warps)
    ns = def_ns if num_stages is None else int(num_stages)
    max_blocks = triton.cdiv(num_rows, bm) + min(num_experts, num_rows) - 1
    if max_blocks > 0:
        _grouped_gemm_kernel[(triton.cdiv(n, bn) * max_blocks,)](
            x,
            weight,
            out,
            perm,
            offsets,
            num_rows,
            N=n,
            K=k,
            NUM_EXPERTS=num_experts,
            EXPERTS_POW2=triton.next_power_of_2(num_experts),
            TOPK=topk,
            GATHER=gather,
            ACCUMULATE=accumulate,
            BM=bm,
            BN=bn,
            BK=bk,
            GROUP_SIZE_M=8,
            num_warps=nw,
            num_stages=ns,
        )
    return out


# ----------------------------------------------------------------------------------------
# 2. Fused softcapped SwiGLU (split gate | up layout) and deterministic expert combine
# ----------------------------------------------------------------------------------------


@triton.jit
def _softcapped_swiglu_kernel(
    GateUp,
    Out,
    stride_in_row,
    stride_out_row,
    N: tl.constexpr,
    GATE_CAP: tl.constexpr,
    UP_CAP: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Compute softcap(gate, GATE_CAP) * sigmoid(gate) * softcap(up, UP_CAP) -> bf16.

    GateUp has gate in columns [0, N) and up in columns [N, 2*N) (split_gate_and_up layout).
    """
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = cols < N
    in_base = GateUp + row * stride_in_row
    gate = tl.load(in_base + cols, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(in_base + N + cols, mask=mask, other=0.0).to(tl.float32)
    sg = _tanh_exact(gate * (1.0 / GATE_CAP)) * GATE_CAP
    su = _tanh_exact(up * (1.0 / UP_CAP)) * UP_CAP
    val = sg * _sigmoid(gate) * su
    tl.store(Out + row * stride_out_row + cols, val.to(tl.bfloat16), mask=mask)


def softcapped_swiglu(gate_up: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
    """Apply Inkling 2 Mini's softcapped SwiGLU to [rows, 2 * inter] BF16 -> [rows, inter] BF16."""
    rows, two_n = gate_up.shape
    n = two_n // 2
    out = gate_up.new_empty((rows, n), dtype=torch.bfloat16)
    if rows == 0:
        return out
    block_n = 128
    _softcapped_swiglu_kernel[(rows, triton.cdiv(n, block_n))](
        gate_up,
        out,
        gate_up.stride(0),
        out.stride(0),
        N=n,
        GATE_CAP=gate_cap,
        UP_CAP=up_cap,
        BLOCK_N=block_n,
        num_warps=4,
    )
    return out


@triton.jit
def _combine_experts_kernel(
    DownOut,
    InvPerm,
    Weights,
    Out,
    stride_down_row,
    stride_out_row,
    H: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Gather each token's TOPK expert outputs, weight-sum in fp32, round once to bf16."""
    tok = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = cols < H
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    slot_base = tok * TOPK
    for slot in tl.static_range(TOPK):
        sorted_row = tl.load(InvPerm + slot_base + slot).to(tl.int64)
        w = tl.load(Weights + slot_base + slot).to(tl.float32)
        v = tl.load(DownOut + sorted_row * stride_down_row + cols, mask=mask, other=0.0).to(tl.float32)
        acc += v * w
    tl.store(Out + tok * stride_out_row + cols, acc.to(tl.bfloat16), mask=mask)


def combine_experts(
    down_out: torch.Tensor, inv_perm: torch.Tensor, routing_weights: torch.Tensor
) -> torch.Tensor:
    """Deterministic zero-atomic expert combine: [T * topk, H] BF16 -> [T, H] BF16."""
    tokens, topk = routing_weights.shape
    hidden = down_out.shape[1]
    out = down_out.new_empty((tokens, hidden), dtype=torch.bfloat16)
    if tokens == 0:
        return out
    block_h = 256
    _combine_experts_kernel[(tokens, triton.cdiv(hidden, block_h))](
        down_out,
        inv_perm,
        routing_weights,
        out,
        down_out.stride(0),
        out.stride(0),
        H=hidden,
        TOPK=topk,
        BLOCK_H=block_h,
        num_warps=4,
    )
    return out


# ----------------------------------------------------------------------------------------
# 3. Unpaged varlen relative-bias + sink + gate FlashAttention (from attention_sm90.py)
# ----------------------------------------------------------------------------------------


@triton.jit
def _rel_attn_varlen_kernel(
    Q,
    K,
    V,
    Bias,
    Gate,
    Sink,
    Out,
    TileDocStart,
    TileDocLen,
    TileFirstTok,
    q_base,
    tq,
    softmax_scale,
    stride_q_t,
    stride_q_h,
    stride_k_t,
    stride_k_h,
    stride_v_t,
    stride_v_h,
    stride_b_t,
    stride_b_h,
    stride_gate_t,
    stride_sink_t,
    stride_out_t,
    G: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    WINDOW: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Fused varlen FlashAttention with Inkling 2 relative bias, attention sink, and output gate.

    Each program handles `TOKENS = BLOCK_M // G` consecutive query positions of one document
    across all `G` query heads sharing `kv_head`, loading K and V once per KV head.
    """
    TOKENS: tl.constexpr = BLOCK_M // G
    tile_id = tl.program_id(0)
    kv_head = tl.program_id(1)
    doc_start = tl.load(TileDocStart + tile_id)
    doc_len = tl.load(TileDocLen + tile_id)
    first_tok = tl.load(TileFirstTok + tile_id)

    rows = tl.arange(0, BLOCK_M)
    local_tok = first_tok + rows // G
    # Q, Bias, Gate, Sink, Out are indexed relative to q_base (0 for full packed batches;
    # nonzero when chunking queries of a single document longer than MAX_BIAS_TOKENS).
    # Clamping q_token < tq prevents out-of-bounds reads on the final partial tile of a chunk.
    q_token = (doc_start + local_tok - q_base).to(tl.int64)
    row_valid = (rows < TOKENS * G) & (local_tok < doc_len) & (q_token >= 0) & (q_token < tq)
    head = kv_head * G + rows % G

    q_token_safe = tl.where(row_valid, q_token, 0)
    head_safe = tl.where(row_valid, head, 0)

    offs_d = tl.arange(0, D)
    q = tl.load(
        Q + q_token_safe[:, None] * stride_q_t + head_safe[:, None] * stride_q_h + offs_d[None, :],
        mask=row_valid[:, None],
        other=0.0,
    )

    pos_lo = first_tok
    chunk_doc_end = tl.minimum(doc_len, q_base + tq - doc_start)
    pos_hi = tl.minimum(first_tok + TOKENS, chunk_doc_end) - 1
    n_lo = 0
    if WINDOW > 0:
        n_lo = tl.maximum(pos_lo - (WINDOW - 1), 0) // BLOCK_N
    n_hi = (pos_hi + 1 + BLOCK_N - 1) // BLOCK_N

    bias_row_base = Bias + q_token_safe * stride_b_t + head_safe * stride_b_h
    k_head_base = K + kv_head.to(tl.int64) * stride_k_h
    v_head_base = V + kv_head.to(tl.int64) * stride_v_h

    qk_scale = softmax_scale * _LOG2E
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)

    # Split the key-tile loop at n_split so Triton's SM90 software pipeliner sees two branchless
    # loops instead of a conditional tl.load inside an scf.if (avoids Triton 3.1.0 pipeliner
    # "operation scheduled before its operands" while still skipping bias loads when dist >= E).
    n_split = tl.maximum(n_lo, tl.minimum(n_hi, tl.maximum(pos_lo - E + 1, 0) // BLOCK_N))

    for n in range(n_lo, n_split):
        keys = n * BLOCK_N + tl.arange(0, BLOCK_N)
        key_valid = keys < doc_len
        kv_tok = (doc_start + tl.where(key_valid, keys, 0)).to(tl.int64)

        k_t = tl.load(
            k_head_base + kv_tok[None, :] * stride_k_t + offs_d[:, None],
            mask=key_valid[None, :],
            other=0.0,
        )
        s = tl.dot(q, k_t) * qk_scale

        dist = local_tok[:, None] - keys[None, :]
        visible = (dist >= 0) & key_valid[None, :] & row_valid[:, None]
        if WINDOW > 0:
            visible &= dist < WINDOW
        s = tl.where(visible, s, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)

        v = tl.load(
            v_head_base + kv_tok[:, None] * stride_v_t + offs_d[None, :],
            mask=key_valid[:, None],
            other=0.0,
        )
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new

    for n in range(n_split, n_hi):
        keys = n * BLOCK_N + tl.arange(0, BLOCK_N)
        key_valid = keys < doc_len
        kv_tok = (doc_start + tl.where(key_valid, keys, 0)).to(tl.int64)

        k_t = tl.load(
            k_head_base + kv_tok[None, :] * stride_k_t + offs_d[:, None],
            mask=key_valid[None, :],
            other=0.0,
        )
        s = tl.dot(q, k_t) * qk_scale

        dist = local_tok[:, None] - keys[None, :]
        visible = (dist >= 0) & key_valid[None, :] & row_valid[:, None]
        if WINDOW > 0:
            visible &= dist < WINDOW
        in_extent = visible & (dist < E)
        dist_safe = tl.where(in_extent, dist, 0)
        bias = tl.load(bias_row_base[:, None] + dist_safe, mask=in_extent, other=0.0)
        s += bias.to(tl.float32) * _LOG2E
        s = tl.where(visible, s, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)

        v = tl.load(
            v_head_base + kv_tok[:, None] * stride_v_t + offs_d[None, :],
            mask=key_valid[:, None],
            other=0.0,
        )
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new

    empty = l_i == 0.0
    l_safe = tl.where(empty, 1.0, l_i)
    o = acc / l_safe[:, None]
    lse_nat = (m_i + tl.log2(l_safe)) * _LN2

    # Zero-value sink with logit s_sink scales the softmax output by sigmoid(lse - s_sink).
    sink = tl.load(Sink + q_token_safe * stride_sink_t + head_safe, mask=row_valid, other=0.0).to(tl.float32)
    o = (o * _sigmoid(lse_nat - sink)[:, None]).to(tl.bfloat16).to(tl.float32)

    cols = head_safe[:, None] * D + offs_d[None, :]
    gate = tl.load(Gate + q_token_safe[:, None] * stride_gate_t + cols, mask=row_valid[:, None], other=0.0).to(
        tl.float32
    )
    o = o * _sigmoid(gate)
    tl.store(Out + q_token_safe[:, None] * stride_out_t + cols, o.to(tl.bfloat16), mask=row_valid[:, None])


def build_attention_tiles(
    doc_starts: list[int],
    doc_lens: list[int],
    group: int,
    block_m: int,
    device: torch.device,
    q_slice_start: int = 0,
    q_slice_end: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build flat (doc_start, doc_len, first_tok) tile descriptors with zero wasted CTAs."""
    tokens_per_tile = block_m // group
    tile_doc_start, tile_doc_len, tile_first_tok = [], [], []
    if q_slice_end is not None:
        assert len(doc_starts) == 1
        d_start, d_len = doc_starts[0], doc_lens[0]
        for first in range(q_slice_start, q_slice_end, tokens_per_tile):
            tile_doc_start.append(d_start)
            tile_doc_len.append(d_len)
            tile_first_tok.append(first)
    else:
        for d_start, d_len in zip(doc_starts, doc_lens):
            for first in range(0, d_len, tokens_per_tile):
                tile_doc_start.append(d_start)
                tile_doc_len.append(d_len)
                tile_first_tok.append(first)
    return (
        torch.tensor(tile_doc_start, dtype=torch.int32, device=device),
        torch.tensor(tile_doc_len, dtype=torch.int32, device=device),
        torch.tensor(tile_first_tok, dtype=torch.int32, device=device),
    )


def rel_attention_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias: torch.Tensor,
    gate: torch.Tensor,
    sink: torch.Tensor,
    tiles: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    window: int,
    q_base: int = 0,
    block_m: int = 64,
    block_n: int = 64,
    num_warps: int = 4,
    num_stages: int = 2,
) -> torch.Tensor:
    """Run fused relative-bias + sink + gate attention over a packed varlen batch.

    Inputs:
      q: [Tq, H, D] BF16, k/v: [Tk, H_kv, D] BF16, bias: [Tq, H, E] BF16,
      gate: [Tq, H * D] BF16, sink: [Tq, H] BF16/FP32, tiles from build_attention_tiles.
      window: sliding window size (> 0) or 0 for full causal attention.
    Output: [Tq, H * D] BF16.
    """
    tq, num_heads, head_dim = q.shape
    num_kv_heads = k.shape[1]
    group = num_heads // num_kv_heads
    extent = bias.shape[2]
    out = q.new_empty((tq, num_heads * head_dim), dtype=torch.bfloat16)
    tile_doc_start, tile_doc_len, tile_first_tok = tiles
    num_tiles = tile_doc_start.shape[0]
    if num_tiles == 0:
        return out
    _rel_attn_varlen_kernel[(num_tiles, num_kv_heads)](
        q,
        k,
        v,
        bias,
        gate,
        sink,
        out,
        tile_doc_start,
        tile_doc_len,
        tile_first_tok,
        q_base,
        tq,
        head_dim**-0.5,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        v.stride(0),
        v.stride(1),
        bias.stride(0),
        bias.stride(1),
        gate.stride(0),
        sink.stride(0),
        out.stride(0),
        G=group,
        D=head_dim,
        E=extent,
        WINDOW=window,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out


# ----------------------------------------------------------------------------------------
# 4. Varlen causal depthwise short convolution (with per-document boundary masking)
# ----------------------------------------------------------------------------------------


@triton.jit
def _short_conv_varlen_kernel(
    X,
    W,
    Pos,
    Out,
    T,
    C: tl.constexpr,
    TAPS: tl.constexpr,
    INV_SCALE: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Causal TAPS-tap depthwise conv plus residual skip, divided by sqrt(TAPS + 1).

    Weight W is [C, TAPS] fp32 where W[:, TAPS - 1] multiplies lag 0 (current position)
    and W[:, TAPS - 1 - lag] multiplies lag positions earlier. Positions with Pos[t] < lag
    read zero so packed documents never bleed across boundaries.
    """
    ts = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    cs = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    t_valid = ts < T
    c_valid = cs < C
    pos = tl.load(Pos + ts, mask=t_valid, other=0)
    t_safe = tl.where(t_valid, ts, 0).to(tl.int64)
    c_safe = tl.where(c_valid, cs, 0).to(tl.int64)

    x0 = tl.load(X + t_safe[:, None] * C + c_safe[None, :], mask=t_valid[:, None] & c_valid[None, :], other=0.0).to(
        tl.float32
    )
    w0 = tl.load(W + c_safe * TAPS + (TAPS - 1), mask=c_valid, other=0.0).to(tl.float32)
    acc = x0 * w0[None, :]

    for lag in tl.static_range(1, TAPS):
        lag_valid = t_valid & (pos >= lag)
        t_prev = tl.where(lag_valid, ts - lag, 0).to(tl.int64)
        xp = tl.load(
            X + t_prev[:, None] * C + c_safe[None, :], mask=lag_valid[:, None] & c_valid[None, :], other=0.0
        ).to(tl.float32)
        wl = tl.load(W + c_safe * TAPS + (TAPS - 1 - lag), mask=c_valid, other=0.0).to(tl.float32)
        acc += xp * wl[None, :]

    out = (acc + x0) * INV_SCALE
    tl.store(
        Out + t_safe[:, None] * C + c_safe[None, :],
        out.to(tl.bfloat16),
        mask=t_valid[:, None] & c_valid[None, :],
    )


@triton.jit
def _short_conv_varlen_taps4_kernel(
    X,
    W,
    Pos,
    Out,
    T,
    stride_x_row,
    stride_out_row,
    C: tl.constexpr,
    INV_SCALE: tl.constexpr,
    CHUNK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Single-read register-shift streaming 4-tap varlen causal conv (100% coalesced, supports strided X)."""
    bt = tl.program_id(0)
    bc = tl.program_id(1)
    t0 = bt * CHUNK_T

    cs = bc * BLOCK_C + tl.arange(0, BLOCK_C)
    c_valid = cs < C
    c64 = tl.where(c_valid, cs, 0).to(tl.int64)
    sx = tl.zeros((), dtype=tl.int64) + stride_x_row
    so = tl.zeros((), dtype=tl.int64) + stride_out_row

    w3 = tl.load(W + c64 * 4 + 0, mask=c_valid, other=0.0).to(tl.float32)
    w2 = tl.load(W + c64 * 4 + 1, mask=c_valid, other=0.0).to(tl.float32)
    w1 = tl.load(W + c64 * 4 + 2, mask=c_valid, other=0.0).to(tl.float32)
    w0 = tl.load(W + c64 * 4 + 3, mask=c_valid, other=0.0).to(tl.float32)
    w0_res = 1.0 + w0

    # Preload 3 halo rows before t0 ONCE per CTA.
    m3_ok = (t0 >= 3) & c_valid
    m2_ok = (t0 >= 2) & c_valid
    m1_ok = (t0 >= 1) & c_valid
    t_m3 = tl.maximum(t0 - 3, 0).to(tl.int64)
    t_m2 = tl.maximum(t0 - 2, 0).to(tl.int64)
    t_m1 = tl.maximum(t0 - 1, 0).to(tl.int64)
    xm3 = tl.load(X + t_m3 * sx + c64, mask=m3_ok, other=0.0).to(tl.float32)
    xm2 = tl.load(X + t_m2 * sx + c64, mask=m2_ok, other=0.0).to(tl.float32)
    xm1 = tl.load(X + t_m1 * sx + c64, mask=m1_ok, other=0.0).to(tl.float32)

    x_ptr = X + t0.to(tl.int64) * sx + c64
    o_ptr = Out + t0.to(tl.int64) * so + c64
    for dt in range(0, CHUNK_T):
        t = t0 + dt
        if t < T:
            pos = tl.load(Pos + t)
            x0 = tl.load(x_ptr, mask=c_valid, other=0.0).to(tl.float32)
            acc = x0 * w0_res
            acc = tl.where((t >= 1) & (pos >= 1), acc + xm1 * w1, acc)
            acc = tl.where((t >= 2) & (pos >= 2), acc + xm2 * w2, acc)
            acc = tl.where((t >= 3) & (pos >= 3), acc + xm3 * w3, acc)
            tl.store(o_ptr, (acc * INV_SCALE).to(Out.dtype.element_ty), mask=c_valid)
            xm3 = xm2
            xm2 = xm1
            xm1 = x0
        x_ptr += sx
        o_ptr += so


def short_conv_varlen(x: torch.Tensor, weight_2d: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Apply causal depthwise short conv across packed documents: [T, C] -> [T, C] BF16.

    weight_2d is [C, taps] contiguous fp32 (weight.squeeze(1).contiguous()).
    Accepts strided 2D `x` when `x.stride(1) == 1` (zero-copy sliced views from fused QKVRSG!).
    """
    t, c = x.shape
    taps = weight_2d.shape[1]
    out = x.new_empty((t, c), dtype=torch.bfloat16)
    if t == 0:
        return out
    if taps == 4 and x.ndim == 2 and x.stride(1) == 1 and os.environ.get("INKLING_LEGACY_SCONV", "0") != "1":
        chunk_t = 64
        block_c = 128 if c >= 128 else max(16, triton.next_power_of_2(c))
        _short_conv_varlen_taps4_kernel[(triton.cdiv(t, chunk_t), triton.cdiv(c, block_c))](
            x,
            weight_2d,
            positions,
            out,
            t,
            x.stride(0),
            out.stride(0),
            C=c,
            INV_SCALE=1.0 / math.sqrt(5.0),
            CHUNK_T=chunk_t,
            BLOCK_C=block_c,
            num_warps=4,
        )
        return out
    xc = x.contiguous()
    block_t, block_c = 32, 64
    _short_conv_varlen_kernel[(triton.cdiv(t, block_t), triton.cdiv(c, block_c))](
        xc,
        weight_2d,
        positions,
        out,
        t,
        C=c,
        TAPS=taps,
        INV_SCALE=1.0 / math.sqrt(taps + 1),
        BLOCK_T=block_t,
        BLOCK_C=block_c,
        num_warps=4,
    )
    return out


# ----------------------------------------------------------------------------------------
# 5. Fused RMSNorm, varlen dynamic convolution, and zero-temp depth_mix
# ----------------------------------------------------------------------------------------


@triton.jit
def _rms_norm_bf16_kernel(
    X,
    W,
    Out,
    stride_x,
    stride_out,
    eps,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Single-pass FP32 RMSNorm * weight -> BF16, looping over H in BLOCK_H chunks."""
    t = tl.program_id(0).to(tl.int64)
    x_row = X + t * stride_x
    out_row = Out + t * stride_out
    sum_sq = 0.0
    for h0 in range(0, H, BLOCK_H):
        hs = h0 + tl.arange(0, BLOCK_H)
        mask = hs < H
        v = tl.load(x_row + hs, mask=mask, other=0.0).to(tl.float32)
        sum_sq += tl.sum(v * v, axis=0)
    inv_rms = tl.rsqrt(sum_sq / H + eps)
    for h0 in range(0, H, BLOCK_H):
        hs = h0 + tl.arange(0, BLOCK_H)
        mask = hs < H
        v = tl.load(x_row + hs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W + hs, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_row + hs, (v * inv_rms * w).to(tl.bfloat16), mask=mask)


@triton.jit
def _rms_norm_bf16_small_h_kernel(
    X,
    W,
    Out,
    T,
    stride_x,
    stride_out,
    eps,
    H: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Single-pass multi-row FP32 RMSNorm * weight -> BF16 for small H <= 256 (e.g. V-head norm H=128)."""
    rows = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    hs = tl.arange(0, BLOCK_H)
    r_mask = rows < T
    h_mask = hs < H
    mask = r_mask[:, None] & h_mask[None, :]
    v = tl.load(X + rows[:, None] * stride_x + hs[None, :], mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W + hs, mask=h_mask, other=0.0).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(v * v, axis=1) / H + eps)
    tl.store(Out + rows[:, None] * stride_out + hs[None, :], (v * inv_rms[:, None] * w[None, :]).to(tl.bfloat16), mask=mask)


def rms_norm_bf16_fused(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Single-pass fused weighted RMSNorm: [T, H] (bf16 or fp32) -> [T, H] BF16."""
    t, h = x.shape
    out = x.new_empty((t, h), dtype=torch.bfloat16)
    if t == 0:
        return out
    if h <= 256:
        block_h = max(16, triton.next_power_of_2(h))
        block_m = 16 if block_h <= 64 else (8 if block_h <= 128 else 4)
        _rms_norm_bf16_small_h_kernel[(triton.cdiv(t, block_m),)](
            x,
            weight,
            out,
            t,
            x.stride(0),
            out.stride(0),
            eps,
            H=h,
            BLOCK_M=block_m,
            BLOCK_H=block_h,
            num_warps=4,
        )
        return out
    _rms_norm_bf16_kernel[(t,)](
        x,
        weight,
        out,
        x.stride(0),
        out.stride(0),
        eps,
        H=h,
        BLOCK_H=512,
        num_warps=4,
    )
    return out


@triton.jit
def _dynamic_conv_varlen_kernel(
    X,
    PerTok,
    StaticW,
    Pos,
    Out,
    T,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    TAPS: tl.constexpr,
    INV_SCALE: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """Fused varlen causal dynamic conv for full-attention layers, zero intermediate buffers."""
    ts = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    head = tl.program_id(1)
    t_valid = ts < T
    pos = tl.load(Pos + ts, mask=t_valid, other=0)
    ds = tl.arange(0, D)
    c_off = (head * D + ds).to(tl.int64)
    t_safe = tl.where(t_valid, ts, 0).to(tl.int64)
    stride_t = HEADS * D

    x0 = tl.load(X + t_safe[:, None] * stride_t + c_off[None, :], mask=t_valid[:, None], other=0.0).to(tl.float32)
    s0 = tl.load(StaticW + (head * D + ds) * TAPS + 0).to(tl.float32)
    p0 = tl.load(PerTok + (t_safe * HEADS + head) * TAPS + 0, mask=t_valid, other=0.0).to(tl.float32)
    acc = x0 * (s0[None, :] + p0[:, None])

    for lag in tl.static_range(1, TAPS):
        lag_valid = t_valid & (pos >= lag)
        t_prev = tl.where(lag_valid, ts - lag, 0).to(tl.int64)
        xp = tl.load(X + t_prev[:, None] * stride_t + c_off[None, :], mask=lag_valid[:, None], other=0.0).to(tl.float32)
        sl = tl.load(StaticW + (head * D + ds) * TAPS + lag).to(tl.float32)
        pl = tl.load(PerTok + (t_safe * HEADS + head) * TAPS + lag, mask=t_valid, other=0.0).to(tl.float32)
        acc += xp * (sl[None, :] + pl[:, None])

    out = (acc + x0) * INV_SCALE
    tl.store(Out + t_safe[:, None] * stride_t + c_off[None, :], out.to(tl.bfloat16), mask=t_valid[:, None])


def dynamic_conv_varlen_fused(
    x_bf16: torch.Tensor,
    per_token_fp32: torch.Tensor,
    static_w: torch.Tensor,
    positions: torch.Tensor,
) -> torch.Tensor:
    """Apply fused varlen causal dynamic conv: [T, H*D] BF16 -> [T, H*D] BF16.

    per_token_fp32: [T, HEADS, TAPS] contiguous fp32.
    static_w: [HEADS, D, TAPS] contiguous fp32.
    """
    t, c = x_bf16.shape
    heads, head_dim, taps = static_w.shape
    out = x_bf16.new_empty((t, c), dtype=torch.bfloat16)
    if t == 0:
        return out
    block_t = 32
    _dynamic_conv_varlen_kernel[(triton.cdiv(t, block_t), heads)](
        x_bf16,
        per_token_fp32,
        static_w,
        positions,
        out,
        t,
        HEADS=heads,
        D=head_dim,
        TAPS=taps,
        INV_SCALE=1.0 / math.sqrt(2 * taps + 1),
        BLOCK_T=block_t,
        num_warps=4,
    )
    return out


@triton.jit
def _depth_mix_scores_kernel(
    Blocks,
    Cur,
    Queries,
    InvRms,
    Scores,
    T,
    S_BLOCKS,
    stride_b_s,
    stride_b_t,
    stride_c_t,
    eps,
    scale,
    H: tl.constexpr,
    Q: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Compute inv_rms[s, t] and scores[q, t, s] for s in 0..S_BLOCKS (S_BLOCKS is Cur)."""
    t = tl.program_id(0).to(tl.int64)
    s = tl.program_id(1)
    is_cur = s == S_BLOCKS
    s_total = S_BLOCKS + 1

    sum_sq = 0.0
    d0 = 0.0
    d1 = 0.0
    d2 = 0.0
    d3 = 0.0
    for h0 in range(0, H, BLOCK_H):
        hs = h0 + tl.arange(0, BLOCK_H)
        mask = hs < H
        if is_cur:
            v = tl.load(Cur + t * stride_c_t + hs, mask=mask, other=0.0).to(tl.float32)
        else:
            v = tl.load(Blocks + s.to(tl.int64) * stride_b_s + t * stride_b_t + hs, mask=mask, other=0.0).to(tl.float32)
        sum_sq += tl.sum(v * v, axis=0)
        q0 = tl.load(Queries + 0 * H + hs, mask=mask, other=0.0).to(tl.float32)
        d0 += tl.sum(v * q0, axis=0)
        if Q >= 2:
            q1 = tl.load(Queries + 1 * H + hs, mask=mask, other=0.0).to(tl.float32)
            d1 += tl.sum(v * q1, axis=0)
        if Q >= 3:
            q2 = tl.load(Queries + 2 * H + hs, mask=mask, other=0.0).to(tl.float32)
            d2 += tl.sum(v * q2, axis=0)
        if Q >= 4:
            q3 = tl.load(Queries + 3 * H + hs, mask=mask, other=0.0).to(tl.float32)
            d3 += tl.sum(v * q3, axis=0)

    inv_rms = tl.rsqrt(sum_sq / H + eps)
    tl.store(InvRms + s.to(tl.int64) * T + t, inv_rms)
    factor = inv_rms * scale
    tl.store(Scores + (0 * T + t) * s_total + s, d0 * factor)
    if Q >= 2:
        tl.store(Scores + (1 * T + t) * s_total + s, d1 * factor)
    if Q >= 3:
        tl.store(Scores + (2 * T + t) * s_total + s, d2 * factor)
    if Q >= 4:
        tl.store(Scores + (3 * T + t) * s_total + s, d3 * factor)


@triton.jit
def _depth_mix_accum_kernel(
    Blocks,
    Cur,
    InvRms,
    Weights,
    Out,
    T,
    S_BLOCKS,
    stride_b_s,
    stride_b_t,
    stride_c_t,
    H: tl.constexpr,
    Q: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Fuse weighted normalized sum over all S_BLOCKS closed blocks + Cur into Out[Q, T, H]."""
    t = tl.program_id(0).to(tl.int64)
    hs = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = hs < H
    s_total = S_BLOCKS + 1

    acc0 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc3 = tl.zeros((BLOCK_H,), dtype=tl.float32)

    inv_ptr = InvRms + t
    block_ptr = Blocks + t * stride_b_t + hs
    for s in range(0, S_BLOCKS):
        inv_r = tl.load(inv_ptr)
        v = tl.load(block_ptr, mask=mask, other=0.0).to(tl.float32) * inv_r
        w0 = tl.load(Weights + (0 * T + t) * s_total + s)
        acc0 += w0 * v
        if Q >= 2:
            w1 = tl.load(Weights + (1 * T + t) * s_total + s)
            acc1 += w1 * v
        if Q >= 3:
            w2 = tl.load(Weights + (2 * T + t) * s_total + s)
            acc2 += w2 * v
        if Q >= 4:
            w3 = tl.load(Weights + (3 * T + t) * s_total + s)
            acc3 += w3 * v
        inv_ptr += T
        block_ptr += stride_b_s

    inv_c = tl.load(inv_ptr)
    vc = tl.load(Cur + t * stride_c_t + hs, mask=mask, other=0.0).to(tl.float32) * inv_c
    wc0 = tl.load(Weights + (0 * T + t) * s_total + S_BLOCKS)
    acc0 += wc0 * vc
    tl.store(Out + (0 * T + t) * H + hs, acc0, mask=mask)
    if Q >= 2:
        wc1 = tl.load(Weights + (1 * T + t) * s_total + S_BLOCKS)
        acc1 += wc1 * vc
        tl.store(Out + (1 * T + t) * H + hs, acc1, mask=mask)
    if Q >= 3:
        wc2 = tl.load(Weights + (2 * T + t) * s_total + S_BLOCKS)
        acc2 += wc2 * vc
        tl.store(Out + (2 * T + t) * H + hs, acc2, mask=mask)
    if Q >= 4:
        wc3 = tl.load(Weights + (3 * T + t) * s_total + S_BLOCKS)
        acc3 += wc3 * vc
        tl.store(Out + (3 * T + t) * H + hs, acc3, mask=mask)


def depth_mix_fused(
    queries: torch.Tensor,
    blocks_buf: torch.Tensor,
    num_blocks: int,
    cur: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Fused exact FP32 depth_mix over blocks_buf[:num_blocks] (BF16) and cur ([T, H] BF16/FP32).

    Input: queries [Q, H] fp32 (Q in 1..4), blocks_buf [cap, T, H] bf16, cur [T, H] bf16/fp32.
    Output: [Q, T, H] fp32.
    """
    q_count, hidden = queries.shape
    assert 1 <= q_count <= 4
    t = cur.shape[0]
    s_total = num_blocks + 1
    inv_rms = torch.empty((s_total, t), dtype=torch.float32, device=cur.device)
    scores = torch.empty((q_count, t, s_total), dtype=torch.float32, device=cur.device)
    _depth_mix_scores_kernel[(t, s_total)](
        blocks_buf,
        cur,
        queries.contiguous(),
        inv_rms,
        scores,
        t,
        num_blocks,
        blocks_buf.stride(0),
        blocks_buf.stride(1),
        cur.stride(0),
        eps,
        hidden**-0.5,
        H=hidden,
        Q=q_count,
        BLOCK_H=512,
        num_warps=4,
    )
    weights = torch.softmax(scores, dim=-1).contiguous()
    out = torch.empty((q_count, t, hidden), dtype=torch.float32, device=cur.device)
    block_h = 256
    _depth_mix_accum_kernel[(t, triton.cdiv(hidden, block_h))](
        blocks_buf,
        cur,
        inv_rms,
        weights,
        out,
        t,
        num_blocks,
        blocks_buf.stride(0),
        blocks_buf.stride(1),
        cur.stride(0),
        H=hidden,
        Q=q_count,
        BLOCK_H=block_h,
        num_warps=4,
    )
    return out


# ----------------------------------------------------------------------------------------
# 6. Fused 256-state Viterbi trellis search for cut/fit.py (bit-exact with Trellis.step)
# ----------------------------------------------------------------------------------------


@triton.jit
def _trellis_viterbi_block_kernel(
    Idx,
    Weight,
    ErrorOf,
    EndState,
    TopBuf,
    Windows,
    stride_idx_r,
    stride_w_r,
    stride_top_r,
    stride_top_c,
    stride_win_r,
    block_len,
    commit_len,
    INIT_FROM_END: tl.constexpr,
    STATES: tl.constexpr,
    STATE_BITS: tl.constexpr,
):
    """Run forward Viterbi + backward traceback for one row across [0, block_len) columns.

    Matches cut/trellis.py Trellis.step and cut/fit.py fit_group bit-for-bit, keeping the
    256-state cost vector entirely in registers for the whole block.
    """
    row = tl.program_id(0).to(tl.int64)
    states_ar = tl.arange(0, STATES)
    HALF: tl.constexpr = STATES // 2

    if INIT_FROM_END:
        start_s = tl.load(EndState + row)
        cost = tl.where(states_ar == start_s, 0.0, float("inf"))
    else:
        cost = tl.zeros((STATES,), dtype=tl.float32)

    idx_row = Idx + row * stride_idx_r
    w_row = Weight + row * stride_w_r
    top_row = TopBuf + row * stride_top_r

    for col in range(0, block_len):
        idx = tl.load(idx_row + col).to(tl.int64)
        w = tl.load(w_row + col).to(tl.float32)
        err_base = ErrorOf + idx * (2 * STATES)
        e0 = tl.load(err_base + states_ar).to(tl.float32) * w
        e1 = tl.load(err_base + STATES + states_ar).to(tl.float32) * w

        # c_lo = cost[0..HALF-1], c_hi = cost[HALF..STATES-1]
        c_lo, c_hi = tl.split(tl.reshape(cost, (2, HALF)).trans())
        e0_even, e0_odd = tl.split(tl.reshape(e0, (HALF, 2)))
        e1_even, e1_odd = tl.split(tl.reshape(e1, (HALF, 2)))

        t0_even = c_lo + e0_even
        t1_even = c_hi + e1_even
        t0_odd = c_lo + e0_odd
        t1_odd = c_hi + e1_odd

        new_even = tl.minimum(t0_even, t1_even)
        top_even = (t1_even < t0_even).to(tl.uint8)
        new_odd = tl.minimum(t0_odd, t1_odd)
        top_odd = (t1_odd < t0_odd).to(tl.uint8)

        cost = tl.interleave(new_even, new_odd)
        top = tl.interleave(top_even, top_odd)
        tl.store(top_row + col * stride_top_c + states_ar, top)

    state = tl.argmin(cost, axis=0).to(tl.int32)
    win_row = Windows + row * stride_win_r
    for rev in range(0, block_len):
        col = block_len - 1 - rev
        top_bit = tl.load(top_row + col * stride_top_c + state).to(tl.int32)
        if col == commit_len - 1:
            tl.store(EndState + row, state)
        if col < commit_len:
            tl.store(win_row + col, (state | (top_bit << STATE_BITS)).to(tl.int64))
        state = (state >> 1) | (top_bit << (STATE_BITS - 1))


def trellis_viterbi_block(
    idx: torch.Tensor,
    weight: torch.Tensor,
    error_of: torch.Tensor,
    end_state: torch.Tensor,
    top_buf: torch.Tensor,
    windows_out: torch.Tensor,
    commit_len: int,
    init_from_end: bool,
    state_bits: int = 8,
) -> None:
    """Fused Viterbi forward + traceback for one block of columns across all rows in `idx`."""
    rows, block_len = idx.shape
    states = 1 << state_bits
    assert error_of.shape[1] == 2 * states
    _trellis_viterbi_block_kernel[(rows,)](
        idx,
        weight,
        error_of,
        end_state,
        top_buf,
        windows_out,
        idx.stride(0),
        weight.stride(0),
        top_buf.stride(0),
        top_buf.stride(1),
        windows_out.stride(0),
        block_len,
        commit_len,
        INIT_FROM_END=init_from_end,
        STATES=states,
        STATE_BITS=state_bits,
        num_warps=4,
    )


@triton.jit
def _trellis_pick_choice_kernel(
    Rows,
    Windows,
    Table,
    Choice,
    total_elems,
    NUM_CHOICES: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    """Fused argmin_c |row - table[window, c]| purely in registers (eliminates [R, B, C] FP32 alloc!).

    Matches `(rows[..., None] - table[windows]).abs().argmin(-1)` bit-for-bit including strict `<`
    tie-breaking favoring the lowest choice index `0 .. NUM_CHOICES-1`.
    """
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_E + tl.arange(0, BLOCK_E)
    mask = offs < total_elems

    r_val = tl.load(Rows + offs, mask=mask, other=0.0).to(tl.float32)
    w_idx = tl.load(Windows + offs, mask=mask, other=0).to(tl.int64)
    t_base = Table + w_idx * NUM_CHOICES

    best_err = tl.abs(r_val - tl.load(t_base + 0, mask=mask, other=0.0).to(tl.float32))
    best_c = tl.zeros([BLOCK_E], dtype=tl.int32)
    for j in tl.static_range(1, NUM_CHOICES):
        t_val = tl.load(t_base + j, mask=mask, other=0.0).to(tl.float32)
        err = tl.abs(r_val - t_val)
        better = err < best_err
        best_c = tl.where(better, j, best_c)
        best_err = tl.where(better, err, best_err)

    tl.store(Choice + offs, best_c.to(tl.int64), mask=mask)


def trellis_pick_choice(
    rows: torch.Tensor,
    windows: torch.Tensor,
    table: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused zero-allocation choice selection matching `(rows[..., None] - table[windows]).abs().argmin(-1)`."""
    rc = rows.contiguous()
    wc = windows.contiguous()
    tc = table.contiguous()
    num_choices = int(tc.shape[1])
    choice = out if (out is not None and out.is_contiguous()) else torch.empty_like(wc, dtype=torch.int64)
    total = int(rc.numel())
    if total == 0:
        return choice
    use_triton = rc.is_cuda or (
        os.environ.get("TRITON_INTERPRET", "0") == "1"
        and type(_trellis_pick_choice_kernel).__name__ == "InterpretedFunction"
    )
    if use_triton:
        block_e = 1024
        _trellis_pick_choice_kernel[(triton.cdiv(total, block_e),)](
            rc, wc, tc, choice, total, NUM_CHOICES=num_choices, BLOCK_E=block_e, num_warps=4
        )
        if out is not None and choice is not out:
            out.copy_(choice)
            return out
        return choice
    res = (rc[..., None] - tc[wc]).abs().argmin(-1)
    if out is not None:
        out.copy_(res)
        return out
    return res


# ----------------------------------------------------------------------------------------
# 7. Fused upper-triangular grouped SYRK for streaming MoE Hessian accumulation
# ----------------------------------------------------------------------------------------

# Maximum temporary FP32 pre-scaled row-chunk buffer (~1.28 GiB: 1 chunk for <=16K micro-batches,
# automatically chunked for 32K+ single-doc micro-batches with zero host syncs).
_SYRK_MAX_SCRATCH_BYTES = 1280 * 1024 * 1024


def _device_max_smem_bytes(device: torch.device) -> int:
    if device.type == "cuda" and not _is_rocm():
        props = torch.cuda.get_device_properties(device)
        return int(getattr(props, "shared_memory_per_block_optin", 65536))
    return 65536


def _default_grouped_syrk_cfg(
    device: torch.device,
    d: int,
    num_experts: int,
) -> tuple[int, int, int, int]:
    """Return (BLOCK_D, BLOCK_K, num_warps, num_stages) bounded by device opt-in shared memory."""
    del num_experts
    if os.environ.get("TRITON_INTERPRET") == "1":
        bd = min(32, max(16, triton.next_power_of_2(d)))
        return bd, 16, 4, 1
    if d < 64:
        return max(16, triton.next_power_of_2(d)), 32, 4, 2
    if _is_rocm():
        return 64, 32, 4, 2
    if d >= 1024 and d % 128 == 0:
        ns = 3 if _device_max_smem_bytes(device) >= 100_000 else 2
        return 128, 32, 8, ns
    return 64, 32, 4, 3


@triton.jit
def _gather_scale_rna_kernel(
    X,
    Scale,
    Perm,
    Out,
    row0,
    chunk_rows,
    stride_x,
    stride_out,
    D: tl.constexpr,
    TOPK: tl.constexpr,
    GATHER: tl.constexpr,
    ROUND_TF32: tl.constexpr,
    D_ALIGNED: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Gather (optional), scale in FP32, and apply exact RNA TF32 rounding into a contiguous chunk.

    Matches cuBLAS TF32 `cvt.rna.tf32.f32` operand rounding (preserving Inf/NaN) while eliminating
    scattered per-tile gathers inside the upper-triangle SYRK K-loop.
    """
    r_local = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    c = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    r_mask = r_local < chunk_rows
    rows = (tl.zeros((), dtype=tl.int64) + row0) + r_local.to(tl.int64)
    rows_safe = tl.where(r_mask, rows, 0)
    if D_ALIGNED:
        c_safe = c.to(tl.int64)
        mask2d = r_mask[:, None]
    else:
        c_mask = c < D
        c_safe = tl.where(c_mask, c, 0).to(tl.int64)
        mask2d = r_mask[:, None] & c_mask[None, :]

    w = tl.load(Scale + rows_safe, mask=r_mask, other=0.0).to(tl.float32)
    if GATHER:
        src = tl.load(Perm + rows_safe, mask=r_mask, other=0).to(tl.int64) // TOPK
    else:
        src = rows_safe
    sx = tl.zeros((), dtype=tl.int64) + stride_x
    so = tl.zeros((), dtype=tl.int64) + stride_out
    v = tl.load(X + src[:, None] * sx + c_safe[None, :], mask=mask2d, other=0.0).to(tl.float32)
    v = v * w[:, None]
    if ROUND_TF32:
        u = v.to(tl.uint32, bitcast=True)
        is_special = (u & 0x7F800000) == 0x7F800000
        u_rna = tl.where(is_special, u, (u + 0x1000) & 0xFFFFE000)
        v = u_rna.to(tl.float32, bitcast=True)
    tl.store(Out + r_local.to(tl.int64)[:, None] * so + c_safe[None, :], v, mask=mask2d)


@triton.jit
def _grouped_syrk_triu_kernel(
    Xs,
    Offsets,
    Out,
    row0,
    row1,
    stride_x,
    stride_out,
    D: tl.constexpr,
    N_TILES: tl.constexpr,
    ACCUMULATE: tl.constexpr,
    D_ALIGNED: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Compute per-expert Gram upper triangle over pre-scaled contiguous row chunk [row0, row1).

    Each program owns one unique (upper-triangle tile, expert) pair, achieving full 128-bit
    vectorized cp.async loads when D_ALIGNED, zero atomics, and exact torch.triu_indices(D, D) order.
    """
    t_idx = tl.program_id(0)
    expert = tl.program_id(1)

    r0 = tl.zeros((), dtype=tl.int64) + row0
    r1 = tl.zeros((), dtype=tl.int64) + row1
    start = tl.maximum(tl.load(Offsets + expert).to(tl.int64), r0)
    end = tl.minimum(tl.load(Offsets + expert + 1).to(tl.int64), r1)
    m_e = tl.maximum(end - start, 0).to(tl.int32)
    if ACCUMULATE:
        if m_e <= 0:
            return

    # Exact integer bijection from 1D upper-triangle tile index t_idx in [0, N_TILES*(N_TILES+1)//2)
    # to (ti, tj) with 0 <= ti <= tj < N_TILES (zero floating-point sqrt).
    if N_TILES % 2 == 0:
        p = t_idx // (N_TILES + 1)
        q = t_idx % (N_TILES + 1)
        upper = q < (N_TILES - p)
        ti = tl.where(upper, p, N_TILES - 1 - p)
        tj = tl.where(upper, p + q, q - 1)
    else:
        p = t_idx // N_TILES
        q = t_idx % N_TILES
        upper = q < (N_TILES - p)
        ti = tl.where(upper, p, N_TILES - p)
        tj = tl.where(upper, p + q, q)

    ci = ti * BLOCK_D + tl.arange(0, BLOCK_D)
    cj = tj * BLOCK_D + tl.arange(0, BLOCK_D)
    if D_ALIGNED:
        ci_safe = ci.to(tl.int64)
        cj_safe = cj.to(tl.int64)
    else:
        ci_mask = ci < D
        cj_mask = cj < D
        ci_safe = tl.where(ci_mask, ci, 0).to(tl.int64)
        cj_safe = tl.where(cj_mask, cj, 0).to(tl.int64)

    sx = tl.zeros((), dtype=tl.int64) + stride_x
    ks = tl.arange(0, BLOCK_K).to(tl.int64)
    local_start = start - r0
    acc = tl.zeros((BLOCK_D, BLOCK_D), dtype=tl.float32)

    if ti == tj:
        a_ptrs = Xs + (local_start + ks[None, :]) * sx + ci_safe[:, None]
        for k0 in range(0, m_e, BLOCK_K):
            k_mask = (k0 + ks) < m_e
            if D_ALIGNED:
                a_t = tl.load(a_ptrs, mask=k_mask[None, :], other=0.0)
            else:
                a_t = tl.load(a_ptrs, mask=ci_mask[:, None] & k_mask[None, :], other=0.0)
            acc = tl.dot(a_t, tl.trans(a_t), acc, input_precision=INPUT_PRECISION)
            a_ptrs += BLOCK_K * sx
        acc = 0.5 * (acc + tl.trans(acc))
    else:
        a_ptrs = Xs + (local_start + ks[None, :]) * sx + ci_safe[:, None]
        b_ptrs = Xs + (local_start + ks[:, None]) * sx + cj_safe[None, :]
        for k0 in range(0, m_e, BLOCK_K):
            k_mask = (k0 + ks) < m_e
            if D_ALIGNED:
                a_t = tl.load(a_ptrs, mask=k_mask[None, :], other=0.0)
                b = tl.load(b_ptrs, mask=k_mask[:, None], other=0.0)
            else:
                a_t = tl.load(a_ptrs, mask=ci_mask[:, None] & k_mask[None, :], other=0.0)
                b = tl.load(b_ptrs, mask=k_mask[:, None] & cj_mask[None, :], other=0.0)
            acc = tl.dot(a_t, b, acc, input_precision=INPUT_PRECISION)
            a_ptrs += BLOCK_K * sx
            b_ptrs += BLOCK_K * sx

    # Row-major packed upper-triangle offset matching torch.triu_indices(D, D):
    # idx(r, c) = r * (2*D - 1 - r) // 2 + c  for 0 <= r <= c < D.
    d64 = tl.zeros((), dtype=tl.int64) + D
    row_base = (ci_safe * (2 * d64 - 1 - ci_safe)) // 2
    if D_ALIGNED:
        triu_mask = ci[:, None] <= cj[None, :]
    else:
        triu_mask = (ci[:, None] <= cj[None, :]) & ci_mask[:, None] & cj_mask[None, :]
    out_idx = tl.where(triu_mask, row_base[:, None] + cj_safe[None, :], 0)
    out_ptrs = Out + expert.to(tl.int64) * (tl.zeros((), dtype=tl.int64) + stride_out) + out_idx
    if ACCUMULATE:
        acc = acc + tl.load(out_ptrs, mask=triu_mask, other=0.0)
    tl.store(out_ptrs, acc, mask=triu_mask)


def grouped_syrk_triu(
    x: torch.Tensor,
    scale: torch.Tensor,
    perm: torch.Tensor,
    offsets: torch.Tensor,
    topk: int,
    gather: bool,
    out: torch.Tensor | None = None,
    accumulate: bool = False,
    allow_tf32: bool = True,
    block_d: int | None = None,
    block_k: int | None = None,
    num_warps: int | None = None,
    num_stages: int | None = None,
    validate_indices: bool = False,
    max_scratch_bytes: int = _SYRK_MAX_SCRATCH_BYTES,
) -> torch.Tensor:
    """Accumulate per-expert weighted Gram upper triangles into `[E, D*(D+1)//2]` FP32.

    Computes for each expert `e` with sorted rows `[offsets[e], offsets[e + 1])`:
      - `gather=True`:  `X_e[k] = x[perm[s + k] // topk].float() * scale[s + k]`
      - `gather=False`: `X_e[k] = x[s + k].float() * scale[s + k]`
      `out[e] (+)= triu(0.5 * (X_e.T @ X_e + (X_e.T @ X_e).T))` in `torch.triu_indices(D, D)` order.

    Applies explicit RNA TF32 rounding matching cuBLAS `cvt.rna.tf32.f32` when `allow_tf32=True`,
    uses zero host syncs (`offsets` stays on GPU), and caps temporary scratch to `max_scratch_bytes`.
    Pass `validate_indices=True` in diagnostics/tests to validate offset monotonicity and row bounds.
    """
    _valid_float = (torch.float16, torch.bfloat16, torch.float32)
    _valid_idx = (torch.int32, torch.int64)
    if x.ndim != 2 or x.dtype not in _valid_float:
        raise ValueError(f"grouped_syrk_triu expects 2D fp16/bf16/fp32 x, got {x.dtype} shape={tuple(x.shape)}")
    if scale.ndim != 1 or scale.dtype not in _valid_float or scale.device != x.device:
        raise ValueError(
            f"grouped_syrk_triu expects 1D fp16/bf16/fp32 scale on {x.device}, "
            f"got {scale.dtype} shape={tuple(scale.shape)} on {scale.device}"
        )
    if offsets.ndim != 1 or offsets.shape[0] < 1 or offsets.dtype not in _valid_idx or offsets.device != x.device:
        raise ValueError(
            f"grouped_syrk_triu expects 1D int32/int64 offsets[E+1] on {x.device}, "
            f"got {offsets.dtype} shape={tuple(offsets.shape)} on {offsets.device}"
        )
    if scale.numel() >= (1 << 31):
        raise ValueError(f"grouped_syrk_triu scale length {scale.numel()} exceeds int32 loop bound")
    if gather:
        if topk <= 0:
            raise ValueError(f"grouped_syrk_triu requires topk > 0 when gather=True, got {topk}")
        if perm.ndim != 1 or perm.shape[0] != scale.shape[0] or perm.dtype not in _valid_idx or perm.device != x.device:
            raise ValueError(
                f"grouped_syrk_triu perm must be 1D int32/int64 matching scale {tuple(scale.shape)} on {x.device}, "
                f"got {perm.dtype} {tuple(perm.shape)} on {perm.device}"
            )
    elif x.shape[0] != scale.shape[0]:
        raise ValueError(
            f"grouped_syrk_triu x rows {x.shape[0]} must match scale length {scale.shape[0]} when gather=False"
        )

    num_experts = offsets.shape[0] - 1
    if num_experts > 65535:
        raise ValueError(f"grouped_syrk_triu num_experts={num_experts} exceeds CUDA grid.y limit 65535")
    d = x.shape[1]
    triu_len = d * (d + 1) // 2
    if out is None:
        out = torch.zeros((num_experts, triu_len), dtype=torch.float32, device=x.device)
        accumulate = False
    else:
        if (
            out.ndim != 2
            or out.shape != (num_experts, triu_len)
            or out.dtype != torch.float32
            or not out.is_contiguous()
            or out.device != x.device
        ):
            raise ValueError(
                f"grouped_syrk_triu out must be contiguous float32 {(num_experts, triu_len)} on {x.device}, "
                f"got {out.dtype} {tuple(out.shape)} contiguous={out.is_contiguous()} on {out.device}"
            )

    if num_experts == 0 or d == 0:
        return out
    if scale.numel() == 0:
        if not accumulate:
            out.zero_()
        return out
    if x.shape[0] == 0:
        raise ValueError("grouped_syrk_triu received empty x with non-empty scale")

    if validate_indices:
        off_v = offsets.to(torch.int64)
        if int(off_v[0].item()) != 0 or int(off_v[-1].item()) != scale.numel():
            raise ValueError(
                f"grouped_syrk_triu invalid offsets endpoints: start={int(off_v[0].item())}, "
                f"end={int(off_v[-1].item())}, expected scale_len={scale.numel()}"
            )
        if bool((off_v[1:] < off_v[:-1]).any().item()):
            raise ValueError("grouped_syrk_triu offsets must be non-decreasing")
        if gather:
            src_v = perm.to(torch.int64) // topk
            if bool(((src_v < 0) | (src_v >= x.shape[0])).any().item()):
                raise ValueError(f"grouped_syrk_triu gathered row index out of bounds [0, {x.shape[0]})")

    if x.stride(1) != 1:
        x = x.contiguous()
    scale_c = scale.contiguous()
    offsets_c = offsets.contiguous()
    perm_c = perm.contiguous() if gather else offsets_c

    use_triton = x.is_cuda or (
        os.environ.get("TRITON_INTERPRET") == "1"
        and type(_grouped_syrk_triu_kernel).__name__ == "InterpretedFunction"
        and type(_gather_scale_rna_kernel).__name__ == "InterpretedFunction"
    )
    if not use_triton:
        off_cpu = offsets_c.tolist()
        triu_r, triu_c = torch.triu_indices(d, d, device=x.device)
        for e in range(num_experts):
            s, end = off_cpu[e], off_cpu[e + 1]
            if s >= end:
                if not accumulate:
                    out[e].zero_()
                continue
            if gather:
                src = perm_c[s:end].long() // topk
                xs = x[src].float() * scale_c[s:end, None].float()
            else:
                xs = x[s:end].float() * scale_c[s:end, None].float()
            gram = xs.T @ xs
            gram = 0.5 * (gram + gram.T)
            triu_vals = gram[triu_r, triu_c]
            if accumulate:
                out[e].add_(triu_vals)
            else:
                out[e].copy_(triu_vals)
        return out

    def_bd, def_bk, def_nw, def_ns = _default_grouped_syrk_cfg(x.device, d, num_experts)
    bd = def_bd if block_d is None else int(block_d)
    bk = def_bk if block_k is None else int(block_k)
    nw = def_nw if num_warps is None else int(num_warps)
    ns = def_ns if num_stages is None else int(num_stages)
    if bd not in (16, 32, 64, 128):
        raise ValueError(f"grouped_syrk_triu block_d must be in (16, 32, 64, 128), got {bd}")
    if bk not in (16, 32, 64):
        raise ValueError(f"grouped_syrk_triu block_k must be in (16, 32, 64), got {bk}")
    if nw not in (1, 2, 4, 8):
        raise ValueError(f"grouped_syrk_triu num_warps must be in (1, 2, 4, 8), got {nw}")
    if ns not in (1, 2, 3, 4):
        raise ValueError(f"grouped_syrk_triu num_stages must be in (1, 2, 3, 4), got {ns}")
    max_smem = _device_max_smem_bytes(x.device)
    est_smem = 2 * bd * bk * 4 * ns
    if est_smem > max_smem:
        raise ValueError(
            f"grouped_syrk_triu tile config (bd={bd}, bk={bk}, ns={ns}) exceeds device smem budget ({est_smem} B > {max_smem} B)"
        )

    n_tiles = triton.cdiv(d, bd)
    num_triu_tiles = n_tiles * (n_tiles + 1) // 2
    can_tf32 = allow_tf32 and (not _is_rocm()) and (
        (not x.is_cuda) or (torch.cuda.get_device_capability(x.device)[0] >= 8)
    )
    input_precision = "tf32" if can_tf32 else "ieee"

    m_total = scale_c.shape[0]
    if max_scratch_bytes <= 0:
        raise ValueError(f"grouped_syrk_triu max_scratch_bytes must be > 0, got {max_scratch_bytes}")
    m_chunk = max(1, max_scratch_bytes // max(d * 4, 1))
    g_block_r = 32
    g_block_d = 128 if d >= 128 else max(16, triton.next_power_of_2(d))

    first = True
    for r0 in range(0, m_total, m_chunk):
        r1 = min(r0 + m_chunk, m_total)
        cr = r1 - r0
        xs_chunk = torch.empty((cr, d), dtype=torch.float32, device=x.device)
        _gather_scale_rna_kernel[(triton.cdiv(cr, g_block_r), triton.cdiv(d, g_block_d))](
            x,
            scale_c,
            perm_c,
            xs_chunk,
            r0,
            cr,
            x.stride(0),
            xs_chunk.stride(0),
            D=d,
            TOPK=topk if gather else 1,
            GATHER=gather,
            ROUND_TF32=can_tf32,
            D_ALIGNED=(d % g_block_d == 0),
            BLOCK_R=g_block_r,
            BLOCK_D=g_block_d,
            num_warps=4,
        )
        _grouped_syrk_triu_kernel[(num_triu_tiles, num_experts)](
            xs_chunk,
            offsets_c,
            out,
            r0,
            r1,
            xs_chunk.stride(0),
            out.stride(0),
            D=d,
            N_TILES=n_tiles,
            ACCUMULATE=(accumulate or not first),
            D_ALIGNED=(d % bd == 0),
            INPUT_PRECISION=input_precision,
            BLOCK_D=bd,
            BLOCK_K=bk,
            num_warps=nw,
            num_stages=ns,
        )
        del xs_chunk
        first = False
    return out
