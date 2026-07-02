import math

import torch
import triton
import triton.language as tl


@torch.compile
def backwardp(q, k, v, o, do, L, iscausal):
    scale = 1.0 / math.sqrt(q.size(-1))
    d = (o * do).sum(dim = -1, keepdim = True)
    s = (q @ k.transpose(-2, -1)) * scale
    if iscausal:
        mask = torch.ones(s.shape[-2:], device = s.device, dtype = torch.bool).tril()
        s = torch.where(mask, s, float("-1e6"))
    P = torch.exp(s - L.unsqueeze(-1).to(s.dtype))
    dv = P.transpose(-2, -1) @ do
    dp = do @ v.transpose(-2, -1)
    ds = P * (dp - d)
    dq = (ds @ k) * scale
    dk = (ds.transpose(-2, -1) @ q) * scale

    return dq, dk, dv


@triton.jit
def flash_fwd_kernel(
    Q_ptr, K_ptr, V_ptr,
    O_ptr, L_ptr,
    stride_qb, stride_qq, stride_qd,
    stride_kb, stride_kk, stride_kd,
    stride_vb, stride_vk, stride_vd,
    stride_ob, stride_oq, stride_od,
    stride_lb, stride_lq,
    N_QUERIES, N_KEYS,
    scale,
    D: tl.constexpr,
    Q_TILE_SIZE: tl.constexpr,
    K_TILE_SIZE: tl.constexpr,
    iscausal: tl.constexpr,
):
    query_tile_index = tl.program_id(0)
    batch_index = tl.program_id(1)

    Q_block_ptr = tl.make_block_ptr(
        Q_ptr + batch_index * stride_qb,
        shape=(N_QUERIES, D),
        strides=(stride_qq, stride_qd),
        offsets=(query_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )
    K_block_ptr = tl.make_block_ptr(
        K_ptr + batch_index * stride_kb,
        shape=(N_KEYS, D),
        strides=(stride_kk, stride_kd),
        offsets=(0, 0),
        block_shape=(K_TILE_SIZE, D),
        order=(1, 0),
    )
    V_block_ptr = tl.make_block_ptr(
        V_ptr + batch_index * stride_vb,
        shape=(N_KEYS, D),
        strides=(stride_vk, stride_vd),
        offsets=(0, 0),
        block_shape=(K_TILE_SIZE, D),
        order=(1, 0),
    )
    O_block_ptr = tl.make_block_ptr(
        O_ptr + batch_index * stride_ob,
        shape=(N_QUERIES, D),
        strides=(stride_oq, stride_od),
        offsets=(query_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )
    L_block_ptr = tl.make_block_ptr(
        L_ptr + batch_index * stride_lb,
        shape=(N_QUERIES,),
        strides=(stride_lq,),
        offsets=(query_tile_index * Q_TILE_SIZE,),
        block_shape=(Q_TILE_SIZE,),
        order=(0,),
    )
    Q_tile = tl.load(Q_block_ptr)
    O_acc = tl.zeros((Q_TILE_SIZE, D), dtype=tl.float32)
    l_i = tl.zeros((Q_TILE_SIZE,), dtype = tl.float32)
    m_i = tl.full((Q_TILE_SIZE,), float("-inf"), dtype = tl.float32)

    q_offsets = query_tile_index * Q_TILE_SIZE + tl.arange(0, Q_TILE_SIZE)
    Tk = tl.cdiv(N_KEYS, K_TILE_SIZE)
    for j in range(Tk):
        K_tile = tl.load(K_block_ptr)
        V_tile = tl.load(V_block_ptr)
        S = tl.dot(Q_tile, tl.trans(K_tile)) * scale

        if iscausal:
            k_offsets = j * K_TILE_SIZE + tl.arange(0, K_TILE_SIZE)
            mask = q_offsets[:, None] >= k_offsets[None, :]
            S = S + tl.where(mask, 0.0, -1e6)
        mnew = tl.maximum(m_i, tl.max(S, axis=-1))
        P = tl.exp(S - mnew[:, None])
        alpha = tl.exp(m_i - mnew)
        l_i = alpha * l_i + tl.sum(P, axis=-1)
        O_acc = O_acc * alpha[:, None]
        O_acc = tl.dot(P.to(V_tile.dtype), V_tile, acc=O_acc)
        m_i = mnew
        K_block_ptr = tl.advance(K_block_ptr, (K_TILE_SIZE, 0))
        V_block_ptr = tl.advance(V_block_ptr, (K_TILE_SIZE, 0))

    O_acc = O_acc / l_i[:, None]
    L_i = m_i + tl.log(l_i)

    tl.store(O_block_ptr, O_acc.to(O_block_ptr.type.element_ty))
    tl.store(L_block_ptr, L_i)


class tritonflashattn(torch.autograd.Function):

    @staticmethod
    def forward(ctx, q, k, v, iscausal = False):
        batch, seqq, det = q.shape
        shko, seqk, shkt = k.shape
        scale = 1.0 / math.sqrt(det)
        br = 16
        bc = 16
        o = torch.empty_like(q)
        L = torch.empty(batch, seqq, device = q.device, dtype = torch.float32)
        tq = triton.cdiv(seqq, br)
        grid = (tq, batch)

        flash_fwd_kernel[grid](
            q, k, v,
            o, L,
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            o.stride(0), o.stride(1), o.stride(2),
            L.stride(0), L.stride(1),
            seqq, seqk,
            scale,
            D = det,
            Q_TILE_SIZE = br,
            K_TILE_SIZE = bc,
            iscausal = iscausal,
        )
        ctx.save_for_backward(L, q, k, v, o)
        ctx.iscausal = iscausal
        return o

    @staticmethod
    def backward(ctx, do):
        L, q, k, v, o = ctx.saved_tensors
        dq, dk, dv = backwardp(q, k, v, o, do, L, ctx.iscausal)
        return dq, dk, dv, None