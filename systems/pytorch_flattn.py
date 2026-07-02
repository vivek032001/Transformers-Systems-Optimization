import math
import torch

@torch.compile
def backwardp(Q, K, V, O, dO, L):
    scale = 1.0 / math.sqrt(Q.size(-1))
    D = (O * dO).sum(dim = -1, keepdim = True)
    S = (Q @ K.transpose(-2, -1)) * scale
    P = torch.exp(S - L.unsqueeze(-1).to(S.dtype))
    dV = P.transpose(-2, -1) @ dO
    dP = dO @ V.transpose(-2, -1)
    dS = P * (dP - D)
    dQ = (dS @ K) * scale
    dK = (dS.transpose(-2, -1) @ Q) * scale

    return dQ, dK, dV

class flashattnpytorch(torch.autograd.Function):

    @staticmethod
    def forward(ctx, q, k, v, is_causal = False):
        batch, seqq, det = q.shape
        shko, seqk, shkt = k.shape
        scale = 1.0 / math.sqrt(det)
        br = 16
        bc = 16
        o = torch.zeros_like(q)
        m = torch.full((batch, seqq), float("-inf"), device = q.device, dtype = q.dtype)
        l = torch.zeros(batch, seqq, device = q.device, dtype = q.dtype)

        for i in range(0, seqq, br):
            iend = i + br
            qblock = q[:, i:iend, :]
            oblock = o[:, i:iend, :]
            mblock = m[:, i:iend]
            lblock = l[:, i:iend]

            for j in range(0, seqk, bc):
                jend = j + bc
                kblock = k[:, j:jend, :]
                vblock = v[:, j:jend, :]

                sblock = torch.bmm(qblock, kblock.transpose(-2, -1)) * scale

                mnew = torch.max(mblock, sblock.max(dim = -1).values)
                expold = torch.exp(mblock - mnew)
                pblock = torch.exp(sblock - mnew.unsqueeze(-1))
                lnew = expold * lblock + pblock.sum(dim = -1)
                oblock = expold.unsqueeze(-1) * oblock + torch.bmm(pblock, vblock)

                mblock = mnew
                lblock = lnew
            o[:, i:iend, :] = oblock / lblock.unsqueeze(-1)
            m[:, i:iend] = mblock
            l[:, i:iend] = lblock

        L = m + torch.log(l)

        ctx.save_for_backward(L, q, k, v, o)
        return o

    @staticmethod
    def backward(ctx, do):
        L, q, k, v, o = ctx.saved_tensors
        dq, dk, dv = backwardp(q, k, v, o, do, L)
        return dq, dk, dv, None