import torch
import triton

from basics.model import scaled_dot_product_attention
from systems.triton_fattn import tritonflashattn

batchsize = 1
dmodels = [16, 32, 64, 128]
seqlens = [128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536]
dtypes = [torch.bfloat16, torch.float32]

def inputgen(d_model, seq_len, dtype, device):
    q = torch.randn(batchsize, seq_len, d_model, device = device, dtype = dtype, requires_grad = True)
    k = torch.randn(batchsize, seq_len, d_model, device = device, dtype = dtype, requires_grad = True)
    v = torch.randn(batchsize, seq_len, d_model, device = device, dtype = dtype, requires_grad = True)
    do = torch.randn(batchsize, seq_len, d_model, device = device, dtype = dtype)
    return q, k, v, do

def imple(fwdfn, q, k, v, do):
    def gradzero():
        q.grad = None
        k.grad = None
        v.grad = None

    fwdfn().backward(do)
    gradzero()

    fwdms = triton.testing.do_bench(fwdfn)

    out = fwdfn()
    def bwd():
        gradzero()
        out.backward(do, retain_graph = True)
    bwddms = triton.testing.do_bench(bwd)

    def full():
        gradzero()
        fwdfn().backward(do)
    e2ems = triton.testing.do_bench(full)

    return fwdms, bwddms, e2ems


def runc(d_model, seq_len, dtype):
    device = "cuda"
    config = f"dtype = {str(dtype)}, d_model = {d_model}, seq_len = {seq_len}"
    try:
        q, k, v, do = inputgen(d_model, seq_len, dtype, device)
        mask = torch.tril(torch.ones(seq_len, seq_len, device = device, dtype = torch.bool))
        def fwdfn():
            return scaled_dot_product_attention(q, k, v, mask)
        fwdms, bwddms, e2ems = imple(fwdfn, q, k, v, do)
        print(f"  {'PyTorch'}  {config}  Fwd: {fwdms} ms  Bwd: {bwddms} ms  E2E: {e2ems} ms")
    except torch.cuda.OutOfMemoryError:
        print(f"  {'PyTorch'}  {config}  OOM")
    finally:
        torch.cuda.empty_cache()

    try:
        q, k, v, do = inputgen(d_model, seq_len, dtype, device)
        def fwdtriton():
            return tritonflashattn.apply(q, k, v, True)
        fwdms, bwddms, e2ems = imple(fwdtriton, q, k, v, do)
        print(f"  {'Triton'}  {config}  Fwd: {fwdms} ms  Bwd: {bwddms} ms  E2E: {e2ems} ms")
    except torch.cuda.OutOfMemoryError:
        print(f"  {'Triton'}  {config}  OOM")
    finally:
        torch.cuda.empty_cache()

    print()


def main():
    for i in dtypes:
        for j in dmodels:
            for k in seqlens:
                runc(j, k, i)

if __name__ == "__main__":
    main()