import torch
import timeit

from basics.model import scaled_dot_product_attention


batchsize = 8
dmodels = [16, 32, 64, 128]
seqlen = [256, 1024, 4096, 8192, 16384]
numwarmup = 10
numsteps = 100

compiled_attention = torch.compile(scaled_dot_product_attention)


def benchmarkc(d_model, seq_len, attn_fn, label):
    device = "cuda"

    Q = torch.randn(batchsize, seq_len, d_model, device = device, requires_grad = True)
    K = torch.randn(batchsize, seq_len, d_model, device = device, requires_grad = True)
    V = torch.randn(batchsize, seq_len, d_model, device = device, requires_grad = True)

    for i in range(numwarmup):
        out = attn_fn(Q, K, V)
        out.sum().backward()
        Q.grad = None
        K.grad = None
        V.grad = None
        torch.cuda.synchronize()

    fwdtime = []
    with torch.no_grad():
        for i in range(numsteps):
            torch.cuda.synchronize()
            start = timeit.default_timer()
            attn_fn(Q, K, V)
            torch.cuda.synchronize()
            end = timeit.default_timer()
            fwdtime.append(end - start)

    torch.cuda.reset_peak_memory_stats()
    out = attn_fn(Q, K, V)
    torch.cuda.synchronize()
    membefbwd = torch.cuda.memory_allocated() / (1024 * 1024)

    bkdtime = []
    for i in range(numsteps):
        out = attn_fn(Q, K, V)
        torch.cuda.synchronize()
        start = timeit.default_timer()
        out.sum().backward()
        torch.cuda.synchronize()
        end = timeit.default_timer()
        bkdtime.append(end - start)
        Q.grad = None
        K.grad = None
        V.grad = None

    fwdavg = sum(fwdtime) / len(fwdtime) * 1000
    bwdavg = sum(bkdtime) / len(bkdtime) * 1000

    print(f"{label}  d_model = {d_model}  seq_len = {seq_len}  Fwd: {fwdavg} ms  Bwd: {bwdavg} ms  Mem: {membefbwd} MB")


def main():

    for i in dmodels:
        for j in seqlen:
            for k, l in [(scaled_dot_product_attention, "Uncompiled"), (compiled_attention, "Compiled")]:
                try:
                    benchmarkc(i, j, k, l)
                except torch.cuda.OutOfMemoryError:
                    print(f"{l}  d_model = {i}  seq_len = {j}  OOM")
                torch.cuda.empty_cache()
            print()


if __name__ == "__main__":
    main()