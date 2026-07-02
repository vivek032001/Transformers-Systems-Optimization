
import torch 
import timeit

from basics.model import scaled_dot_product_attention


batchsize = 8
dmodels = [16, 32, 64, 128]
seqlen = [256, 1024, 4096, 8192, 16384]
numwarmup = 10
numsteps = 100


def benchmarkc(d_model, seq_len):
    device = "cuda"

    Q = torch.randn(batchsize, seq_len, d_model, device = device, requires_grad = True)
    K = torch.randn(batchsize, seq_len, d_model, device = device, requires_grad = True)
    V = torch.randn(batchsize, seq_len, d_model, device = device, requires_grad = True)
    for i in range(numwarmup):
        out = scaled_dot_product_attention(Q, K, V)
        out.sum().backward()
        Q.grad = None
        K.grad = None
        V.grad = None
        torch.cuda.synchronize()

    fwdtimes = []
    with torch.no_grad():
        for i in range(numsteps):
            torch.cuda.synchronize()
            start = timeit.default_timer()
            scaled_dot_product_attention(Q, K, V)
            torch.cuda.synchronize()
            end = timeit.default_timer()
            fwdtimes.append(end - start)

    torch.cuda.reset_peak_memory_stats()
    out = scaled_dot_product_attention(Q, K, V)
    torch.cuda.synchronize()
    membefbwd = torch.cuda.memory_allocated() / (1024 * 1024)

    bwddtimes = []
    for i in range(numsteps):
        out = scaled_dot_product_attention(Q, K, V)
        torch.cuda.synchronize()
        start = timeit.default_timer()
        out.sum().backward()
        torch.cuda.synchronize()
        end = timeit.default_timer()
        bwddtimes.append(end - start)
        Q.grad = None
        K.grad = None
        V.grad = None

    fwdavg = sum(fwdtimes) / len(fwdtimes) * 1000
    bwdavg = sum(bwddtimes) / len(bwddtimes) * 1000

    print(f"d_model={d_model}, seq_len={seq_len}  Fwd: {fwdavg} ms  Bwd: {bwdavg} ms  Mem: {membefbwd} MB")


def main():
    for i in dmodels:
        for j in seqlen:
            try:
                benchmarkc(i, j)
            except torch.cuda.OutOfMemoryError:
                print(f"d_model={i}, seq_len={j}  OOM")
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()