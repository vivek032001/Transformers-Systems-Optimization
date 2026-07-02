import argparse
import math
import timeit
import torch
import basics.model

def benchmark(vocab_size, context_length, d_model, num_layers, num_heads, d_ff, rope_theta, batch_size, num_warmup_steps, num_steps, backward, device):
    model = basics.model.BasicsTransformerLM(vocab_size = vocab_size, context_length = context_length, d_model = d_model, num_layers = num_layers, num_heads = num_heads, d_ff = d_ff, rope_theta = rope_theta).to(device)
    data = torch.randint(0, vocab_size, (batch_size, context_length), device = device)

    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    for i in range(num_warmup_steps):
        output = model(data)
        if backward:
            output.sum().backward()
        sync()
    fwdtimes = []
    bwdtimes = []

    for i in range(num_steps):
        sync()
        fwdstrt = timeit.default_timer()
        output = model(data)
        sync()
        fwdend = timeit.default_timer()
        fwdtimes.append(fwdend - fwdstrt)

        if backward:
            sync()
            bwdstrt = timeit.default_timer()
            output.sum().backward()
            sync()
            bwdend = timeit.default_timer()
            bwdtimes.append(bwdend - bwdstrt)

    def statcompute(times):
        avg = sum(times) / len(times)
        sqdiff = []
        for t in times:
            sqdiff.append((t - avg) ** 2)
        std = math.sqrt(sum(sqdiff) / len(times))
        return avg, std

    print(f"Warmup steps: {num_warmup_steps}, Timed steps: {num_steps}")
    print()

    fwdavg, fwdstd = statcompute(fwdtimes)
    print(f"Forward pass: {fwdavg * 1000} ms (avg), {fwdstd * 1000} ms (std)")
    for i, j in enumerate(fwdtimes):
        print(f"  Step {i + 1}: {j * 1000} ms")

    if backward:
        bwdavg, bwdstd = statcompute(bwdtimes)
        print(f"Backward pass: {bwdavg * 1000} ms (avg), {bwdstd * 1000} ms (std)")
        for i, j in enumerate(bwdtimes):
            print(f"  Step {i + 1}: {j * 1000} ms")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vocab_size", type = int, default = 10000)
    parser.add_argument("--context_length", type = int, default = 128)
    parser.add_argument("--d_model", type = int, default = 64)
    parser.add_argument("--num_layers", type = int, default = 2)
    parser.add_argument("--num_heads", type = int, default = 2)
    parser.add_argument("--d_ff", type = int, default = 128)
    parser.add_argument("--rope_theta", type = float, default = 10000.0)
    parser.add_argument("--batch_size", type = int, default = 4)
    parser.add_argument("--num_warmup_steps", type = int, default = 5)
    parser.add_argument("--num_steps", type = int, default = 10)
    parser.add_argument("--backward", action = "store_true")
    parser.add_argument("--device", type = str, default = "cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    benchmark(vocab_size = args.vocab_size, context_length = args.context_length, d_model = args.d_model, num_layers = args.num_layers, num_heads = args.num_heads, d_ff = args.d_ff, rope_theta = args.rope_theta, batch_size = args.batch_size, num_warmup_steps = args.num_warmup_steps, num_steps = args.num_steps, backward = args.backward, device = args.device)


if __name__ == "__main__":
    main()