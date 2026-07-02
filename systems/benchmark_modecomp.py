import argparse
import math
import timeit

import torch
import torch.nn.functional as F

import basics.model
import basics.optimizer


def benchmark(vocab_size, context_length, d_model, num_layers, num_heads, d_ff, rope_theta, batch_size, num_warmup_steps, num_steps, backward, use_compile, device):

    model = basics.model.BasicsTransformerLM(vocab_size = vocab_size, context_length = context_length, d_model = d_model, num_layers = num_layers, num_heads = num_heads, d_ff = d_ff, rope_theta = rope_theta).to(device)

    if use_compile:
        model = torch.compile(model)
    optimizer = None
    if backward:
        optimizer = basics.optimizer.AdamW(model.parameters(), lr = 1e-4)

    data = torch.randint(0, vocab_size, (batch_size, context_length), device = device)
    labels = torch.randint(0, vocab_size, (batch_size, context_length), device = device)

    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    for i in range(num_warmup_steps):
        output = model(data)
        if backward:
            loss = F.cross_entropy(output.view(-1, vocab_size), labels.view(-1))
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        sync()

    fwdtimes = []
    bwddtimes = []
    optimes = []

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
            loss = F.cross_entropy(output.view(-1, vocab_size), labels.view(-1))
            loss.backward()
            sync()
            bwdend = timeit.default_timer()
            bwddtimes.append(bwdend - bwdstrt)

            sync()
            optstrt = timeit.default_timer()
            optimizer.step()
            optimizer.zero_grad()
            sync()
            optend = timeit.default_timer()
            optimes.append(optend - optstrt)

    def statcompute(times):
        avg = sum(times) / len(times)
        sqdiff = []
        for i in times:
            sqdiff.append((i - avg) ** 2)
        std = math.sqrt(sum(sqdiff) / len(times))
        return avg, std

    if use_compile:
        compilelabel = "Compiled"
    else:
        compilelabel = "Vanilla"
    print(f"Mode: {compilelabel}")
    print(f"Warmup steps: {num_warmup_steps}, Timed steps: {num_steps}")
    print()

    fwdavg, fwdstd = statcompute(fwdtimes)
    print(f"Forward pass: {fwdavg * 1000} ms (avg), {fwdstd * 1000} ms (std)")
    for i, t in enumerate(fwdtimes):
        print(f"  Step {i + 1}: {t * 1000} ms")

    if backward:
        bwdavg, bwdstd = statcompute(bwddtimes)
        print(f"Backward pass: {bwdavg * 1000} ms (avg), {bwdstd * 1000} ms (std)")
        for i, t in enumerate(bwddtimes):
            print(f"  Step {i + 1}: {t * 1000} ms")

        optavg, optstd = statcompute(optimes)
        print(f"Optimizer step: {optavg * 1000} ms (avg), {optstd * 1000} ms (std)")
        for i, t in enumerate(optimes):
            print(f"  Step {i + 1}: {t * 1000} ms")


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
    parser.add_argument("--compile", action = "store_true")
    parser.add_argument("--device", type = str, default = "cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    benchmark(vocab_size = args.vocab_size, context_length = args.context_length, d_model = args.d_model, num_layers = args.num_layers, num_heads = args.num_heads, d_ff = args.d_ff, rope_theta = args.rope_theta, batch_size = args.batch_size, num_warmup_steps = args.num_warmup_steps, num_steps = args.num_steps, backward = args.backward, use_compile = args.compile, device = args.device)


if __name__ == "__main__":
    main()
