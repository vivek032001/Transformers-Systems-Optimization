import argparse
import math
import timeit

import torch
import torch.nn.functional as F
import torch.cuda.nvtx as nvtx
from einops import einsum

import basics.model
import basics.optimizer
from basics.nn_utils import softmax

def annotated_scaled_dot_product_attention(Q, K, V, mask = None):
    dk = K.shape[-1]

    with nvtx.range("attention scores"):
        scores = einsum(Q, K, "... q d, ... k d -> ... q k") / math.sqrt(dk)
        if mask is not None:
            scores = torch.where(mask, scores, float("-inf"))

    with nvtx.range("softmax"):
        weights = softmax(scores, dim = -1)

    with nvtx.range("attention matmul"):
        output = einsum(weights, V, "... q k, ... k d -> ... q d")

    return output


def statcompute(times):
    avg = sum(times) / len(times)
    sd = []
    for i in times:
        sd.append((i - avg) ** 2)
    sd = math.sqrt(sum(sd) / len(times))
    return avg, sd


def benchmark(args):
    device = args.device
    dobwd = args.backward or args.training

    basics.model.scaled_dot_product_attention = annotated_scaled_dot_product_attention
    model = basics.model.BasicsTransformerLM(vocab_size = args.vocab_size, context_length = args.context_length, d_model = args.d_model, num_layers = args.num_layers, num_heads = args.num_heads, d_ff = args.d_ff, rope_theta = args.rope_theta,).to(device)
    optimizer = None
    if args.training:
        optimizer = basics.optimizer.AdamW(model.parameters(), lr = 1e-4)
    data = torch.randint(0, args.vocab_size, (args.batch_size, args.context_length), device = device)
    labels = torch.randint(0, args.vocab_size, (args.batch_size, args.context_length), device = device)

    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    nvtx.range_push("warmup")
    for i in range(args.num_warmup_steps):
        output = model(data)
        if dobwd:
            if args.training:
                loss = F.cross_entropy(output.view(-1, args.vocab_size), labels.view(-1))
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()
            else:
                output.sum().backward()
        sync()
    nvtx.range_pop()
    fwd = []
    bwd = []
    opt = []

    nvtx.range_push("measurement")
    for i in range(args.num_steps):
        nvtx.range_push(f"step_{i}")
        nvtx.range_push("forward")
        sync()
        start = timeit.default_timer()
        output = model(data)
        sync()
        end = timeit.default_timer()
        fwd.append(end - start)
        nvtx.range_pop()

        if dobwd:
            nvtx.range_push("backward")
            sync()
            start = timeit.default_timer()
            if args.training:
                loss = F.cross_entropy(output.view(-1, args.vocab_size), labels.view(-1))
                loss.backward()
            else:
                output.sum().backward()
            sync()
            end = timeit.default_timer()
            bwd.append(end - start)
            nvtx.range_pop()

        if args.training:
            nvtx.range_push("optimizer")
            sync()
            start = timeit.default_timer()
            optimizer.step()
            optimizer.zero_grad()
            sync()
            end = timeit.default_timer()
            opt.append(end - start)
            nvtx.range_pop()

        nvtx.range_pop()
    nvtx.range_pop()

    print(f"Warmup steps: {args.num_warmup_steps}, Timed steps: {args.num_steps}")
    print()

    fwdavg, fwdstd = statcompute(fwd)
    print(f"Forward pass: {fwdavg * 1000} ms (avg), {fwdstd * 1000} ms (std)")
    for i, t in enumerate(fwd):
        print(f"  Step {i + 1}: {t * 1000} ms")

    if dobwd:
        bwdavg, bwdd = statcompute(bwd)
        print(f"Backward pass: {bwdavg * 1000} ms (avg), {bwdd * 1000} ms (std)")
        for i, t in enumerate(bwd):
            print(f"  Step {i + 1}: {t * 1000} ms")

    if args.training:
        optavg, optstd = statcompute(opt)
        print(f"Optimizer step: {optavg * 1000} ms (avg), {optstd * 1000} ms (std)")
        for i, t in enumerate(opt):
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
    parser.add_argument("--training", action = "store_true")
    parser.add_argument("--device", type = str, default = "cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    benchmark(args)


if __name__ == "__main__":
    main()