
import argparse
import math
import timeit
from contextlib import nullcontext

import torch
import torch.nn.functional as F

import basics.model
import basics.optimizer


def benchmark(vocab_size,context_length,d_model,num_layers,num_heads,d_ff,rope_theta,batch_size,num_warmup_steps,num_steps,backward,mixed_precision,output_file,device,):
    
    model = basics.model.BasicsTransformerLM(vocab_size = vocab_size,context_length = context_length,d_model = d_model,num_layers = num_layers,num_heads = num_heads,d_ff = d_ff,rope_theta = rope_theta,).to(device)

    if mixed_precision:
        ampctxt = torch.autocast("cuda", dtype = torch.bfloat16)
    else:
        ampctxt = nullcontext()
    if backward:
        gradctxt = nullcontext()
    else:
        gradctxt = torch.no_grad()
    optimizer = None
    if backward:
        optimizer = basics.optimizer.AdamW(model.parameters(), lr = 1e-4)

    data = torch.randint(0, vocab_size, (batch_size, context_length), device = device)
    labels = torch.randint(0, vocab_size, (batch_size, context_length), device = device)

    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    for i in range(num_warmup_steps):
        with gradctxt:
            with ampctxt:
                output = model(data)
            if backward:
                loss = F.cross_entropy(output.view(-1, vocab_size), labels.view(-1))
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()
        sync()

    torch.cuda.memory._record_memory_history(max_entries = 1000000)
    for i in range(num_steps):
        with gradctxt:
            with ampctxt:
                output = model(data)
            if backward:
                loss = F.cross_entropy(output.view(-1, vocab_size), labels.view(-1))
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()

        sync()

    torch.cuda.memory._dump_snapshot(output_file)
    torch.cuda.memory._record_memory_history(enabled = None)

    print(f"Memory snapshot saved to: {output_file}")
    print(f"Peak memory: {torch.cuda.max_memory_allocated() / 1024 / 1024} MB")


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
    parser.add_argument("--num_steps", type = int, default = 1)
    parser.add_argument("--backward", action = "store_true")
    parser.add_argument("--mixed_precision", action = "store_true")
    parser.add_argument("--output_file", type = str, default = "snapshot.pickle")
    parser.add_argument("--device", type = str, default = "cuda")
    args = parser.parse_args()

    benchmark(vocab_size = args.vocab_size, context_length = args.context_length, d_model = args.d_model, num_layers = args.num_layers, num_heads = args.num_heads, d_ff = args.d_ff, rope_theta = args.rope_theta, batch_size = args.batch_size, num_warmup_steps = args.num_warmup_steps, num_steps = args.num_steps, backward = args.backward, mixed_precision = args.mixed_precision, output_file = args.output_file, device = args.device)

if __name__ == "__main__":
    main()
