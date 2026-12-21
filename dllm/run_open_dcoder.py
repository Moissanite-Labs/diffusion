#!/usr/bin/env python3
"""CPU inference for open-dcoder-0.5B PCWSC-VB.

Install torch, safetensors and tokenizers. Run bash build_kernel.sh for
packed inference. Use --expanded to run with PyTorch alone as the backend.
Output is the prompt followed by the decoded completion. No code is executed.
"""
import argparse
import ctypes
import math
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
EMBED = "model.embed_tokens.weight"
MASK = 151643  # Generation mask doubles as the end-of-text token.
SLOTS = 65


def unpack(codes, scales):
    if codes.dtype == torch.uint8:
        pairs = torch.stack((codes & 15, codes >> 4), -1)
        codes = (pairs.flatten(1).to(torch.int8) << 4) >> 4
    groups = codes.reshape(*scales.shape, -1).float()
    return (groups * scales.float()[..., None]).reshape_as(codes)


def tile(tensor):
    # Interleave 16 adjacent outputs for each input byte or group scale.
    return tensor.view(len(tensor) // 16, 16, -1).transpose(1, 2).contiguous()


class Model:
    def __init__(self, packed):
        self.packed = packed
        if packed:
            try:
                self.lib = ctypes.CDLL(str(ROOT / "kernel.so"))
            except OSError as exc:
                raise SystemExit("Build with bash build_kernel.sh or use --expanded. " + str(exc)) from exc
            self.lib.packed.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 4
            self.lib.packed.restype = None

        tensors = load_file(str(ROOT / "model_q4_pcwsc_vb.safetensors"), device="cpu")
        self.weights = {}
        for key, codes in tensors.items():
            if key.endswith(".scale"):
                continue
            if codes.ndim == 1:
                self.weights[key] = codes.float()
                continue
            scales = tensors[key + ".scale"]
            n, width = codes.shape
            bits = 4 if codes.dtype == torch.uint8 else 8
            k = width * (8 // bits)
            group = 32 if bits == 4 else 128
            if (codes.dtype not in (torch.int8, torch.uint8) or n % 16 or k % 128
                    or scales.dtype != torch.float16 or scales.shape != (n, k // group)):
                raise ValueError(f"Invalid packed layout for {key}")
            if packed:
                self.weights[key] = tile(codes), tile(scales), bits, n, k
            else:
                self.weights[key] = unpack(codes, scales)

    def embed(self, ids):
        if not self.packed:
            return self.weights[EMBED][ids]
        c, s, *_ = self.weights[EMBED]
        return unpack(c[ids // 16, :, ids % 16], s[ids // 16, :, ids % 16])

    def linear(self, x, name):
        weight = self.weights[name + ".weight"]
        bias = self.weights.get(name + ".bias")
        if not self.packed:
            return F.linear(x, weight, bias)
        c, s, bits, n, k = weight
        if x.ndim != 2 or x.shape[1] != k or x.dtype != torch.float32 or x.device.type != "cpu":
            raise ValueError(f"Expected a CPU FP32 matrix with width {k}")
        a = x.contiguous()
        y = torch.empty(len(a), n, dtype=torch.float32, device="cpu")
        self.lib.packed(a.data_ptr(), c.data_ptr(), s.data_ptr(), y.data_ptr(), len(a), n, k, bits)
        if bias is not None:
            y += bias
        return y

    def norm(self, x, name):
        return self.weights[name + ".weight"] * (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6))

    def forward(self, ids, positions):
        n = len(ids)
        x = self.embed(ids)
        freq = 1.0 / (1e6 ** (torch.arange(0, 64, 2).float() / 64))
        angles = torch.outer(torch.arange(n).float(), freq).repeat(1, 2)
        cos, sin = angles.cos(), angles.sin()

        def rope(t):
            left, right = t.chunk(2, -1)
            return t * cos + torch.cat((-right, left), -1) * sin

        for i in range(24):
            layer = f"model.layers.{i}."
            a = self.norm(x, layer + "input_layernorm")
            q, k, v = [
                self.linear(a, layer + "self_attn." + key + "_proj").view(n, -1, 64).transpose(0, 1)
                for key in "qkv"
            ]
            out = F.scaled_dot_product_attention(
                rope(q)[None], rope(k).repeat_interleave(7, 0)[None],
                v.repeat_interleave(7, 0)[None], is_causal=False
            )
            x = x + self.linear(out[0].transpose(0, 1).reshape(n, 896), layer + "self_attn.o_proj")
            a = self.norm(x, layer + "post_attention_layernorm")
            gate = F.silu(self.linear(a, layer + "mlp.gate_proj"))
            x = x + self.linear(gate * self.linear(a, layer + "mlp.up_proj"), layer + "mlp.down_proj")

        # Predict each open site from the preceding hidden state.
        z = self.norm(x[(positions - 1).clamp_min(0)], "model.norm")
        return self.linear(z, "model.embed_tokens")


def pact_sites(scores, tau, positions):
    order = scores.argsort(descending=True, stable=True).tolist()
    values = scores.tolist()
    threshold = math.log(tau)

    def count(indices):
        total = 0.0
        for j, idx in enumerate(indices):
            total += values[idx]
            if total < threshold:
                return j
        return len(indices)

    limit = count(order)
    if limit < 2:
        return order[:1]
    # Relax the spacing constraint, then recheck the probability product.
    chosen = []
    for gap in range(8, 0, -1):
        for idx in order:
            if all(abs(positions[idx] - positions[other]) >= gap for other in chosen):
                chosen.append(idx)
                if len(chosen) == limit:
                    break
        if len(chosen) == limit:
            break
    chosen.sort(key=lambda idx: -values[idx])
    return chosen[:max(1, count(chosen))]


@torch.inference_mode()
def generate(model, context, sampler, steps, tau, seed):
    torch.manual_seed(seed)
    x = torch.tensor(context + [MASK] * SLOTS)
    active = torch.arange(len(x)) >= len(context)
    last = torch.full_like(x, -1)
    confident = torch.zeros_like(active)
    schedule = torch.linspace(1, .001, steps + 1)
    for step in range(steps):
        pos = torch.where(active)[0]
        if not len(pos):
            break
        z = model.forward(x, pos)
        if sampler == "pact":
            ids = torch.multinomial((z / .2).softmax(-1), 1).flatten()
            scores = z.log_softmax(-1).gather(1, ids[:, None]).flatten()
            selected = torch.tensor(pact_sites(scores, tau, pos.tolist()))
        elif sampler == "dssc":
            p = z.softmax(-1)
            best, ids = p.max(-1)
            margin = best - p.scatter_(1, ids[:, None], 0.).amax(-1)
            good = (best >= .60) & (margin >= .45)
            commit = ((best >= .9) & (margin >= .8)) | (good & confident[pos] & (ids == last[pos]))
            confident[pos], last[pos] = good, ids
            extra = min(2, len(pos)) - int(commit.sum())
            if extra > 0:
                commit[margin.masked_fill(commit, -1).topk(extra).indices] = True
            selected = torch.where(commit)[0]
        else:
            z = z / .7
            z.masked_fill_(z < z.topk(500).values[:, -1:], torch.finfo(z.dtype).min)
            p = z.softmax(-1)
            ids = torch.distributions.Categorical(probs=p).sample()
            top = p.topk(2).values
            full = torch.full(x.shape, -torch.inf)
            full[pos] = top[:, 0] - top[:, 1]
            quota = int(len(pos) * (1 - schedule[step + 1] / schedule[step]))
            if not quota:
                continue
            sites = torch.multinomial((full / .6).softmax(-1)[None], quota, replacement=False)[0]
            selected = torch.searchsorted(pos, sites)
        where = pos[selected]
        x[where] = ids[selected]
        active[where] = (x[where] == MASK) if sampler == "stock" else False
    return x[len(context):].tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--sampler", choices=("pact", "dssc", "stock"), default="pact")
    parser.add_argument("--steps", type=int, help="Forward budget for 65 slots (stock 64, others 65). "
                        "Small budgets may leave masks, which are omitted from text.")
    parser.add_argument("--tau", type=float, default=.4, help="PACT probability threshold (default 0.4)")
    parser.add_argument("--seed", type=int, default=23600)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--packed", dest="packed", action="store_true", help="Use kernel.so (default)")
    mode.add_argument("--expanded", dest="packed", action="store_false", help="Expand weights to FP32")
    parser.set_defaults(packed=True)
    args = parser.parse_args()
    if args.steps is None:
        args.steps = 64 if args.sampler == "stock" else SLOTS
    if not 1 <= args.steps <= SLOTS or not 0 < args.tau <= 1:
        parser.error("Use 1 to 65 steps and 0 < tau <= 1")
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    tokenizer = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
    context = tokenizer.encode(args.prompt, add_special_tokens=False).ids
    if not context or len(context) + SLOTS > 32768:
        parser.error("Prompt must contain 1 to 32703 tokens")
    ids = generate(Model(args.packed), context, args.sampler, args.steps, args.tau, args.seed)
    print(args.prompt + tokenizer.decode(ids, skip_special_tokens=True))


if __name__ == "__main__":
    main()
