#!/usr/bin/env python3
"""Standalone inference runner for Diskette v1 (1.44 MB FP16 byte-level model).

Supports .pt, .safetensors, and .onnx checkpoints.
Correctly decodes raw UTF-8 byte tokens incrementally (no broken surrogate/glyph splits).
"""

import argparse
import codecs
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F


def load_weights(path: Path) -> dict[str, torch.Tensor]:
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file
        return load_file(str(path))
    obj = torch.load(str(path), weights_only=True, map_location="cpu")
    return obj["model"] if isinstance(obj, dict) and "model" in obj else obj


def inflate_for_inference(raw: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Expand shared static memory rows in RAM only (does not alter file)."""
    w = {k: v.float().clone() for k, v in raw.items()}
    if w["mem.slots"].shape[0] != 32:
        w["mem.slots"] = w["mem.slots"][:1].expand(32, 96).contiguous()
    return w


def rms_norm(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5)


def mamba_scan(x: torch.Tensor, b: torch.Tensor, c: torch.Tensor,
               dt: torch.Tensor, decay: torch.Tensor, block: int = 64):
    outputs = []
    state = None
    seq_len = x.size(1)
    for start in range(0, seq_len, block):
        tile = slice(start, start + block)
        steps = dt[:, tile].transpose(1, 2)
        sums = (-steps * decay[:, None]).cumsum(-1)
        diff = sums.unsqueeze(-1) - sums.unsqueeze(-2)
        n = diff.shape[-1]
        future = torch.ones((n, n), dtype=torch.bool).triu(1)
        kernel = diff.masked_fill(future, -1e30).exp()
        bc = c[:, tile] @ b[:, tile].transpose(1, 2)
        dx = x[:, tile].transpose(1, 2) * steps.unsqueeze(-1)
        y = (kernel * bc[:, None]) @ dx
        if state is not None:
            y = y + (c[:, None, tile] @ state) * sums.exp().unsqueeze(-1)
        outputs.append(y.transpose(1, 2))
        update = b[:, None, tile].transpose(-1, -2) @ (dx * kernel[:, :, -1, :, None])
        if state is not None:
            update = update + state * sums[:, :, -1, None, None].exp()
        state = update
    return torch.cat(outputs, dim=1), state


class DisketteRunner(torch.nn.Module):
    def __init__(self, weights: dict[str, torch.Tensor]):
        super().__init__()
        self.w = inflate_for_inference(weights)
        if not all(torch.isfinite(v).all() for v in self.w.values()):
            raise ValueError("Non-finite weights detected")

    def linear(self, x, name):
        return F.linear(x, self.w[name + ".weight"], self.w.get(name + ".bias"))

    def concept(self, x):
        parts = self.linear(x, "concept.proj").split([8, 16], -1)
        codes = []
        for i, part in enumerate(parts):
            book = self.w[f"concept.codebooks.{i}"]
            dist = book.square().sum(-1) - 2 * part @ book.T
            codes.append(book[dist.argmin(-1)])
        return x + self.linear(torch.cat(codes, -1), "concept.out") * self.w["concept.gate"].tanh()

    def mamba(self, h, name):
        w = self.w
        z, raw, d = self.linear(h, name + ".in_proj").split([192, 320, 12], -1)
        conv = F.conv1d(raw.transpose(1, 2), w[name + ".conv.weight"],
                        w[name + ".conv.bias"], groups=320, padding=3)
        x, b, c = F.silu(conv[:, :, :h.size(1)].transpose(1, 2)).split([192, 64, 64], -1)
        x = x.unflatten(-1, (12, 16))
        dt = F.softplus(d + w[name + ".dt_bias"])
        y, _ = mamba_scan(x, b, c, dt, w[name + ".A_log"].exp())
        y = (y + x * w[name + ".D"][:, None]).flatten(-2)
        gated = rms_norm(y * F.silu(z)) * w[name + ".ssm_norm.weight"]
        return self.linear(gated, name + ".out_proj")

    def attention(self, h, name, cos, sin):
        def rotate(t):
            even, odd = t[..., ::2], t[..., 1::2]
            return torch.stack((even * cos - odd * sin, even * sin + odd * cos), -1).flatten(-2)
        q, k, v = (self.linear(h, f"{name}.{p}_proj").unflatten(-1, (-1, 24)).transpose(1, 2)
                   for p in "qkv")
        y = F.scaled_dot_product_attention(rotate(q), rotate(k).repeat_interleave(2, 1),
                                           v.repeat_interleave(2, 1), is_causal=True)
        return self.linear(y.transpose(1, 2).flatten(-2), name + ".o_proj")

    def memory(self, x, count):
        slots = self.w["mem.slots"]
        q = self.linear(x, "mem.slot_q")
        static = (q @ slots.T / math.sqrt(96)).softmax(-1) @ slots
        prefix = x.cumsum(1) / count
        key = self.linear(prefix, "mem.pos_k") * self.w["mem.write_lr"].sigmoid()
        val = self.linear(prefix, "mem.pos_v")
        dyn = F.scaled_dot_product_attention(x[:, None], key[:, None], val[:, None], is_causal=True)[:, 0]
        return x + self.w["mem.read_strength"] * (static + dyn)

    def reflect(self, x):
        a = self.w["rlm.axioms"]
        ret = (x @ a.T / math.sqrt(96)).softmax(-1) @ a
        paths = self.linear(x, "rlm.path_logits").softmax(-1) @ self.w["rlm.path_gain"]
        h = (x + self.linear(ret, "rlm.axiom_proj")) * (1 + paths)
        h = h + self.linear(F.gelu(self.linear(h, "rlm.plan.0")), "rlm.plan.2")
        alpha = self.w["rlm.echo_alpha"].sigmoid()
        t = torch.arange(h.size(1))
        lag = t[:, None] - t[None, :]
        kernel = (1 - alpha) * alpha.pow(lag.clamp_min(0)) * (lag >= 0)
        echo = kernel @ self.linear(h, "rlm.echo_in").tanh()
        h = h + self.linear(echo, "rlm.echo_out") * self.linear(h, "rlm.echo_gate").sigmoid()
        return h * (1 + self.linear(h, "rlm.immunity").sigmoid())

    def block(self, x, name, cos, sin):
        h = rms_norm(x) * self.w[name + ".norm.weight"]
        if name + ".dt_bias" in self.w:
            v = self.mamba(h, name)
        elif name + ".q_proj.weight" in self.w:
            v = self.attention(h, name, cos, sin)
        else:
            v = self.linear(h.cumsum(1), name + ".out_proj")
        gate = (self.linear(x, name + ".spike.proj") > 0).to(v.dtype)
        return x + v * gate

    @torch.inference_mode()
    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        w = self.w
        t = torch.arange(tokens.size(1))
        count = (t + 1)[None, :, None].float()
        pos = torch.outer(t.float(), 10000.0 ** (-torch.arange(12).float() / 12.0))
        cos, sin = pos.cos(), pos.sin()
        x = self.concept(w["embed.weight"][tokens])
        for i in range(2):
            x = self.block(x, f"prelude.{i}", cos, sin)
        for depth in range(6):
            if depth == 4:
                for i in range(2):
                    x = self.block(x, f"coda.{i}", cos, sin)
            for i in range(8):
                x = self.block(x, f"core.{i}", cos, sin)
            x = self.memory(x, count)
            if depth < 4:
                for scale in w["neot.scale"]:
                    x = x + self.linear(x, "neot.mix").tanh() * scale
        x = self.reflect(x)
        slow = (x.cumsum(1) / count).cumsum(1) / count
        x = x + w["hrm.slow_strength"].tanh() * self.linear(slow, "hrm.slow_proj").tanh()
        return self.linear(rms_norm(x) * w["out_norm.weight"], "embed")


def format_chat(text: str) -> bytes:
    return f"user:\n{text}\n\nassistant:\n".encode("utf-8")


def generate_stream(predict_last_fn, prompt: bytes, max_bytes: int = 128,
                    eos_id: int = 2, temperature: float = 0.0, top_p: float = 1.0):
    """Stream raw bytes decoded incrementally into valid UTF-8 characters."""
    buf = bytearray(prompt)
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    emitted = bytearray()
    for _ in range(max_bytes):
        logits = predict_last_fn(bytes(buf))
        if temperature <= 0.0:
            nxt = int(torch.argmax(logits).item())
        else:
            probs = (logits / temperature).softmax(-1)
            if top_p < 1.0:
                sp, si = torch.sort(probs, descending=True)
                keep = (sp.cumsum(-1) - sp) < top_p
                sp = sp * keep
                sp = sp / sp.sum()
                pick = int(torch.multinomial(sp, 1).item())
                nxt = int(si[pick].item())  # map sorted index back to real byte ID!
            else:
                nxt = int(torch.multinomial(probs, 1).item())
        if nxt == eos_id:
            break
        buf.append(nxt)
        emitted.append(nxt)
        ch = decoder.decode(bytes([nxt]), final=False)
        if ch:
            yield ch
    tail = decoder.decode(b"", final=True)
    if tail:
        yield tail


def main():
    ap = argparse.ArgumentParser(description="Diskette standalone UTF-8 byte-level runner")
    ap.add_argument("checkpoint", type=Path, help="Path to diskette.pt, diskette.safetensors, or diskette.onnx")
    ap.add_argument("prompt", nargs="?", default=None, help="Prompt text (omit for interactive mode)")
    ap.add_argument("--bytes", type=int, default=128, help="Max generated bytes (default 128)")
    ap.add_argument("--plain", action="store_true", help="Do not wrap prompt with user:/assistant:")
    ap.add_argument("--temp", type=float, default=0.0, help="Sampling temperature (0 = greedy)")
    ap.add_argument("--top-p", type=float, default=1.0, help="Nucleus sampling top_p")
    args = ap.parse_args()

    torch.set_num_threads(1)
    if args.checkpoint.suffix == ".onnx":
        import numpy as np
        import onnxruntime as ort
        sess = ort.InferenceSession(str(args.checkpoint), providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        def predict_last(b: bytes) -> torch.Tensor:
            arr = np.array([list(b)], dtype=np.int64)
            out = sess.run(None, {in_name: arr})[0]
            return torch.from_numpy(out[0, -1])
    else:
        raw = load_weights(args.checkpoint)
        model = DisketteRunner(raw)
        def predict_last(b: bytes) -> torch.Tensor:
            return model(torch.tensor([list(b)], dtype=torch.long))[0, -1]

    def answer_one(text: str):
        prefix = text.encode("utf-8") if args.plain else format_chat(text)
        for ch in generate_stream(predict_last, prefix, args.bytes, temperature=args.temp, top_p=args.top_p):
            sys.stdout.write(ch)
            sys.stdout.flush()
        sys.stdout.write("\n")

    if args.prompt is not None:
        answer_one(args.prompt)
        return

    print("Diskette interactive mode (Ctrl+D / empty line to exit)")
    while True:
        try:
            q = input("user> ").strip()
        except EOFError:
            break
        if not q:
            break
        sys.stdout.write("assistant> ")
        sys.stdout.flush()
        answer_one(q)


if __name__ == "__main__":
    main()
