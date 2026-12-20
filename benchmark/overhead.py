"""What watching costs: the time whynan spends outside the training step, and the memory held by the recording.

Comparing runs with and without it drowns in the noise of a laptop, so the step is timed from inside and from
outside, and the difference is what the wrapper adds.

python benchmark/overhead.py [--device mps]
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch
import torch.nn.functional as F
from torch import nn

import whynan


class GPT(nn.Module):
    def __init__(self, width: int, depth: int, vocabulary: int = 8192, context: int = 128) -> None:
        super().__init__()
        self.token, self.position = nn.Embedding(vocabulary, width), nn.Embedding(context, width)
        layer = nn.TransformerEncoderLayer(
            width, width // 64, 4 * width, 0.1, "gelu", batch_first=True, norm_first=True
        )
        self.body, self.head = (
            nn.TransformerEncoder(layer, depth, enable_nested_tensor=False),
            nn.Linear(width, vocabulary),
        )
        self.register_buffer("mask", torch.full((context, context), -torch.inf).triu(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(self.token(x) + self.position.weight[None], mask=self.mask, is_causal=True))


def sync(device: str) -> None:
    if device != "cpu":
        getattr(torch, device).synchronize()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--device",
        default="mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu",
    )
    ap.add_argument("--steps", type=int, default=200)
    a = ap.parse_args()
    for width, depth in ((256, 4), (512, 6)):
        torch.manual_seed(0)
        model = GPT(width, depth).to(a.device)
        opt = torch.optim.AdamW(model.parameters(), 3e-4)

        def step(batch, model=model, opt=opt):
            opt.zero_grad()
            loss = F.cross_entropy(model(batch[:, :-1]).flatten(0, 1), batch[:, 1:].flatten())
            loss.backward()
            opt.step()
            return loss.detach()

        inside = [0.0]

        def timed(batch, step=step, inside=inside):
            began = time.perf_counter()
            loss = step(batch)
            sync(a.device)
            inside[0] += time.perf_counter() - began
            return loss

        batches = [torch.randint(0, 8192, (16, 129), device=a.device) for _ in range(8)]
        watched = whynan.watch(timed, model, opt, every=100)
        for _ in range(5):
            step(batches[0])
        sync(a.device)
        began = time.perf_counter()
        for k in range(a.steps):
            watched(batches[k % 8])
        sync(a.device)
        added = time.perf_counter() - began - inside[0]
        n = sum(p.numel() for p in model.parameters())
        print(
            f"{n / 1e6:5.1f}M parameters on {a.device}: {1e3 * inside[0] / a.steps:6.1f} ms per step, whynan adds {1e3 * added / a.steps:.1f} ms "
            f"({100 * added / inside[0]:.1f}%); recording holds {watched.nbytes() / 1e6:.0f} MB (weights: {4 * n / 1e6:.0f} MB)"
        )
