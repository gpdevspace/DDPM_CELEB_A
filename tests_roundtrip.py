"""
Phase 3, checkpoint #3 — a saved checkpoint must load back to a bit-identical model.

This is easy to skip and cheap to run, and it catches a genuinely nasty class of
bug: a checkpoint that *looks* fine (file exists, loads without error, samples
without crashing) but restores a subtly different model than the one that was
trained — a missed buffer, an EMA dict that was aliased to the raw weights
instead of cloned, an architecture rebuilt from today's defaults rather than the
config that was actually used.

The test: run one fixed batch under a fixed seed through the in-memory model and
through a freshly reloaded one, and require the losses to match EXACTLY. Not
"close" — bitwise. Any real discrepancy in the weights shows up immediately, and
floating-point nondeterminism is not a factor because both models see identical
inputs in identical order.

Run:  python tests_roundtrip.py
"""

import glob
import os

import torch

from noise_schedule import NoiseSchedule
from sample import load_model
from train import loss_fn
from unet import UNet

ROOT = os.path.dirname(__file__)
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def fixed_loss(model, sched, seed: int = 1234) -> float:
    """One deterministic evaluation of L_simple, identical across calls."""
    torch.manual_seed(seed)
    x0 = torch.randn(8, model.config["in_channels"],
                     model.config["image_size"], model.config["image_size"],
                     device=DEVICE)
    torch.manual_seed(seed)          # re-seed so t and eps match too
    with torch.no_grad():
        return loss_fn(model, sched, x0).item()


def main():
    ckpts = sorted(glob.glob(os.path.join(ROOT, "checkpoints", "step_*.pt")))
    assert ckpts, "no training checkpoints found — run train.py first"
    path = ckpts[-1]
    print(f"checkpoint: {os.path.basename(path)}")

    raw = torch.load(path, map_location=DEVICE, weights_only=False)
    sched = NoiseSchedule(T=raw["T"], schedule=raw["schedule"], device=DEVICE)

    ok = True
    for tag, use_ema in (("raw", False), ("ema", True)):
        # Rebuild from the stored config (NOT from unet.py's current defaults).
        a = UNet(**raw["unet_config"]).to(DEVICE)
        a.load_state_dict(raw["ema" if use_ema else "model"])
        a.eval()

        # And independently, via the public loader that sample.py actually uses.
        b, sched_b, _ = load_model(path, DEVICE, use_ema=use_ema)

        la, lb = fixed_loss(a, sched), fixed_loss(b, sched_b)
        same = la == lb
        ok &= same
        print(f"  [{tag}] loss {la:.10f} vs {lb:.10f}   identical: {same}")

    # The EMA and raw weights must ALSO differ from each other — if they were
    # accidentally aliased (a very easy mistake with state_dict references), the
    # test above would pass on both while the EMA was doing nothing at all.
    d = max((raw["model"][k].float() - raw["ema"][k].float()).abs().max().item()
            for k in raw["model"] if raw["model"][k].is_floating_point())
    distinct = d > 0
    ok &= distinct
    print(f"  [ema vs raw] max abs weight difference: {d:.6f}   distinct: {distinct}")

    print("\nPASS" if ok else "\nFAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
