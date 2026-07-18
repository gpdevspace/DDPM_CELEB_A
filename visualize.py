"""
Visualization helpers that turn tensors into the PNGs used for understanding
checkpoints and the portfolio/README.

Phase 1 provides `save_forward_process` (a face dissolving into noise).
Phases 3-4 will grow this file: samples grid, denoising strip, latent
interpolation, and the training-progression montage.
"""

import os
import torch
from PIL import Image

from data import sample_images, to_pil
from noise_schedule import NoiseSchedule

ASSETS = os.path.join(os.path.dirname(__file__), "assets")


def _hstack(pil_images, pad: int = 2, bg=(255, 255, 255)) -> Image.Image:
    """Lay a list of equal-height PIL images out in a horizontal strip."""
    h = pil_images[0].height
    w = sum(im.width for im in pil_images) + pad * (len(pil_images) - 1)
    strip = Image.new("RGB", (w, h), bg)
    x = 0
    for im in pil_images:
        strip.paste(im, (x, 0))
        x += im.width + pad
    return strip


def _vstack(pil_images, pad: int = 4, bg=(255, 255, 255)) -> Image.Image:
    """Stack equal-width strips vertically (used for the schedule comparison)."""
    w = pil_images[0].width
    h = sum(im.height for im in pil_images) + pad * (len(pil_images) - 1)
    col = Image.new("RGB", (w, h), bg)
    y = 0
    for im in pil_images:
        col.paste(im, (0, y))
        y += im.height + pad
    return col


def _forward_strip(x0, noise, sched, timesteps, image_size, upscale) -> Image.Image:
    """One horizontal strip: the same face+noise pushed through q_sample at each t."""
    frames = []
    for t in timesteps:
        xt = sched.q_sample(x0, torch.tensor([t], dtype=torch.long), noise=noise)
        im = to_pil(xt[0]).resize((image_size * upscale, image_size * upscale), Image.NEAREST)
        frames.append(im)
    return _hstack(frames)


def save_forward_process(
    timesteps=(0, 100, 200, 300, 400, 500, 600, 700, 800, 900, 999),
    schedule: str = "linear",
    image_size: int = 32,
    upscale: int = 6,
    seed: int = 0,
    out_path: str | None = None,
) -> str:
    """Checkpoint #1: take one real CelebA face and show q_sample at increasing
    t, so the face visibly dissolves into pure Gaussian noise.

    Uses a single fixed image and a single fixed noise draw, re-scaled to each
    timestep, so the strip shows the *same* face decaying (not 11 different ones).
    """
    torch.manual_seed(seed)
    x0 = sample_images(1, image_size=image_size)      # (1, 3, H, W) in [-1, 1]
    noise = torch.randn_like(x0)                       # one fixed eps for the whole strip
    sched = NoiseSchedule(schedule=schedule, device="cpu")

    strip = _forward_strip(x0, noise, sched, timesteps, image_size, upscale)
    os.makedirs(ASSETS, exist_ok=True)
    out_path = out_path or os.path.join(ASSETS, f"forward_process_{schedule}.png")
    strip.save(out_path)
    return out_path


def save_schedule_comparison(
    timesteps=(0, 100, 200, 300, 400, 500, 600, 700, 800, 900, 999),
    image_size: int = 32,
    upscale: int = 6,
    seed: int = 0,
    out_path: str | None = None,
) -> str:
    """Linear (top row) vs cosine (bottom row) on the *same* face and noise, at
    the same timesteps. The cosine row keeps a recognizable face far later —
    the whole point of the Improved-DDPM schedule.
    """
    torch.manual_seed(seed)
    x0 = sample_images(1, image_size=image_size)
    noise = torch.randn_like(x0)

    rows = [
        _forward_strip(x0, noise, NoiseSchedule(schedule=s, device="cpu"),
                       timesteps, image_size, upscale)
        for s in ("linear", "cosine")
    ]
    comp = _vstack(rows)
    os.makedirs(ASSETS, exist_ok=True)
    out_path = out_path or os.path.join(ASSETS, "forward_process.png")
    comp.save(out_path)
    return out_path


if __name__ == "__main__":
    p = save_schedule_comparison()
    print(f"saved linear-vs-cosine forward-process comparison -> {p}")
