"""
Visualization helpers that turn tensors into the PNGs used for understanding
checkpoints and the portfolio/README.

Phase 1 provides `save_forward_process` / `save_schedule_comparison` (a digit
dissolving into noise, linear vs cosine).
Phase 4 adds: samples grid, denoising strip, slerp interpolation, the
training-progression montage, and an EMA-vs-raw comparison.

Everything here is channel-agnostic: `to_pil` returns a mode-'L' image for
1-channel MNIST tensors, and PIL's `paste` converts it onto the RGB canvas
automatically, so the same helpers work unchanged for multi-channel data.
"""

import os

import torch
from PIL import Image

from noise_schedule import NoiseSchedule

ASSETS = os.path.join(os.path.dirname(__file__), "assets")
CKPTS = os.path.join(os.path.dirname(__file__), "checkpoints")
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


# ---------------------------------------------------------------------------
# Layout helpers
# ---------------------------------------------------------------------------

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
    """Stack equal-width strips vertically."""
    w = max(im.width for im in pil_images)
    h = sum(im.height for im in pil_images) + pad * (len(pil_images) - 1)
    col = Image.new("RGB", (w, h), bg)
    y = 0
    for im in pil_images:
        col.paste(im, (0, y))
        y += im.height + pad
    return col


def _tiles(x: torch.Tensor, upscale: int = 4):
    """(B,C,H,W) in [-1,1] -> list of NEAREST-upscaled PIL images."""
    from data import to_pil
    s = x.shape[-1] * upscale
    return [to_pil(im).resize((s, s), Image.NEAREST) for im in x]


def _grid(x: torch.Tensor, rows: int, upscale: int = 4) -> Image.Image:
    tiles = _tiles(x, upscale)
    per_row = len(tiles) // rows
    return _vstack([_hstack(tiles[r * per_row:(r + 1) * per_row]) for r in range(rows)])


# ---------------------------------------------------------------------------
# Phase 1 — the forward process
# ---------------------------------------------------------------------------

def _forward_strip(x0, noise, sched, timesteps, image_size, upscale) -> Image.Image:
    """One horizontal strip: the same digit+noise pushed through q_sample at each t."""
    from data import to_pil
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
    """Checkpoint #1: one real MNIST digit through q_sample at increasing t, so
    it visibly dissolves into pure Gaussian noise.

    Uses a single fixed image and a single fixed noise draw re-scaled to each
    timestep, so the strip shows the *same* digit decaying (not 11 different ones).
    """
    from data import sample_images
    torch.manual_seed(seed)
    x0 = sample_images(1, image_size=image_size)      # (1, 1, H, W) in [-1, 1]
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
    """Linear (top row) vs cosine (bottom row) on the *same* digit and noise, at
    the same timesteps. The cosine row stays recognizable far later — the whole
    point of the Improved-DDPM schedule.
    """
    from data import sample_images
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


# ---------------------------------------------------------------------------
# Phase 4 — generated-sample figures
# ---------------------------------------------------------------------------

# Frames for the denoising strip, chosen NON-uniformly in t.
#
# Almost nothing visible happens between t=999 and t=600 — it is static, then
# static, then static. Essentially all recognizable structure emerges in the
# last ~200 steps. A uniformly spaced strip is therefore 8 frames of noise
# followed by 3 interesting ones, which badly misrepresents the process. These
# are spaced to spend frames where the change actually is.
STRIP_TS = (990, 800, 600, 450, 350, 260, 190, 130, 80, 40, 20, 0)


def save_samples_grid(ckpt: str, n: int = 64, rows: int = 8, use_ema: bool = True,
                      seed: int = 0, upscale: int = 3,
                      strip_out: str | None = None) -> str:
    """Grid of unconditional samples -> assets/samples_grid.png

    Also writes the denoising strip from the SAME sampler run (row 0 of the
    batch) — the trajectory is already being computed, so the strip is free.
    Paying for a second 1000-step loop to get it would be pure waste.
    """
    from sample import sample_from_checkpoint

    x, frames = sample_from_checkpoint(
        ckpt, n=n, device=DEVICE, use_ema=use_ema, seed=seed, record_every=10
    )

    os.makedirs(ASSETS, exist_ok=True)
    out = os.path.join(ASSETS, "samples_grid.png")
    _grid(x, rows, upscale).save(out)

    # --- denoising strip, from the same trajectory ---
    by_t = dict(frames)
    picked = [by_t[t] for t in STRIP_TS if t in by_t]
    strip = _hstack(_tiles(torch.cat([f[0:1] for f in picked]), upscale=5))
    strip.save(strip_out or os.path.join(ASSETS, "denoising_strip.png"))
    return out


def slerp(a: torch.Tensor, b: torch.Tensor, lam: float) -> torch.Tensor:
    """Spherical linear interpolation between two noise vectors.

    Why not plain lerp? In D=1024 dimensions, a draw from N(0,I) has norm
    concentrated near sqrt(D) = 32 (the "typical set" — a thin shell, not a
    filled ball), and two independent draws are very nearly orthogonal. The lerp
    midpoint of two orthogonal vectors of norm 32 has norm 32/sqrt(2) = 22.6.

    That is far off the shell: the norm of a Gaussian draw has standard
    deviation ~1/sqrt(2), so 22.6 is roughly 13 sigma below where every training
    input lived. The model has literally never seen an input at that scale, and
    responds by producing washed-out, low-contrast mush in the middle of the
    interpolation. Slerp travels ALONG the shell, keeping the norm constant, so
    every intermediate point is a plausible x_T.
    """
    a_flat, b_flat = a.flatten(), b.flatten()
    a_hat = a_flat / a_flat.norm()
    b_hat = b_flat / b_flat.norm()
    omega = torch.arccos(torch.clamp(torch.dot(a_hat, b_hat), -1.0, 1.0))
    so = torch.sin(omega)
    if so.abs() < 1e-6:                       # (near-)parallel: slerp degenerates
        return (1.0 - lam) * a + lam * b
    out = (torch.sin((1.0 - lam) * omega) / so) * a_flat + (torch.sin(lam * omega) / so) * b_flat
    return out.reshape(a.shape)


def save_interpolation(ckpt: str, n_steps: int = 9, seed_a: int = 1, seed_b: int = 7,
                       use_ema: bool = True, upscale: int = 5) -> str:
    """Slerp between two x_T vectors, denoise each -> assets/interpolation.png

    All n_steps are denoised in ONE batched sampler call, so this costs one
    1000-step loop, not nine.
    """
    from sample import load_model, p_sample_loop

    model, sched, ckpt_d = load_model(ckpt, DEVICE, use_ema)
    c = ckpt_d["unet_config"]
    shape = (1, c["in_channels"], c["image_size"], c["image_size"])

    g = torch.Generator().manual_seed(seed_a)
    a = torch.randn(shape, generator=g)
    g = torch.Generator().manual_seed(seed_b)
    b = torch.randn(shape, generator=g)

    lams = [i / (n_steps - 1) for i in range(n_steps)]
    x_T = torch.cat([slerp(a, b, l) for l in lams])

    x, _ = p_sample_loop(model, sched, x_T.shape, DEVICE, x_T=x_T, seed=0)

    os.makedirs(ASSETS, exist_ok=True)
    out = os.path.join(ASSETS, "interpolation.png")
    _hstack(_tiles(x, upscale)).save(out)
    return out


def save_training_progression(ckpt_paths: list[str], n: int = 8, use_ema: bool = True,
                              seed: int = 3, upscale: int = 4) -> str:
    """One row per checkpoint -> assets/training_progression.png

    Critically, the SAME seed (hence the same x_T and the same per-step noise) is
    used for every row. Otherwise you are comparing four unrelated random draws
    and cannot tell improvement from luck; with a fixed seed you watch the same
    latent resolve into a better and better digit as training proceeds.
    """
    from sample import sample_from_checkpoint

    rows = []
    for p in ckpt_paths:
        x, _ = sample_from_checkpoint(p, n=n, device=DEVICE, use_ema=use_ema, seed=seed)
        rows.append(_hstack(_tiles(x, upscale)))

    os.makedirs(ASSETS, exist_ok=True)
    out = os.path.join(ASSETS, "training_progression.png")
    _vstack(rows, pad=6).save(out)
    return out


def save_ema_comparison(ckpt: str, n: int = 16, seed: int = 5, upscale: int = 4) -> str:
    """Raw weights (top) vs EMA weights (bottom), same x_T -> assets/ema_vs_raw.png

    This is the figure that empirically substantiates the EMA decay choice
    (see notes/phase3_training.md) rather than just asserting it. Worth the two
    extra sampler runs: it is a measured claim about this specific training run.
    """
    from sample import sample_from_checkpoint

    rows = []
    for use_ema in (False, True):
        x, _ = sample_from_checkpoint(ckpt, n=n, device=DEVICE, use_ema=use_ema, seed=seed)
        rows.append(_hstack(_tiles(x, upscale)))

    os.makedirs(ASSETS, exist_ok=True)
    out = os.path.join(ASSETS, "ema_vs_raw.png")
    _vstack(rows, pad=8).save(out)
    return out


if __name__ == "__main__":
    import glob

    p = save_schedule_comparison()
    print(f"forward process (linear vs cosine) -> {p}")

    steps = sorted(glob.glob(os.path.join(CKPTS, "step_*.pt")))
    if not steps:
        print("no training checkpoints yet — run train.py first")
    else:
        final = steps[-1]
        print(f"samples grid + denoising strip -> {save_samples_grid(final)}")
        print(f"interpolation                  -> {save_interpolation(final)}")
        print(f"training progression           -> {save_training_progression(steps)}")
        print(f"ema vs raw                     -> {save_ema_comparison(final)}")
