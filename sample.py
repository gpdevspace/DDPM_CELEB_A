"""
Phase 4 — Reverse sampling (paper Algorithm 2).

Training taught eps_theta(x_t, t) to name the noise in a noised image. Sampling
runs that knowledge backwards: start from pure noise x_T ~ N(0, I) and remove a
little of it at a time, T times, until an image falls out.

The update (paper Algorithm 2, line 4):

    x_{t-1} = 1/sqrt(alpha_t) * ( x_t - beta_t/sqrt(1-alpha_bar_t) * eps_theta(x_t,t) )
              + sigma_t * z ,     z ~ N(0,I), and z = 0 at t = 0

This is the posterior mean of q(x_{t-1} | x_t, x_0) with the unknown x_0
replaced by what eps_theta implies it is. Derivation in
notes/phase4_sampling.md.

--- Two things this file does that Algorithm 2 as printed does not -----------

1. `clip_denoised` (default True). We recover the implied clean image, clamp it
   to the valid pixel range [-1, 1], and rebuild the mean from the clamped
   version. The official DDPM release does this. It matters most at large t,
   where sqrt(alpha_bar_t) is tiny and dividing by it amplifies any error in
   eps_theta enormously. An undertrained model has plenty of error to amplify.

2. `record_every` rather than "return the whole trajectory". A full 1000-frame
   trajectory at batch 64 is 1000*64*1024*4 bytes = 262 MB held on the device,
   to render maybe 12 frames. We keep every Nth frame, on the CPU.

Sampling is the expensive half of DDPM: T=1000 SEQUENTIAL model evaluations per
image, none of which can be parallelized away (each step needs the previous
one's output). Training cost is independent of T; sampling cost is linear in it.
"""

import argparse
import os

import torch

from noise_schedule import NoiseSchedule
from unet import UNet

ROOT = os.path.dirname(__file__)


@torch.no_grad()
def p_sample_loop(
    model,
    sched: NoiseSchedule,
    shape: tuple,
    device: str,
    record_every: int | None = None,
    clip_denoised: bool = True,
    seed: int | None = None,
    x_T: torch.Tensor | None = None,
    progress: bool = True,
):
    """Run the full reverse chain. Returns (final_image, frames_or_None).

    Args:
        shape:         (B, C, H, W) of the batch to generate.
        record_every:  if set, keep a CPU copy of x_t every N steps as
                       (t, tensor) pairs (for the denoising strip).
        clip_denoised: clamp the implied x_0 to [-1, 1] at every step.
        seed:          seeds BOTH the initial x_T and the per-step noise z.
        x_T:           supply your own starting noise (used by interpolation,
                       where the whole point is controlling x_T).
    """
    model.eval()
    if seed is not None:
        torch.manual_seed(seed)

    x = torch.randn(shape, device=device) if x_T is None else x_T.to(device)

    # alpha_bar_{t-1}, with alpha_bar_{-1} := 1 (at t=0 there is nothing left to
    # undo, so the "previous" state is the clean image itself).
    alphas_bar_prev = torch.cat([
        torch.ones(1, device=sched.alphas_bar.device), sched.alphas_bar[:-1]
    ])

    frames = [] if record_every else None
    steps = range(sched.T - 1, -1, -1)
    if progress:
        from tqdm import tqdm
        steps = tqdm(steps, ncols=90, desc="sampling")

    for t in steps:
        t_batch = torch.full((shape[0],), t, device=device, dtype=torch.long)

        beta_t = sched.betas[t]
        alpha_t = sched.alphas[t]
        ab_t = sched.alphas_bar[t]
        ab_prev = alphas_bar_prev[t]

        eps = model(x, t_batch)

        if clip_denoised:
            # Recover the clean image this eps implies (Eq. 4, rearranged)...
            x0 = (x - torch.sqrt(1.0 - ab_t) * eps) / torch.sqrt(ab_t)
            x0 = x0.clamp(-1.0, 1.0)          # ...and force it to be a real image.
            # Posterior mean of q(x_{t-1} | x_t, x_0), paper Eq. 7.
            mean = (
                torch.sqrt(ab_prev) * beta_t / (1.0 - ab_t) * x0
                + torch.sqrt(alpha_t) * (1.0 - ab_prev) / (1.0 - ab_t) * x
            )
        else:
            # Algorithm 2 exactly as printed — algebraically the same thing when
            # x0 needs no clamping.
            mean = (x - beta_t / torch.sqrt(1.0 - ab_t) * eps) / torch.sqrt(alpha_t)

        if t > 0:
            # sigma_t^2 = beta_t. The paper also tries the true posterior
            # variance beta_tilde_t = beta_t * (1-ab_prev)/(1-ab_t) and reports
            # comparable sample quality; the two coincide as t grows, and they
            # bracket the correct answer for the two extremes of how much
            # entropy x_0 itself carries. See notes/phase4_sampling.md.
            x = mean + torch.sqrt(beta_t) * torch.randn_like(x)
        else:
            x = mean                          # no noise on the final step

        if record_every and (t % record_every == 0 or t == 0):
            # Store (t, frame) rather than a bare list: the denoising strip picks
            # frames by timestep, and inferring t from a list index is exactly
            # the kind of off-by-one that silently mislabels a figure.
            frames.append((t, x.detach().cpu().clone()))

    return x, frames


def load_model(ckpt_path: str, device: str, use_ema: bool = True):
    """Rebuild the exact architecture the checkpoint was trained with.

    We read `unet_config` from the checkpoint rather than calling UNet() and
    trusting today's defaults. If a default ever changes, the defaults path
    would either crash or — much worse — partially load and silently give you a
    different model than the one that produced the weights.
    """
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = UNet(**ckpt["unet_config"]).to(device)
    model.load_state_dict(ckpt["ema"] if use_ema else ckpt["model"])
    model.eval()
    sched = NoiseSchedule(T=ckpt["T"], schedule=ckpt["schedule"], device=device)
    return model, sched, ckpt


def sample_from_checkpoint(ckpt_path: str, n: int = 8, device: str = "mps",
                           use_ema: bool = True, **kwargs):
    model, sched, ckpt = load_model(ckpt_path, device, use_ema)
    c = ckpt["unet_config"]
    shape = (n, c["in_channels"], c["image_size"], c["image_size"])
    return p_sample_loop(model, sched, shape, device, **kwargs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "checkpoints", "overfit.pt"))
    ap.add_argument("-n", type=int, default=8)
    ap.add_argument("--raw", action="store_true", help="use raw weights, not EMA")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    x, _ = sample_from_checkpoint(args.ckpt, n=args.n, device=device,
                                  use_ema=not args.raw, seed=args.seed)
    print(f"\nsamples: {tuple(x.shape)}")
    print(f"mean {x.mean():.4f}  std {x.std():.4f}  "
          f"min {x.min():.3f}  max {x.max():.3f}")
    print(f"finite: {bool(torch.isfinite(x).all())}")

    from data import to_pil
    from visualize import _hstack, ASSETS
    os.makedirs(ASSETS, exist_ok=True)
    strip = _hstack([to_pil(im).resize((128, 128)) for im in x])
    out = os.path.join(ASSETS, "_sample_check.png")
    strip.save(out)
    print(f"-> {out}")
