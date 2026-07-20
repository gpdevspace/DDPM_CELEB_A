"""
Phase 3 — The training loop (L_simple + EMA).

This is paper Algorithm 1, essentially verbatim:

    repeat:
        x_0 ~ q(x_0)                        # a real image
        t   ~ Uniform({1, ..., T})          # one random timestep
        eps ~ N(0, I)                       # one random noise draw
        take a gradient step on
            || eps - eps_theta( sqrt(alpha_bar_t) x_0 + sqrt(1-alpha_bar_t) eps , t ) ||^2

The inner expression is exactly `noise_schedule.q_sample(x0, t, noise=eps)`, so
the whole loss is four lines. Everything else in this file is scaffolding: EMA,
checkpointing, the loss curve, and the measurement machinery that sets the step
count from a real timing rather than a guess.

--- The cost model, restated because it drives every choice here -------------

    total training time = (gradient steps to reach quality) x (cost per step)

T does NOT multiply training cost. Algorithm 1 draws ONE random t per example
per step; T=1000 vs T=250 only changes which pool t is drawn from. Trimming the
t-range would save exactly zero training time. What costs is the NUMBER of
steps, because each step samples one tiny random slice of the joint domain
{images} x {1000 noise levels} x {noise draws} — a high-variance Monte Carlo
signal that needs many steps to average out.

This run is budgeted at 20 minutes of wall clock, which is ~3,900 steps at the
measured 0.308 s/step. See notes/phase3_training.md.

Usage:
    python train.py --mode overfit     # Phase 3a: sanity gate, ~75 s
    python train.py --mode bench       # measure s/step, derive the step count
    python train.py --mode train       # the real run
"""

import argparse
import math
import os
import time

import torch
import torch.nn.functional as F
from tqdm import tqdm

from data import get_dataloader
from noise_schedule import NoiseSchedule
from unet import UNet

# --- config ----------------------------------------------------------------
T = 1000
SCHEDULE = "linear"        # see notes/phase3_training.md for why not cosine
LR = 2e-4
WARMUP_STEPS = 100
GRAD_CLIP = 1.0
BUDGET_SECONDS = 20 * 60   # the hard constraint this whole project is scoped to
EMA_DECAY_CAP = 0.999

ROOT = os.path.dirname(__file__)
CKPT_DIR = os.path.join(ROOT, "checkpoints")
ASSETS = os.path.join(ROOT, "assets")


class EMA:
    """Exponential moving average of the weights — a shadow copy updated as

        theta' <- d * theta' + (1 - d) * theta

    every step. Sampling from the averaged weights is consistently better than
    from the raw ones, because SGD's final iterate is still bouncing around the
    basin it found; the average sits closer to its centre.

    --- Choosing the decay, which is NOT the paper's 0.9999 -----------------

    The averaging window is roughly 1/(1-d) steps. After N steps with constant
    decay d, the weight still resting on the RANDOM INITIALIZATION is exactly
    d^N:

        d = 0.9999  ->  window 10,000  ->  0.9999^3900 = 0.68
        d = 0.999   ->  window  1,000  ->  0.999^3900  = 0.020

    The paper's 0.9999 is correct for its ~800k-step run and catastrophic for
    ours: after our entire budget, ~68% of the EMA weights would still be
    literally torch.randn. Sampling from EMA would return noise and look exactly
    like a total training failure.

    So we use the standard warmup form, which sidesteps the guess entirely:

        d(step) = min(0.999, (1 + step) / (10 + step))

    Note (1+t)/(10+t) = 0.999 only at t = 8,990, so within a ~3,900-step run the
    cap NEVER BINDS — the warmup term is the entire schedule. Early on it
    averages almost everything; by step 3,900 the effective decay is
    3901/3910 = 0.9977, a ~430-step smoothing window. It self-tunes to the run
    length instead of us hard-coding one. The cap is kept so the same line stays
    correct if this is ever run for 50k steps.

    We shadow the full state_dict rather than just parameters() so buffers come
    along, but only FLOATING-POINT entries are averaged — integer buffers (e.g.
    counters) must be copied, since averaging them is meaningless and would
    error on the dtype anyway.
    """

    def __init__(self, model: torch.nn.Module, decay_cap: float = EMA_DECAY_CAP):
        self.decay_cap = decay_cap
        self.shadow = {
            k: v.detach().clone()
            for k, v in model.state_dict().items()
        }
        self._backup = None

    def decay_at(self, step: int) -> float:
        return min(self.decay_cap, (1 + step) / (10 + step))

    @torch.no_grad()
    def update(self, model: torch.nn.Module, step: int):
        d = self.decay_at(step)
        for k, v in model.state_dict().items():
            s = self.shadow[k]
            if s.is_floating_point():
                s.mul_(d).add_(v.detach(), alpha=1.0 - d)
            else:
                s.copy_(v)          # integer buffers: copy, never average

    def copy_to(self, model: torch.nn.Module):
        """Swap EMA weights into the model, stashing the raw ones."""
        self._backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow)

    def restore(self, model: torch.nn.Module):
        """Put the raw weights back after sampling."""
        if self._backup is not None:
            model.load_state_dict(self._backup)
            self._backup = None


def build(device: str, schedule: str = SCHEDULE, **unet_kwargs):
    model = UNet(**unet_kwargs).to(device)
    sched = NoiseSchedule(T=T, schedule=schedule, device=device)
    return model, sched


def loss_fn(model, sched, x0: torch.Tensor) -> torch.Tensor:
    """L_simple for one batch — paper Eq. 14 / Algorithm 1 lines 3-5."""
    B = x0.shape[0]
    t = torch.randint(0, sched.T, (B,), device=x0.device)   # one random t per image
    eps = torch.randn_like(x0)                              # the regression TARGET
    xt = sched.q_sample(x0, t, noise=eps)                   # Eq. 4, one shot
    return F.mse_loss(model(xt, t), eps)


def lr_at(step: int) -> float:
    """Linear warmup, then constant. No decay — the EMA already provides the
    end-of-run averaging that an LR schedule would otherwise be doing. Warmup is
    cheap insurance: one early loss spike can eat a noticeable slice of a run
    this short."""
    return LR * min(1.0, (step + 1) / WARMUP_STEPS)


def infinite(loader):
    """Iterate by STEP count, not epoch count — the budget is measured in steps."""
    while True:
        yield from loader


def save_loss_curve(losses, out_path, window=50):
    """Raw per-step loss plus a moving average.

    Expect: a fast drop and then a noisy plateau. The step-to-step variance is
    NOT a stall — each step draws one random t, and the achievable loss is

        L(t) = SNR(t) * (posterior variance of x_0 given x_t)

    a product of two factors that vanish at OPPOSITE ends. At small t the
    posterior variance is ~0 (x_t is almost x_0); at large t SNR is ~0 and
    x_t ~= eps, so the target is nearly a copy of the input and the model can
    score well with something close to the identity. The loss therefore peaks in
    the MIDDLE of the chain, which is also where the real learning happens.

    Consequence: the absolute value is not a quality metric — MNIST scores low
    partly because 87% of its pixels are constant background. Judge from samples.
    See notes/phase3_training.md 5.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = range(len(losses))
    ma = [
        sum(losses[max(0, i - window + 1): i + 1]) / len(losses[max(0, i - window + 1): i + 1])
        for i in steps
    ]

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=140)
    ax.plot(steps, losses, alpha=0.15, lw=0.7, color="#4C72B0", label="per-step loss")
    ax.plot(steps, ma, lw=1.8, color="#C44E52", label=f"{window}-step moving avg")
    ax.set_xlabel("gradient step")
    ax.set_ylabel(r"$L_{simple}$  =  $\|\epsilon - \epsilon_\theta(x_t,t)\|^2$")
    ax.set_title("DDPM training loss — MNIST 32x32, linear schedule")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def checkpoint_steps(total: int, n: int = 4) -> list[int]:
    """Log-spaced checkpoints, not evenly spaced.

    Almost all the visible change in a diffusion run happens in the first ~20%
    of steps. Evenly spaced checkpoints would spend three of four panels of
    `training_progression.png` on visually indistinguishable late samples.
    """
    lo = math.log10(max(2, total // 16))
    hi = math.log10(total)
    pts = sorted({int(round(10 ** (lo + (hi - lo) * i / (n - 1)))) for i in range(n)})
    pts[-1] = total
    return pts


def run(mode: str, steps: int | None, batch_size: int, subset: int | None,
        schedule: str, device: str):
    torch.manual_seed(0)
    model, sched = build(device, schedule=schedule)
    n_params = sum(p.numel() for p in model.parameters())
    loader = get_dataloader(batch_size=batch_size, subset=subset)
    data = infinite(loader)

    opt = torch.optim.Adam(model.parameters(), lr=LR)
    ema = EMA(model)

    # --- bench mode: measure, then derive the step count -------------------
    if mode == "bench":
        for i in range(15):
            if i == 5:                       # discard MPS lazy kernel compiles
                if device == "mps":
                    torch.mps.synchronize()
                start = time.time()
            x0 = next(data).to(device)
            opt.zero_grad(set_to_none=True)
            loss_fn(model, sched, x0).backward()
            opt.step()
        if device == "mps":
            torch.mps.synchronize()
        per_step = (time.time() - start) / 10
        derived = int(BUDGET_SECONDS / per_step)
        print(f"batch {batch_size}, {n_params:,} params")
        print(f"measured: {per_step:.4f} s/step   {batch_size / per_step:.0f} img/s")
        print(f"budget {BUDGET_SECONDS}s -> {derived} steps "
              f"({derived * batch_size / 60000:.1f} epochs of MNIST)")
        return

    assert steps is not None
    ckpts = checkpoint_steps(steps) if mode == "train" else []
    os.makedirs(CKPT_DIR, exist_ok=True)

    print(f"mode={mode}  steps={steps}  batch={batch_size}  schedule={schedule}  "
          f"params={n_params:,}  device={device}")
    if ckpts:
        print(f"checkpoints at steps: {ckpts}")

    losses = []
    t_start = time.time()
    # mininterval=2.0: tqdm's default redraws ~10x/sec. When stderr is a pipe or
    # a file rather than a terminal that write volume is pure overhead, and if
    # anything downstream is slow to drain it the training loop blocks on the
    # write. Two-second redraws cost nothing and keep the loop GPU-bound.
    pbar = tqdm(range(steps), ncols=100, mininterval=2.0)
    for step in pbar:
        for g in opt.param_groups:
            g["lr"] = lr_at(step)

        x0 = next(data).to(device)
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model, sched, x0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step()
        ema.update(model, step)

        losses.append(loss.item())
        if step % 20 == 0:
            recent = sum(losses[-100:]) / len(losses[-100:])
            pbar.set_postfix(loss=f"{recent:.4f}", ema_d=f"{ema.decay_at(step):.4f}")

        if (step + 1) in ckpts:
            save_ckpt(model, ema, opt, step + 1, schedule, batch_size)

    elapsed = time.time() - t_start
    final = sum(losses[-100:]) / len(losses[-100:])
    print(f"\ndone in {elapsed / 60:.1f} min  ({elapsed / steps:.4f} s/step)")
    print(f"final loss (last 100 steps): {final:.4f}")

    if mode == "overfit":
        save_ckpt(model, ema, opt, steps, schedule, batch_size, name="overfit")
        # The gate: on 64 fixed images the model should drive L_simple far below
        # its random-init value of ~1.0. If it plateaus near 1.0 the model is
        # predicting zero and something is disconnected.
        verdict = "PASS" if final < 0.05 else "FAIL"
        print(f"[3a gate] final loss {final:.4f} < 0.05 ? {verdict}")
    else:
        p = save_loss_curve(losses, os.path.join(ASSETS, "loss_curve.png"))
        print(f"loss curve -> {p}")


def save_ckpt(model, ema, opt, step, schedule, batch_size, name=None):
    path = os.path.join(CKPT_DIR, f"{name or f'step_{step:06d}'}.pt")
    torch.save({
        "step": step,
        "model": model.state_dict(),
        "ema": ema.shadow,
        "opt": opt.state_dict(),
        # Store the architecture so sample.py can rebuild it exactly, rather
        # than trusting that unet.py's defaults are still what they were when
        # this checkpoint was written.
        "unet_config": model.config,
        "schedule": schedule,
        "T": T,
        "batch_size": batch_size,
    }, path)
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["overfit", "bench", "train"], default="train")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--subset", type=int, default=None)
    ap.add_argument("--schedule", default=SCHEDULE, choices=["linear", "cosine"])
    args = ap.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"

    if args.mode == "overfit":
        args.subset = args.subset or 64
        args.batch_size = min(args.batch_size, args.subset)
        args.steps = args.steps or 400

    run(args.mode, args.steps, args.batch_size, args.subset, args.schedule, device)
