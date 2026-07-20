"""
Phase 1 — The forward diffusion process (pure math, no neural network).

The forward process gradually destroys an image by adding Gaussian noise over
T timesteps, following a fixed (non-learned) schedule of variances beta_1..beta_T.

The single most important fact in DDPM is that we never have to run this chain
step by step. Because each step adds Gaussian noise, the marginal distribution
of x_t given the clean image x_0 is *itself* Gaussian, in closed form:

    q(x_t | x_0) = N( x_t ; sqrt(alpha_bar_t) * x_0 , (1 - alpha_bar_t) * I )   (paper Eq. 4)

which, via the reparameterization trick, means we can sample x_t directly:

    x_t = sqrt(alpha_bar_t) * x_0  +  sqrt(1 - alpha_bar_t) * eps ,   eps ~ N(0, I)

where
    alpha_t     = 1 - beta_t
    alpha_bar_t = product_{s=1..t} alpha_s

This file precomputes those schedule quantities once and exposes q_sample(),
the "jump straight to timestep t" operation that the training loop relies on.

See notes/phase1_forward_process.md for the derivation.
"""

import math

import torch


def linear_beta_schedule(T: int, beta_start: float, beta_end: float) -> torch.Tensor:
    """The exact schedule from the DDPM paper: betas increase *linearly* from
    beta_start (1e-4) to beta_end (0.02) across the T timesteps.

    Small betas early -> we add little noise at first (fine detail survives).
    Larger betas late  -> we add lots of noise near the end (image -> pure noise).
    """
    return torch.linspace(beta_start, beta_end, T)


def cosine_beta_schedule(T: int, s: float = 0.008) -> torch.Tensor:
    """The cosine schedule from *Improved DDPM* (Nichol & Dhariwal 2021).

    Instead of choosing betas directly, we choose the *survival curve*
    alpha_bar(t) to follow a shifted cosine, then back out the betas from it:

        alpha_bar(t) = f(t) / f(0),   f(t) = cos( ((t/T + s)/(1 + s)) * pi/2 )^2
        beta_t       = 1 - alpha_bar(t) / alpha_bar(t-1)

    The small offset s = 0.008 stops beta_1 from being exactly 0. Betas are
    clipped to <= 0.999 for numerical safety near t = T.

    Why bother: the linear schedule drives SNR below 1 by ~t=259 (the digit is
    basically gone at the halfway point), wasting the back half of the chain on
    near-pure noise. The cosine curve keeps signal around much longer, so the
    model gets useful gradient signal across *all* timesteps.
    """
    steps = T + 1
    t = torch.linspace(0, T, steps) / T                      # normalized time in [0, 1]
    f = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2      # f(t)
    alphas_bar = f / f[0]                                     # normalize so alpha_bar(0)=1
    betas = 1.0 - alphas_bar[1:] / alphas_bar[:-1]            # T betas from the ratio
    return betas.clamp(max=0.999)


class NoiseSchedule:
    """Holds all fixed forward-process constants and the q_sample() operation.

    Nothing here is learned. These are deterministic functions of the beta
    schedule, computed once at construction and reused every training step.
    """

    def __init__(
        self,
        T: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        schedule: str = "linear",
        device: str = "cpu",
    ):
        self.T = T
        self.device = device
        self.schedule = schedule

        # --- the schedule itself -------------------------------------------
        # betas[t] is the variance of the noise added at step t.  Shape: (T,)
        # Both schedules produce a `betas` vector; everything downstream (alphas,
        # alpha_bar via cumprod, q_sample) is identical regardless of which we use.
        if schedule == "linear":
            self.betas = linear_beta_schedule(T, beta_start, beta_end).to(device)
        elif schedule == "cosine":
            self.betas = cosine_beta_schedule(T).to(device)
        else:
            raise ValueError(f"unknown schedule {schedule!r} (use 'linear' or 'cosine')")

        # alpha_t = 1 - beta_t : the fraction of "signal" kept at each single step.
        self.alphas = 1.0 - self.betas

        # alpha_bar_t = prod_{s<=t} alpha_s : the fraction of signal kept from
        # x_0 all the way to x_t.  This is the key quantity in Eq. 4.
        # cumprod turns the per-step survival rates into a cumulative one.
        self.alphas_bar = torch.cumprod(self.alphas, dim=0)

        # Precompute the two coefficients that appear in q_sample so we don't
        # recompute square roots on every call:
        #   x_t = sqrt(alpha_bar_t) * x_0  +  sqrt(1 - alpha_bar_t) * eps
        self.sqrt_alphas_bar = torch.sqrt(self.alphas_bar)             # signal scale
        self.sqrt_one_minus_alphas_bar = torch.sqrt(1.0 - self.alphas_bar)  # noise scale

    @staticmethod
    def _gather(coeffs: torch.Tensor, t: torch.Tensor, x_shape: torch.Size) -> torch.Tensor:
        """Pick coeffs[t] for a *batch* of timesteps t and reshape so it
        broadcasts against an image tensor of shape (B, C, H, W).

        t has shape (B,)  -> we want (B, 1, 1, 1) so each image in the batch
        gets multiplied by its own scalar coefficient.
        """
        out = coeffs.gather(0, t)                       # (B,)
        return out.reshape(t.shape[0], *([1] * (len(x_shape) - 1)))  # (B,1,1,1)

    def q_sample(
        self,
        x0: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Sample x_t ~ q(x_t | x_0) in one shot (the forward process).

        Args:
            x0:    clean images, shape (B, C, H, W), values in [-1, 1].
            t:     timesteps, integer tensor of shape (B,), each in [0, T-1].
            noise: optional eps ~ N(0, I) of x0's shape. If None we draw it.
                   (Passing it in lets the training loop reuse the *same* eps
                   as the regression target.)

        Returns:
            x_t, same shape as x0.
        """
        if noise is None:
            noise = torch.randn_like(x0)

        # Broadcast the per-sample scalar coefficients to image shape.
        sqrt_ab = self._gather(self.sqrt_alphas_bar, t, x0.shape)
        sqrt_1m_ab = self._gather(self.sqrt_one_minus_alphas_bar, t, x0.shape)

        # The reparameterized sample of Eq. 4.
        return sqrt_ab * x0 + sqrt_1m_ab * noise


if __name__ == "__main__":
    for name in ("linear", "cosine"):
        # A tiny self-check of each schedule's numeric properties (checkpoints #2-#4).
        sched = NoiseSchedule(schedule=name)
        print(f"=== schedule: {name} ===")
        print(f"T = {sched.T}")
        print(f"beta[0]      = {sched.betas[0]:.6f}   beta[-1] = {sched.betas[-1]:.6f}")
        print(f"alpha_bar[0] = {sched.alphas_bar[0]:.6f}  (should be ~1)")
        print(f"alpha_bar[-1]= {sched.alphas_bar[-1]:.6e}  (should be ~0)")

        # alpha_bar must be monotonically decreasing (signal only ever leaks away).
        diffs = sched.alphas_bar[1:] - sched.alphas_bar[:-1]
        print(f"alpha_bar monotonically decreasing: {bool((diffs <= 0).all())}")

        # SNR=1 crossover: the timestep where signal and noise are balanced.
        snr = sched.alphas_bar / (1.0 - sched.alphas_bar)
        cross = int((snr < 1.0).float().argmax())
        print(f"SNR≈1 crossover at t≈{cross}  (higher = signal survives longer)")

        # At large t, x_t should look like standard normal noise (mean~0, std~1).
        x0 = torch.rand(16, 3, 32, 32) * 2 - 1      # fake images in [-1, 1] (target res: 32x32)
        xt = sched.q_sample(x0, torch.full((16,), sched.T - 1, dtype=torch.long))
        print(f"x_T stats: mean = {xt.mean():.4f} (≈0), std = {xt.std():.4f} (≈1)")

        # Reproducibility + shape preservation (checkpoint #4).
        torch.manual_seed(0)
        a = sched.q_sample(x0, torch.full((16,), 500, dtype=torch.long))
        torch.manual_seed(0)
        b = sched.q_sample(x0, torch.full((16,), 500, dtype=torch.long))
        print(f"reproducible: {bool(torch.equal(a, b))}, shape preserved: {a.shape == x0.shape}\n")
