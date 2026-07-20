# DDPM From Scratch

A from-zero reimplementation of **Ho, Jain & Abbeel (2020), *Denoising Diffusion
Probabilistic Models***, trained on MNIST at 32×32 on an Apple M5 laptop (MPS, fp32).

No diffusers, no pretrained weights, no reference implementation — the forward process,
the U-Net, the training loop, and the reverse sampler are all derived from the paper and
written here. The point of the project is **understanding**, so each phase ships a note in
`notes/` that derives the math in the paper's own notation and justifies every design
choice.

**Constraint that shaped everything: total training time under 20 minutes.**

---

## Results

| | |
|---|---|
| ![denoising](assets/denoising_strip.png) | one sample, reverse chain from $t{=}999$ to $t{=}0$ |
| ![samples](assets/samples_grid.png) | unconditional samples from the EMA weights |
| ![interpolation](assets/interpolation.png) | slerp between two $\mathbf{x}_T$ vectors |
| ![loss](assets/loss_curve.png) | $L_\text{simple}$ over 3,800 gradient steps |

Also: `assets/training_progression.png` (same latent, four checkpoints),
`assets/ema_vs_raw.png` (EMA vs raw weights on the same $\mathbf{x}_T$),
`assets/forward_process.png` (linear vs cosine noising).

---

## The numbers

| | |
|---|---|
| Model | 3.6M-param U-Net, 32→16→8, one self-attention layer at 16×16 |
| Schedule | linear, $\beta_1{=}10^{-4} \to \beta_T{=}0.02$, $T{=}1000$ |
| Training | 3,800 steps, batch 128 (≈8.1 epochs), Adam 2e-4, **19.9 min** |
| Throughput | 0.3148 s/step measured, ~407 img/s (MPS, fp32) |
| Final loss | 1.00 → 0.0183 |
| Sampling | 1000 sequential evals; ~5 s for a batch of 8; all figures in <3 min |

All 64 samples in the grid are legible digits, with every class represented and no mode
collapse. Reproduced end to end on one laptop in under half an hour including figures.

---

## Layout

```
noise_schedule.py   forward process: betas (linear + cosine), alpha_bar, q_sample
data.py             MNIST -> pad 28->32 -> [-1,1]
unet.py             eps_theta(x_t, t), config-driven depth
train.py            Algorithm 1 (L_simple) + EMA + checkpoints
sample.py           Algorithm 2 reverse loop
visualize.py        all figures
tests_roundtrip.py  checkpoint save/load equivalence
notes/              the actual content — derivations, one per phase
```

```bash
uv venv --python 3.12 .venv && uv pip install -r requirements.txt
.venv/bin/python train.py --mode overfit   # 1-min sanity gate
.venv/bin/python train.py --mode bench     # measure s/step, derive step count
.venv/bin/python train.py --mode train --steps 3800
.venv/bin/python visualize.py              # regenerate every figure
```

---

## Things worth reading the notes for

These are the parts that were genuinely non-obvious, and each is written up where it
belongs:

- **The EMA decay is not copyable from the paper.** At the paper's 0.9999 over a
  3,800-step run, $0.9999^{3800}=0.68$ of the EMA weights would still be the random
  initialization — sampling from EMA would return pure noise and look exactly like a
  catastrophic training failure. Decay must be chosen relative to run length.
  (`notes/phase3_training.md` §3)

- **The loss is smallest at *both* ends of the chain.** $L(t) = \mathrm{SNR}(t)\times$
  (posterior variance of $\mathbf{x}_0$), a product of two terms that vanish at opposite
  extremes. The tempting reading — "at large $t$ there's nothing to condition on, so loss
  → 1.0" — is wrong: at large $t$, $\mathbf{x}_t\approx\boldsymbol\epsilon$, so the target
  is nearly a copy of the input. (`notes/phase3_training.md` §5)

- **Config matched by equality against a derived quantity is a silent-failure
  generator.** `attn_resolutions=(16,)` would have silently vanished at native 28×28
  MNIST (stages 28→14→7), removing the model's only global-context mechanism with no
  error. Hence padding to 32, plus an assertion. (`notes/phase2_unet.md` §6.3)

- **A test that cannot fail is worse than no test.** The Phase-2 time-conditioning check
  compared outputs at $t{=}0$ and $t{=}999$ — but the zero-initialized head makes the
  network output exactly zero for every input at init, so it reported a difference of
  `0.000000` regardless of whether the time embedding was wired in at all.
  (`notes/phase2_unet.md` §7.1)

- **Slerp, not lerp, between noise vectors.** In 1024 dimensions Gaussian mass lives on a
  thin shell of radius $\sqrt{D}=32$; the lerp midpoint of two near-orthogonal draws has
  norm 22.6, roughly 13σ off that shell, in a region the model has never seen.
  (`notes/phase4_sampling.md` §6)

- **$T$ does not multiply training cost, only sampling cost.** Algorithm 1 draws one
  random $t$ per example per step. This asymmetry is the most useful thing to understand
  about diffusion economics. (`notes/phase3_training.md` §2)

- **A slowdown measured on a busy machine is not a measurement of the machine.** A run
  that came in 55% slower than benchmark was confidently diagnosed as thermal
  throttling. It was not: a competing GPU job and the laptop going to sleep (which
  suspends the process while wall-clock keeps ticking) accounted for all of it. A clean
  run reproduced the benchmark to within 2%. The write-up keeps the wrong conclusion and
  what falsified it, because the failure mode — a plausible mechanism arriving as a
  ready-made explanation for one confounded number — is the interesting part.
  (`notes/phase3_training.md` §2.1)

---

## Scope

The whole project is built to a hard constraint: **total training time under 20
minutes** on one laptop. That is ~3,800 gradient steps, and every design decision here
follows from it — MNIST at 32×32, a 3.6M-parameter U-Net, dropout off, an EMA decay
sized to the run length rather than copied from the paper.

The point is to reproduce and understand the *mechanism*, not to compete on sample
quality. Everything in the 2020 paper that matters to that mechanism is implemented:
both noise schedules, the closed-form forward jump, $L_\text{simple}$, EMA, and the full
Algorithm 2 reverse chain. Deliberately out of scope: DDIM and other few-step samplers,
learned variances, classifier-free guidance, and any deployment layer.

## Next

Latent Diffusion (Rombach 2022) → Diffusion Forcing (Chen 2024). DDIM and a
linear-vs-cosine comparison figure are natural extensions of this code; both are
deliberately out of scope here, since this is a reimplementation of the 2020 paper.
