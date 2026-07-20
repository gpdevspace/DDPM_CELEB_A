# Phase 1 — The Forward Process

> Goal of this phase: understand, with no neural network involved, exactly how a
> clean digit is turned into pure Gaussian noise — and why we can do it in a single
> step instead of simulating 1000 tiny steps.

Notation follows Ho, Jain & Abbeel (2020) directly: bold symbols ($\mathbf{x}_t$,
$\boldsymbol{\epsilon}$) are vectors/tensors, non-bold ($\beta_t$, $\alpha_t$,
$\bar\alpha_t$) are scalars, $\mathcal{N}(\cdot;\boldsymbol\mu,\boldsymbol\Sigma)$
is a Gaussian density with the given mean and covariance.

| Symbol | Meaning | Code (`noise_schedule.py`) |
|---|---|---|
| $\mathbf{x}_0$ | a real image | `x0` |
| $\mathbf{x}_t$ | image after $t$ forward-noising steps | `xt` |
| $\beta_t$ | variance added at step $t$ (fixed schedule) | `betas` |
| $\alpha_t := 1-\beta_t$ | fraction of signal kept at step $t$ | `alphas` |
| $\bar\alpha_t := \prod_{s=1}^{t}\alpha_s$ | fraction of signal kept from $0$ to $t$ | `alphas_bar` |
| $\boldsymbol\epsilon$ | standard Gaussian noise | `noise` |
| $T$ | total diffusion steps | `T` (1000) |

---

## 1. What the forward process *is*

DDPM defines a fixed **forward (diffusion) process** — a Markov chain that
gradually adds Gaussian noise to data according to the variance schedule
$\beta_1,\ldots,\beta_T$:

$$
q(\mathbf{x}_{1:T}\mid\mathbf{x}_0) := \prod_{t=1}^{T} q(\mathbf{x}_t\mid\mathbf{x}_{t-1})
$$

with each single step defined as **(paper Eq. 2)**:

$$
q(\mathbf{x}_t\mid\mathbf{x}_{t-1}) := \mathcal{N}\!\left(\mathbf{x}_t;\ \sqrt{1-\beta_t}\,\mathbf{x}_{t-1},\ \beta_t\mathbf{I}\right)
$$

Read this as: to go one step forward, **shrink the current image** by
$\sqrt{1-\beta_t}$ and **add noise** with variance $\beta_t\mathbf{I}$. The
$\beta_t$ are the *variance schedule* — fixed in advance, never learned.

- Shrinking keeps the total variance from exploding as we keep adding noise.
- $\beta_t$ is tiny early (little noise) and larger later (lots of noise).

**Linear schedule (this repo, matching the paper):** $\beta_1 = 10^{-4}$, linearly
up to $\beta_T = 0.02$.

**A note on image resolution and dataset:** everything in this file
($q_{\text{sample}}$, $\bar\alpha_t$, the schedule) is completely
resolution- and channel-independent — it operates on whatever tensor shape
$\mathbf{x}_0$ happens to be.

The target is **MNIST at 32×32, grayscale**, chosen against a hard budget of
**20 minutes total training time** on this machine (~3,800 gradient steps). Ten
classes of high-contrast strokes on a uniform background genuinely converges in that
budget, and exercises every mechanism in the paper.

MNIST is natively 28×28 and is **zero-padded** to 32×32, not resized. The reason is
worth knowing: `unet.py` places its single self-attention layer by *absolute* spatial
size (16×16), and at 28×28 the U-Net stages would run 28→14→7 — never touching 16, so
attention would be **silently dropped**. Padding keeps the architecture, and every
claim about it in `notes/phase2_unet.md`, exactly true. See `data.py`.

---

## 2. The key trick: jumping to any step in one shot (Eq. 4)

Simulating 1000 steps for every training example would be absurdly slow. We
don't have to. Define, as above:

$$
\alpha_t := 1-\beta_t, \qquad \bar\alpha_t := \prod_{s=1}^{t}\alpha_s
$$

Then the marginal — the distribution of $\mathbf{x}_t$ given only the original
$\mathbf{x}_0$ — has a **closed form (paper Eq. 4)**:

$$
q(\mathbf{x}_t\mid\mathbf{x}_0) = \mathcal{N}\!\left(\mathbf{x}_t;\ \sqrt{\bar\alpha_t}\,\mathbf{x}_0,\ (1-\bar\alpha_t)\mathbf{I}\right)
$$

Using the reparameterization trick, we can sample it directly:

$$
\mathbf{x}_t = \sqrt{\bar\alpha_t}\,\mathbf{x}_0 + \sqrt{1-\bar\alpha_t}\,\boldsymbol\epsilon, \qquad \boldsymbol\epsilon\sim\mathcal{N}(\mathbf{0},\mathbf{I})
$$

This is the single line at the heart of `noise_schedule.q_sample()`.

### Why does this hold? (sketch of the derivation)

Apply one step to a sample and write it with the reparameterization trick:

$$
\mathbf{x}_t = \sqrt{\alpha_t}\,\mathbf{x}_{t-1} + \sqrt{1-\alpha_t}\,\boldsymbol\epsilon_{t-1}
$$

Substitute $\mathbf{x}_{t-1}$ in terms of $\mathbf{x}_{t-2}$, and so on. Two facts
make it collapse:

1. **Scales multiply.** The coefficient in front of $\mathbf{x}_0$ after $t$
   steps is $\sqrt{\alpha_t}\sqrt{\alpha_{t-1}}\cdots\sqrt{\alpha_1} = \sqrt{\bar\alpha_t}$.
2. **Sum of independent Gaussians is Gaussian.** All the injected noise terms
   are independent zero-mean Gaussians; their weighted sum is a single Gaussian.
   Its variance works out (using $\alpha_t = 1-\beta_t$ and telescoping) to
   exactly $1-\bar\alpha_t$.

So $\mathbf{x}_t$ is Gaussian with mean $\sqrt{\bar\alpha_t}\,\mathbf{x}_0$ and
variance $(1-\bar\alpha_t)\mathbf{I}$. $\blacksquare$

The neat consequence: $\left(\sqrt{\bar\alpha_t}\right)^2 + \left(\sqrt{1-\bar\alpha_t}\right)^2 = 1$.
The image is a variance-preserving mix of "signal" and "noise" that continuously
tilts from all-signal toward all-noise.

---

## 3. Signal-to-noise ratio over time

$\bar\alpha_t$ is exactly "how much of the original image survives at step $t$":

- $\bar\alpha_0 \approx 1$ → $\mathbf{x}_0$ basically unchanged.
- $\bar\alpha_T \approx 0$ → $\mathbf{x}_T \approx \boldsymbol\epsilon$, pure noise, all memory of $\mathbf{x}_0$ gone.
- It is **monotonically decreasing** — signal only ever leaks away, never returns.

A standard derived quantity (used throughout later diffusion literature, not a
named symbol in the original paper itself) makes this concrete — the
signal-to-noise ratio:

$$
\mathrm{SNR}(t) = \frac{\bar\alpha_t}{1-\bar\alpha_t}
$$

which starts enormous and decays smoothly to ~0. The **model's job** (Phases
2–3) is to learn to walk *back up* this ladder — to remove a bit of noise at
each step.

Concrete decay for this repo's linear schedule:

| $t$ | $\bar\alpha_t$ | $\sqrt{\bar\alpha_t}$ (signal) | $\sqrt{1-\bar\alpha_t}$ (noise) | $\mathrm{SNR}(t)$ |
|---|-------------|-------------------|--------------------|-----|
| 0   | 0.99990 | 0.9999 | 0.0100 | 9997 |
| 50  | 0.96995 | 0.9849 | 0.1733 | 32.3 |
| 100 | 0.89514 | 0.9461 | 0.3238 | 8.54 |
| 200 | 0.65635 | 0.8102 | 0.5862 | 1.91 |
| 300 | 0.39401 | 0.6277 | 0.7785 | 0.65 |
| 500 | 0.07780 | 0.2789 | 0.9603 | 0.08 |
| 999 | 0.00004 | 0.0064 | 1.0000 | 0.00 |

Note the crossover: $\mathrm{SNR}(t)\approx 1$ near $t\approx 259$, so the digit
is already mostly gone by the midpoint of the chain. That is a known quirk of
the *linear* schedule at low resolution — it spends many late steps on
near-pure noise.

### The cosine schedule (implemented — `schedule="cosine"`)

*Improved DDPM* (Nichol & Dhariwal, 2021) fixes this by choosing $\bar\alpha_t$
directly instead of the $\beta_t$:

$$
\bar\alpha_t = \frac{f(t)}{f(0)}, \qquad f(t) = \cos\!\left(\frac{t/T + s}{1+s}\cdot\frac{\pi}{2}\right)^{\!2}, \qquad s = 0.008
$$

$$
\beta_t = 1 - \frac{\bar\alpha_t}{\bar\alpha_{t-1}} \qquad \text{(clipped to} \le 0.999\text{)}
$$

See `cosine_beta_schedule()` in `noise_schedule.py`. Everything downstream is
unchanged — we still take the cumulative product to get $\bar\alpha_t$ and call
the same $q_{\text{sample}}$.

Effect, measured on this machine:

| schedule | $\beta_1$ | $\beta_T$ | $\mathrm{SNR}(t)\approx1$ crossover |
|----------|---------|----------|-----------------|
| linear   | $1.0\times10^{-4}$  | $0.020$    | **$t \approx 259$** |
| cosine   | $4.1\times10^{-5}$  | $0.999$    | **$t \approx 496$** |

The cosine curve pushes the crossover out to the true midpoint, so the model
gets meaningful signal across *all* timesteps rather than wasting the back half
on near-pure noise. `assets/forward_process.png` shows both rows on the same
digit (linear top, cosine bottom): the cosine digit stays recognizable much later.

We default to **linear** (faithful to the 2020 paper) but can flip to cosine by
passing `schedule="cosine"` to `NoiseSchedule`. We'll pick the training schedule
in Phase 3.

---

## 4. Why normalize pixels to $[-1, 1]$?

The end state of the forward process is $\mathbf{x}_T \sim \mathcal{N}(\mathbf{0},\mathbf{I})$:
zero mean, unit variance. For the signal+noise mixture
$\sqrt{\bar\alpha_t}\,\mathbf{x}_0 + \sqrt{1-\bar\alpha_t}\,\boldsymbol\epsilon$
to be well-scaled at every intermediate $t$, the data itself must live on that
same scale. So we map pixels $[0,1]\to[-1,1]$ ($x\cdot 2-1$), giving roughly
zero-centered inputs with order-1 magnitude. At sampling time we invert this
($(x+1)/2$) to view images. See `data.build_transform` and `data.to_pil`.

---

## 5. Understanding checkpoints (all must pass before Phase 2)

| # | Check | Where |
|---|-------|-------|
| 1 | A real digit at $t=0,100,\ldots,999$ visibly dissolves to noise | `assets/forward_process.png` |
| 2 | $\bar\alpha_t$ monotonically decreasing; $\approx1$ at start, $\approx0$ at end | `python noise_schedule.py` |
| 3 | $\mathbf{x}_T$ has mean $\approx 0$, std $\approx 1$ (looks like $\mathcal{N}(\mathbf{0},\mathbf{I})$) | `python noise_schedule.py` |
| 4 | $q_{\text{sample}}$ is reproducible under a fixed seed; shapes preserved | `python noise_schedule.py` |

Observed values (this machine, 32×32, linear schedule):

```
alpha_bar[0]  = 0.999900   alpha_bar[-1] = 4.04e-05
monotonically decreasing: True
x_T stats: mean ≈ 0.003, std ≈ 0.999
reproducible: True   shape preserved: True
```

---

## 6. What we deliberately did NOT do yet

- No neural network. Nothing here is trained.
- No reverse process. Going noise → image is Phases 2–4.
- The whole point of Phase 1 is that the forward direction is *pure, fixed
  math* — once $q_{\text{sample}}$ is correct and understood, the rest of DDPM
  is "learn to invert this one step at a time."

**Next (Phase 2):** build the U-Net $\boldsymbol\epsilon_\theta(\mathbf{x}_t, t)$
that predicts the noise $\boldsymbol\epsilon$ we just added — the only learned
component in the entire system.
