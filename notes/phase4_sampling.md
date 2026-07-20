# Phase 4 — Reverse Sampling (Algorithm 2) and the Figures

> Goal of this phase: derive the reverse update from first principles rather than
> copying it, then use it to generate images.

---

## 1. The problem

Training gave us $\boldsymbol\epsilon_\theta(\mathbf{x}_t,t)$. Generation means running
the chain backwards: start at $\mathbf{x}_T\sim\mathcal{N}(\mathbf{0},\mathbf{I})$ and
sample $\mathbf{x}_{t-1}$ from $\mathbf{x}_t$ repeatedly until $\mathbf{x}_0$.

The obstacle: the exact reverse of the forward process,
$q(\mathbf{x}_{t-1}\mid\mathbf{x}_t)$, is **intractable**. Getting it would require
marginalizing over the whole dataset — you would need to know, for a given noisy
image, the distribution of all clean images that could have produced it.

The way out is the observation that the reverse becomes tractable if you *also*
condition on the clean image.

---

## 2. The reverse posterior (paper Eq. 6–7)

Conditioned on $\mathbf{x}_0$, the reverse step is **exactly Gaussian and in closed
form**:

$$
q(\mathbf{x}_{t-1}\mid\mathbf{x}_t,\mathbf{x}_0)
= \mathcal{N}\!\left(\mathbf{x}_{t-1};\ \tilde{\boldsymbol\mu}_t(\mathbf{x}_t,\mathbf{x}_0),\ \tilde\beta_t\mathbf{I}\right)
$$

with (**Eq. 7**)

$$
\tilde{\boldsymbol\mu}_t(\mathbf{x}_t,\mathbf{x}_0)
= \frac{\sqrt{\bar\alpha_{t-1}}\,\beta_t}{1-\bar\alpha_t}\,\mathbf{x}_0
+ \frac{\sqrt{\alpha_t}\,(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}\,\mathbf{x}_t,
\qquad
\tilde\beta_t = \frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\,\beta_t
$$

**Where this comes from.** Apply Bayes' rule,

$$
q(\mathbf{x}_{t-1}\mid\mathbf{x}_t,\mathbf{x}_0) = \frac{q(\mathbf{x}_t\mid\mathbf{x}_{t-1})\,q(\mathbf{x}_{t-1}\mid\mathbf{x}_0)}{q(\mathbf{x}_t\mid\mathbf{x}_0)}
$$

All three factors on the right are known Gaussians — the first from the forward
definition (Eq. 2), the other two from the Eq. 4 closed form. Multiplying Gaussian
densities means adding the quadratic forms in their exponents; collecting terms in
$\mathbf{x}_{t-1}$ gives another quadratic, i.e. another Gaussian, and completing the
square yields exactly the mean and variance above. No approximation is involved —
this is an identity.

Read $\tilde{\boldsymbol\mu}_t$ as a **weighted average of where you are
($\mathbf{x}_t$) and where you are going ($\mathbf{x}_0$)**, with the weights sliding
from "mostly $\mathbf{x}_t$" at large $t$ toward "mostly $\mathbf{x}_0$" at small $t$.

---

## 3. From the posterior to Algorithm 2

The catch is obvious: $\tilde{\boldsymbol\mu}_t$ needs $\mathbf{x}_0$, which at
sampling time is precisely the thing we do not have.

**The substitution.** Rearranging Eq. 4 expresses $\mathbf{x}_0$ in terms of the noise:

$$
\mathbf{x}_0 = \frac{1}{\sqrt{\bar\alpha_t}}\left(\mathbf{x}_t - \sqrt{1-\bar\alpha_t}\,\boldsymbol\epsilon\right)
$$

We do not know $\boldsymbol\epsilon$ either — but that is exactly what the network was
trained to predict. Substituting $\boldsymbol\epsilon\to\boldsymbol\epsilon_\theta(\mathbf{x}_t,t)$
and simplifying collapses the two terms of Eq. 7 into one (**paper Eq. 11**):

$$
\boldsymbol\mu_\theta(\mathbf{x}_t,t) = \frac{1}{\sqrt{\alpha_t}}\left(\mathbf{x}_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\boldsymbol\epsilon_\theta(\mathbf{x}_t,t)\right)
$$

which is **Algorithm 2, line 4**:

$$
\mathbf{x}_{t-1} = \frac{1}{\sqrt{\alpha_t}}\left(\mathbf{x}_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\boldsymbol\epsilon_\theta(\mathbf{x}_t,t)\right) + \sigma_t\mathbf{z},
\qquad \mathbf{z}\sim\mathcal{N}(\mathbf{0},\mathbf{I}),\ \mathbf{z}=\mathbf{0}\text{ at }t=0
$$

Each step: **estimate the noise, subtract a calibrated fraction of it, rescale, add a
little fresh noise back.** The last part is not a mistake — see §4.

$\mathbf{z}=\mathbf{0}$ on the final step because there is no further denoising to do;
adding noise to the returned image would only degrade it.

---

## 4. $\sigma_t^2 = \beta_t$ versus $\tilde\beta_t$

The paper tries both and reports **similar sample quality** (Sec. 3.2). They are the
two natural extremes, and the reason is worth stating:

- $\sigma_t^2 = \tilde\beta_t = \frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t$ is the
  true posterior variance **when $\mathbf{x}_0$ is known exactly** — optimal if the data
  were a single point (zero entropy).
- $\sigma_t^2 = \beta_t$ is the right variance for the opposite extreme, where
  $\mathbf{x}_0$ is drawn from a maximally spread distribution.

Real data sits between, so the two bracket the correct answer. Since
$\bar\alpha_{t-1}\to\bar\alpha_t$ as $t$ grows, the ratio $\to 1$ and the two choices
**converge for most of the chain**; they differ only near $t=0$, where the added noise
is small anyway. We use $\sigma_t^2=\beta_t$ (the simpler choice, and the paper's
default). Improved DDPM later showed that *learning* the variance is what actually
helps, particularly for likelihood and for few-step sampling.

### Why we add noise back at all

If the model were a perfect denoiser you might expect to just take the mean. Doing so
gives a deterministic map from $\mathbf{x}_T$ to one image, collapsing the diversity of
the generative distribution — the model would produce essentially one blurred
"average" digit per starting point rather than sampling from $p(\mathbf{x}_0)$. The
injected $\sigma_t\mathbf{z}$ is what makes this a *sampler* rather than an optimizer.
(Deterministic sampling *is* useful — that is DDIM — but it requires a different
derivation, not simply dropping $\mathbf{z}$.)

---

## 5. `clip_denoised` — a numerical detail with teeth

`sample.py` defaults to `clip_denoised=True`: at each step we recover the implied clean
image, clamp it to the valid range, and rebuild the mean from the clamped version:

```
x0_hat = (x_t - sqrt(1-ab_t) * eps_theta) / sqrt(ab_t)
x0_hat = clamp(x0_hat, -1, 1)
mean   = posterior mean of Eq. 7 using x0_hat
```

The official DDPM release does this and the paper does not mention it, which makes it
easy to miss.

**Why it matters.** Look at the $1/\sqrt{\bar\alpha_t}$ factor. At large $t$,
$\bar\alpha_t\to 0$, so any error in $\boldsymbol\epsilon_\theta$ is divided by a
vanishing number and blown up. Our own Phase-1 measurement gives
$\bar\alpha_{999} = 4.04\times10^{-5}$ for the linear schedule, so
$1/\sqrt{\bar\alpha_{999}} \approx 157$. An undertrained 3,800-step model has real
error to amplify. Clamping asserts the one thing we know for certain — the answer is
an image, and images live in $[-1,1]$ — and stops that amplified error from
propagating down the chain.

### The same factor is why we chose the linear schedule

Algorithm 2's leading coefficient is $1/\sqrt{\alpha_t}$, and our Phase-1 table gives
$\beta_T$ for each schedule:

| schedule | $\beta_T$ | $\alpha_T$ | $1/\sqrt{\alpha_T}$ at the first reverse step |
|---|---|---|---|
| linear | 0.020 | 0.980 | **1.01** — inert |
| cosine | 0.999 | 0.001 | **≈ 31.6** — a 32× amplifier |

Cosine allocates signal better across timesteps (Phase 1, §3), which is a real
advantage for *training*. But it puts a ~32× multiplier on the very first reverse step,
where the model is at its least reliable. With a well-trained model that is survivable;
with 3,800 steps it is an unnecessary risk, and it would make "are my digits bad
because of the sampler or the training?" an open question during debugging.

So: **linear for the real run**, reversing the master plan's original lean toward
cosine. Cosine remains implemented and one flag away. This is a case where the
paper-faithful choice and the robust choice happened to coincide.

---

## 6. Interpolation, and why slerp rather than lerp

`interpolation.png` interpolates between two starting noise vectors
$\mathbf{x}_T^{(a)}, \mathbf{x}_T^{(b)}$ and denoises each intermediate. Because the
whole reverse chain is (given fixed $\mathbf{z}$) a smooth function of $\mathbf{x}_T$,
a smooth path in noise space yields a smooth *semantic* morph in image space.

**The path must be spherical, not linear.** In $D = 32\times32 = 1024$ dimensions:

- A draw from $\mathcal{N}(\mathbf{0},\mathbf{I})$ has squared norm $\sim\chi^2_D$, so
  its norm concentrates sharply around $\sqrt{D} = 32$, with standard deviation
  $\approx 1/\sqrt{2} \approx 0.71$. Gaussian mass in high dimension lives on a **thin
  shell** — the *typical set* — not in a filled ball. The origin is the mode of the
  density but has essentially zero probability mass near it.
- Two independent draws are nearly orthogonal ($\omega\approx\pi/2$).
- So the **lerp midpoint** has norm $\approx 32/\sqrt{2} = 22.6$ — about **13 standard
  deviations** below the shell.

The model has never seen an input at that scale. Feeding it one produces washed-out,
low-contrast mush in the middle of the strip. Slerp,

$$
\mathbf{z}_\lambda = \frac{\sin((1-\lambda)\omega)}{\sin\omega}\mathbf{z}_a + \frac{\sin(\lambda\omega)}{\sin\omega}\mathbf{z}_b
$$

travels *along* the shell at constant norm, so every intermediate point is a plausible
$\mathbf{x}_T$. `visualize.slerp` falls back to lerp when $\sin\omega\approx 0$
(near-parallel endpoints), where the spherical formula is degenerate.

This is a good example of a high-dimensional geometric fact having a directly visible
consequence in a figure.

---

## 7. Cost — the asymmetry with training

Sampling is **$T$ sequential model evaluations per image**, and they cannot be
parallelized across $t$: each step needs the previous step's output. This is the exact
mirror of the training story in Phase 3 — $T$ does not appear in training cost at all,
and appears linearly in sampling cost.

Measured here: 1000 steps for a batch of 8 took **~5 seconds** (≈194 sampler
iterations/sec), and batching is nearly free — a batch of 64 costs little more than a
batch of 8, since the GPU is underutilized at small batch. Every figure in `assets/`
was regenerated from scratch in **under 3 minutes total**.

Note the contrast with the plan's original estimate of ~9 minutes for the same figures:
that estimate assumed sampling scales with batch size, and it does not here, because the
GPU is nowhere near saturated at these batch sizes. Sampling is cheap in this project,
and *would not be* for a 512×512 model — which is exactly what motivates DDIM and the
whole few-step-sampler literature.

Implementation note: `p_sample_loop` takes `record_every` rather than returning the
whole trajectory. A full 1000-frame trajectory at batch 64 is
$1000\times64\times1024\times4 = 262$ MB held on the device to render ~12 frames.

---

## 8. The figures, and one choice worth explaining in each

| figure | the non-obvious choice |
|---|---|
| `samples_grid.png` | — |
| `denoising_strip.png` | Frames are spaced **non-uniformly in $t$**, dense near $t=0$. Essentially nothing visible changes between $t=999$ and $t=600$; all structure emerges in the last ~200 steps. A uniformly spaced strip would be 8 frames of static and 3 interesting ones. Reuses the trajectory from the grid run, so it costs nothing extra. |
| `interpolation.png` | Slerp, not lerp (§6). All 9 frames denoised in one batched call. |
| `training_progression.png` | **Same seed for every row**, so you watch one latent resolve better and better, rather than comparing four unrelated draws where improvement is indistinguishable from luck. Checkpoints are **log-spaced**, because nearly all visible change happens in the first ~20% of steps. |
| `ema_vs_raw.png` | Same $\mathbf{x}_T$ for both rows. Empirically substantiates the Phase-3 EMA decay analysis instead of just asserting it. |
| `loss_curve.png` | Moving average over raw per-step loss — see Phase 3 §5 on why the raw curve looks alarming and isn't. |

---

## 9. Understanding checkpoints

| # | Check | Result |
|---|-------|--------|
| 1 | Generated samples are clearly digits | ✅ `samples_grid.png` — 64/64 legible, all classes represented |
| 2 | Denoising strip transitions smoothly noise → digit | ✅ `denoising_strip.png` |
| 3 | Interpolation morphs smoothly, no hard jumps | ⚠️ **partially** — see below |
| 4 | Reverse sampling from the 3a overfit checkpoint reproduces training images | ✅ passed at 400 steps |

### Checkpoint 3 passes only partially, and the reason is instructive

`interpolation.png` runs 4 → 5 → 7 → 5 → 7 → 3 → 9 → 3 → 0. Every frame is a **clean,
valid, high-contrast digit** — precisely what §6 predicts slerp buys, and direct evidence
that the spherical path works: a lerp path would have produced washed-out mush in the
middle frames. On that count it passes cleanly.

But it does **not** morph smoothly. It jumps between digit classes.

That is a property of the data, not a bug in the sampler. MNIST's distribution is
sharply **multi-modal and discrete**: there is no valid image halfway between a 4 and a
5. A continuous path through noise space must therefore cross basin boundaries, and at
each crossing the decoded output snaps from one mode to the next. Smooth semantic
morphing is what you get when the target distribution is itself a comparatively
*continuous* manifold — where the attributes being interpolated vary continuously rather
than categorically.

So the honest reading: **the interpolation demonstrates that the latent space is
well-formed** — every point along the geodesic decodes to a valid sample, with no
degenerate regions — **without demonstrating semantic continuity**, because this
distribution has none to demonstrate. A criterion phrased as "morphs smoothly, no hard
jumps" is really a claim about the dataset, not about the sampler, and it is worth being
precise about which of the two a figure is actually evidence for.

Two ways to expose intermediate structure, neither run here: interpolate between two
$\mathbf{x}_T$ that decode to the *same* class, so the path stays inside one basin; or
use many more steps, so each crossing resolves into brief in-between shapes rather than
a jump.

---

## 10. Where this goes next

- **DDIM** (Song 2020) — a non-Markovian reverse process that is deterministic and
  needs ~50 steps instead of 1000. Deliberately *not* implemented here: it is a
  different paper, and mixing it in would muddy the "this is Ho et al. 2020" claim.
- **Learned variances** (Improved DDPM) — makes few-step sampling work properly.
- **Latent Diffusion** (Rombach 2022) — the same machinery relocated into a compressed
  latent space; the bridge back to the JEPA-style latent-prediction work.
- **Diffusion Forcing** (Chen 2024) — sequence rollout, which is what a world model
  actually needs.
