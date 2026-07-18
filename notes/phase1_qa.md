# Phase 1 — Understanding Check (Q&A)

> Five questions testing Phase 1 understanding, worked through one at a time.
> Each entry has a **final answer** (fast-scan reference) and **the journey**
> (the follow-up digging that got there — worth re-reading when a quick glance
> at the final answer doesn't fully bring the intuition back).

---

## Q1 — What does the forward process do, and why is it a Markov chain?

### Final answer

The forward process takes a real image and, over $T$ steps, gradually
corrupts it into noise. Each step does **two** things, not one: it **shrinks**
the current image by $\sqrt{1-\beta_t}$ *and* **adds** fresh Gaussian noise
scaled by $\sqrt{\beta_t}$:

$$
\mathbf{x}_t = \sqrt{1-\beta_t}\,\mathbf{x}_{t-1} + \sqrt{\beta_t}\,\boldsymbol\epsilon_{t-1}
$$

The shrink and the noise are balanced so total variance never grows or
shrinks — it's always exactly 1, just reallocated more and more from "image"
toward "noise" as $t$ increases (this is the *variance-preserving* property).

It's modeled as a **Markov chain** simply because that's the easiest way to
define this kind of process: one simple, local rule (shrink + add noise)
applied to whatever the current state is, with no need to reference the full
history to know what to do next. That's all Markov buys you — a simple local
transition rule. **It does NOT, by itself, let you jump ahead to any $t$** —
that's a separate property, covered in Q2.

### The journey

- **Initial answer** correctly described the noise/schedule mechanism and the
  end state (image → noise), and correctly stated the Markov definition
  (depends only on the immediately previous state). Two gaps:
  1. Missed that the update is shrink *and* add-noise, not just add-noise.
  2. Reasoned that Markov itself is *why* we can skip straight to any $t$ —
     conflating "simple local rule" with "can jump ahead," which are
     different properties.
- **Follow-up dug into**: "if Markov alone doesn't let us skip, then what does?
  And I still see a chain of dependencies even if each step only looks at the
  last one." This is a genuinely sharp catch — worth restating: Markov does
  *not* remove the sequential dependency of *simulating a sample path*
  ($\mathbf{x}_t$ really does need $\mathbf{x}_{t-1}$ to physically generate
  one). What collapses is the *marginal distribution* — the formula for
  "what does $\mathbf{x}_t$ look like *statistically*, given only
  $\mathbf{x}_0$" — and that's a Gaussian-specific fact (Q2), not a
  Markov-specific one.
- **The dye-in-a-container analogy** (built to make this physical, not just
  algebraic): picture a container of water. At each step, first **dilute**
  everything currently in the container (the shrink), *then* **add one fresh
  drop** of dye (the noise). Once a drop is in the container — whether it's
  the original dye ($\mathbf{x}_0$) or a noise drop — it stops being special;
  it just gets diluted along with everything else on every subsequent step.
  The original dye has been in since before step 1, so it survives **every**
  dilution (its coefficient is the full product $\sqrt{\bar\alpha_t}$). The
  very last drop added experiences **zero** further dilution. This single
  picture explains both the Markov-chain mechanics *and*, later, the
  discounted-sum structure in Q2.

---

## Q2 — What lets us jump directly from $\mathbf{x}_0$ to $\mathbf{x}_t$, and what property of Gaussians does the work?

### Final answer

**Sum of independent Gaussians is Gaussian.** Concretely: a linear
combination of independent Gaussian random variables is itself Gaussian, with
variance equal to the sum of the (squared-coefficient-weighted) individual
variances. Because each forward step is a *linear* transform (shrink) plus
*Gaussian* noise, all $t$ of the injected noise terms — despite being added
at different steps — mathematically collapse into a **single** equivalent
Gaussian draw. That's what Eq. 4 exploits:

$$
q(\mathbf{x}_t\mid\mathbf{x}_0) = \mathcal{N}\!\left(\mathbf{x}_t;\ \sqrt{\bar\alpha_t}\,\mathbf{x}_0,\ (1-\bar\alpha_t)\mathbf{I}\right)
$$

Two required ingredients for this collapse: the noise must be **Gaussian**,
and the update must be **linear**. Neither is optional — uniform noise or a
nonlinear update would break the collapse and force actual step-by-step
simulation.

**Important precision:** the signal coefficients *multiply*
($\bar\alpha_t = \alpha_1\alpha_2\cdots\alpha_t$), but the noise variances do
**not** simply *add* (that would be $\beta_1+\beta_2+\cdots$, which is wrong
and would actually reproduce the unbounded-variance-growth failure mode from
Q4's shrink discussion). Instead, each noise term's variance contribution is
**discounted** by every shrink it survives after being injected, and *that*
discounted sum telescopes exactly to $1-\bar\alpha_t$.

### The journey

- **Initial answer** correctly named the key property (sum of independent
  Gaussians is Gaussian) and correctly used "multiply" for the signal side,
  but described the noise side as "the variances just add up" — an
  oversimplification.
- **Worked concrete example** (illustrative numbers $\alpha_1=0.9,\alpha_2=0.8$,
  not the real tiny schedule values, specifically to make the arithmetic
  visible):
  $$
  \mathbf{x}_2 = \sqrt{\alpha_1\alpha_2}\,\mathbf{x}_0 + \sqrt{\alpha_2\beta_1}\,\boldsymbol\epsilon_0 + \sqrt{\beta_2}\,\boldsymbol\epsilon_1
  $$
  Variance of the combined noise part: $\alpha_2\beta_1 + \beta_2 = 0.8(0.1)+0.2=0.28$,
  which matches $1-\bar\alpha_2 = 1-0.72=0.28$ exactly. Note $\beta_1$ arrives
  **multiplied by** $\alpha_2$ (it survived one more shrink than $\beta_2$
  did) — it is not simply added raw.
- **Pushback that clarified everything**: "why does squaring the weight give
  variance — doesn't that skip separately factoring in $\beta_1,\beta_2$?" —
  resolved by redoing the derivation **keeping $\beta_1,\beta_2$ symbolic the
  whole way through** (never collapsing to decimals early), which shows the
  coefficient on $\boldsymbol\epsilon_0$ is *literally* $\sqrt{\alpha_2\beta_1}$
  — $\beta_1$ is visibly still there, just multiplied by the later shrink
  factor. Nothing was dropped; it was hiding inside the coefficient.
  General rule used: $\mathrm{Var}(cX) = c^2\,\mathrm{Var}(X)$.
- **Deeper physical intuition requested** ("stuck again, intuition hasn't
  reached there") → extended the dye-dilution-container picture from Q1:
  **age determines discount.** The original dye ($\mathbf{x}_0$) has been in
  the container the longest, so it's been diluted the most — nearly
  invisible by the end. Each noise drop gets diluted by however many rounds
  happen *after* it was added; the very last drop is diluted zero times. This
  also directly explains why "just add the variances" is wrong: that would be
  the *no-dilution* version of the story — pouring drop after drop into a
  container that's never made room for them, i.e. exactly the
  unbounded-variance-growth failure mode.

---

## Q3 — Difference between $\alpha_t$ and $\bar\alpha_t$; what does $\bar\alpha_{500}=0.078$ tell you?

### Final answer

$\alpha_t := 1-\beta_t$ is the **single-step** signal-retention fraction (how
much of $\mathbf{x}_{t-1}$'s signal survives *this one* step).
$\bar\alpha_t := \prod_{s=1}^t \alpha_s$ is the **cumulative** product —
how much of the *original* $\mathbf{x}_0$'s signal survives all the way to
step $t$.

$\bar\alpha_{500}=0.078$ has **two correct readings that are easy to
conflate**:
- As a **variance/energy share**: 7.8% of $\mathbf{x}_{500}$'s total variance
  comes from the original image, 92.2% from noise (this is exactly right,
  since $\mathrm{Var}(\mathbf{x}_t) = \bar\alpha_t\,\mathrm{Var}(\mathbf{x}_0) + (1-\bar\alpha_t)$).
- As an **amplitude share** (how much of the actual pixel values survive —
  the coefficient directly multiplying $\mathbf{x}_0$): that's
  $\sqrt{\bar\alpha_{500}} \approx 0.279$, i.e. **~28%**, not 7.8%. Variance
  scales as the square of amplitude, so the two numbers are genuinely
  different and both "correct" depending on which one is being asked about.

Concretely (this is the real measured Phase 1 row): at $t=500$, roughly 28%
of original pixel amplitude remains, buried under ~96% noise amplitude, with
$\mathrm{SNR}(500) = 0.078/0.922 \approx 0.085$ — about 12x more noise
variance than signal variance.

### The journey

- Answer was solid on the $\alpha_t$ vs $\bar\alpha_t$ distinction and the
  "product" framing. The one correction needed was precisely this
  variance-vs-amplitude distinction — worth keeping this note visible since
  it's an easy trap: **$\bar\alpha_t$ itself is a variance fraction; its
  square root is the amplitude fraction.**

---

## Q4 — Why normalize pixels to $[-1,1]$ instead of $[0,1]$?

### Final answer

Normalizing doesn't change **where the process ends up** — we already proved
$\mathrm{Var}(\mathbf{x}_t)\to 1$ and $\mathbb{E}[\mathbf{x}_t]\to 0$ as
$t\to T$ **regardless of the starting distribution** (both convergences come
from $\bar\alpha_t\to0$). So $\mathbf{x}_T\approx\mathcal{N}(\mathbf{0},\mathbf{I})$
either way.

What normalization changes is the **quality of every step in between**. The
shrink term pulls *everything* toward zero, unconditionally, every step. If
the data's natural resting point isn't already zero (e.g. $[0,1]$ data,
mean $\approx 0.5$), the image's *average brightness* drifts toward black
from step 1 onward — a change that has **nothing to do with actual noise
corruption**, but that the network would have to learn to disentangle from
real noise anyway. Centering at $[-1,1]$ removes this confound: from step 1
onward, any change in the image really is caused by noise, not a side-effect
of starting off-center.

**Precision point:** centering does *not* mean shrinking "has no effect."
Shrinking still correctly fades **contrast/detail** (how far individual
pixels deviate from the mean) — that's real, intended corruption, and it
happens regardless of centering. What centering specifically removes is the
**baseline/mean drift** — the *average* level sliding away from where it
started. Contrast-fading (correct, always happens) and mean-drift (artifact,
removed by centering) are two different effects that are easy to conflate.

### The journey

- Initial answer claimed $[-1,1]$ "adds a variance of one" — corrected with a
  counterexample (uniform data on $[-1,1]$ has variance $1/3$, not 1; the
  range alone doesn't guarantee any specific variance).
- The more useful reframe: since we'd already shown the *endpoint* converges
  regardless of starting stats, the real question became "then why does
  normalization matter at all?" — answered via the brightness-drift-confound
  argument above.
- Simplification requested ("explain this better and simpler") → distilled to
  the single core point: shrink always pulls toward zero; centering removes
  the *spurious* part of that pull (the mean-drift) while leaving the
  *correct* part (contrast-fading) untouched.
- Self-restatement caught two things worth re-flagging if this gets fuzzy
  again: (1) convergence to $\mathcal{N}(0,I)$ is guaranteed regardless of
  the *starting distribution*, not "regardless of time step" — it's
  specifically an end-of-chain ($t=T$) guarantee, not true at every $t$
  along the way; (2) "no effect on brightness at all" is too strong —
  shrinking still fades contrast on a centered image, it just no longer
  drifts the average.

---

## Q5 — What problem does the linear schedule have that cosine fixes?

### Final answer

Linear schedule: signal is mostly gone by $t\approx259$ — **not** the
midpoint ($t=500$), notably earlier. That means roughly the **last
three-quarters** of the chain ($t\approx260$ to $1000$) is already
near-pure-noise, carrying little training signal.

Cosine schedule (Nichol & Dhariwal): chooses $\bar\alpha_t$ directly as a
shifted-cosine curve rather than choosing $\beta_t$ linearly. The resulting
$\bar\alpha_t$ curve is slow-fast-slow (flat near $t=0$, steepest through the
middle, flat again near $t=T$) — the same S-curve shape as cosine learning-rate
decay, just applied to signal-retention instead of a learning rate. Measured
crossover: $t\approx496$, almost exactly the true midpoint — roughly **double**
the fraction of the schedule that carries meaningful signal, compared to
linear.

### The journey

- Answer correctly identified the fast signal-death problem, correctly
  described the cosine curve's slow-fast-slow shape (with an apt analogy to
  cosine LR decay), and correctly connected it to the SNR/training-signal
  benefit.
- One number correction: crossover is $t\approx259$, not "around the
  midpoint" — worth remembering because it makes the problem *worse* than
  "half the schedule wasted," closer to three-quarters.

---

## Summary table (measured, this machine)

| | linear | cosine |
|---|---|---|
| $\beta_1$ | $1.0\times10^{-4}$ | $4.1\times10^{-5}$ |
| $\beta_T$ | $0.020$ | $0.999$ |
| $\mathrm{SNR}(t)\approx1$ crossover | $t\approx259$ | $t\approx496$ |
