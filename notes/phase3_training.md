# Phase 3 — Training ($L_\text{simple}$ + EMA)

> Goal of this phase: turn the fixed forward process (Phase 1) and the network
> (Phase 2) into a model that has actually learned $\boldsymbol\epsilon_\theta$ —
> under a hard 20-minute wall-clock budget.

Notation continues from Phases 1–2. $\theta$ are the network weights,
$\theta'$ the EMA shadow weights.

---

## 1. The objective

The full variational bound on $-\log p_\theta(\mathbf{x}_0)$ decomposes into per-timestep
KL terms (**paper Eq. 5**), and for the Gaussian parameterization each term reduces to a
weighted squared error (**paper Eq. 12**):

$$
L_{t-1} = \mathbb{E}_q\!\left[\frac{\beta_t^2}{2\sigma_t^2\alpha_t(1-\bar\alpha_t)}
\left\lVert \boldsymbol\epsilon - \boldsymbol\epsilon_\theta(\mathbf{x}_t, t)\right\rVert^2\right]
$$

The paper's central practical move is to **throw the weight away** (**Eq. 14**):

$$
L_\text{simple}(\theta) := \mathbb{E}_{t,\mathbf{x}_0,\boldsymbol\epsilon}
\left[\left\lVert \boldsymbol\epsilon - \boldsymbol\epsilon_\theta\!\left(
\sqrt{\bar\alpha_t}\mathbf{x}_0 + \sqrt{1-\bar\alpha_t}\boldsymbol\epsilon,\ t\right)\right\rVert^2\right]
$$

### Why dropping the weights is not just "fine" but *better*

The discarded coefficient $\frac{\beta_t^2}{2\sigma_t^2\alpha_t(1-\bar\alpha_t)}$ is
**large at small $t$** and small at large $t$. So the true ELBO tells the model to
concentrate on the low-noise end of the chain — the steps that add imperceptible
fine detail.

That is the right objective if your goal is **log-likelihood**, which is dominated by
exactly those fine details. It is the wrong objective if your goal is **sample
quality**, which is dominated by whether large-scale structure is coherent. Setting
the weight to 1 up-weights the large-$t$ terms, where the model is learning "what is a
digit, globally," relative to the small-$t$ terms, where it is polishing pixels. The
paper reports this improves samples, and it is a nice illustration that
likelihood and perceptual quality are genuinely different targets.

### Algorithm 1, and why it is cheap

```
repeat
    x_0  ~ q(x_0)                     # a real image
    t    ~ Uniform({1, ..., T})       # ONE random timestep
    eps  ~ N(0, I)                    # ONE random noise draw
    grad step on  || eps - eps_theta( sqrt(ab_t) x_0 + sqrt(1-ab_t) eps , t ) ||^2
until converged
```

`train.loss_fn` is this verbatim, four lines. The middle expression is exactly
`q_sample` from Phase 1 — which is the whole reason a training step is cheap. Without
the Eq. 4 closed form, training at $t=800$ would require simulating 800 sequential
noising steps to construct the input.

---

## 2. The cost model — where the time actually goes

$$
\text{total training time} = (\text{gradient steps to reach quality}) \times (\text{cost per step})
$$

**$T$ does not multiply training cost.** Algorithm 1 draws *one* $t$ per example per
step; $T{=}1000$ versus $T{=}250$ only changes which pool $t$ is drawn from. Trimming
the timestep range would save exactly **zero** training time. (It would slash
*sampling* time — Phase 4 — because Algorithm 2 is $T$ sequential model evaluations.
This asymmetry is the single most useful thing to understand about diffusion cost.)

**One step is unremarkable**: one forward + backward through a CNN.

**The step count is what costs.** The model must learn one function
$\boldsymbol\epsilon_\theta$ over the joint domain
$\{\text{images}\}\times\{1000 \text{ noise levels}\}\times\{\text{noise draws}\}$,
but each step samples one tiny random slice of it. That is a high-variance Monte
Carlo signal, and averaging it out takes many steps.

### Measured on this machine (Apple M5, MPS, fp32)

Throughput was measured at three batch sizes with `train.py --mode bench`:

| batch | s/step | img/s | steps in 1200 s | epochs of MNIST |
|---|---|---|---|---|
| 64 | 0.155 | 412 | 7,722 | 8.2 |
| 128 | 0.309 | 414 | 3,883 | 8.3 |
| 256 | 0.620 | 413 | 1,936 | 8.3 |

**Throughput is flat at ~413 img/s.** The GPU is already saturated at batch 64, so
batch size buys nothing in wall clock — it is purely a trade between *number of
optimizer updates* (small batch) and *gradient variance* (large batch), at identical
cost and identical epochs seen. That is a genuinely useful thing to have measured
rather than assumed; the usual intuition "bigger batch = better hardware utilization"
is simply false here.

We chose **batch 128**: it is the paper's own CIFAR-10 batch size at this exact
resolution, and the lower-variance gradient is the safer choice for an unattended run.

### 2.1 The benchmark was right — and the confounded measurement that said otherwise

**Final result: 3,800 steps in 19.9 minutes at 0.3148 s/step**, against a predicted
0.309 s/step. The benchmark was accurate to within 2%, and the 20-minute budget held.

That is worth recording *because it was nearly written down as the opposite.* Two failed
attempts preceded this run, and both produced measurements that looked like real
findings:

**Attempt 1 — blocked on a pipe.** The training command was launched with its output
piped through `tr | grep | tail`. tqdm redraws ~10×/second, `tail` buffers to the end,
and the training loop spent most of its life blocked writing to a pipe nobody was
draining: **598 steps in 25 minutes.** The tell was process state `U` (uninterruptible
wait) with ~8% CPU. Fixed with `tqdm(..., mininterval=2.0)` and a plain file redirect.

**Attempt 2 — contention, then suspension.** The relaunched run showed 0.480 s/step
measured over a 60-second window, 55% slower than benched. That was diagnosed at the
time as *thermal throttling* — a plausible, confident, and **wrong** conclusion. Two
confounds were actually present: a figure-generation smoke test was competing for the
same GPU, and the machine was intermittently sleeping. macOS suspends processes on
sleep, and tqdm measures *wall clock* — so elapsed time keeps advancing while the step
count stands still, and the ratio looks exactly like a hardware slowdown. The run
eventually died outright when the machine slept properly.

**Attempt 3** — `caffeinate -i` to hold off sleep, no competing GPU work — reproduced
the benchmark almost exactly.

The methodological lesson is not "benchmarks lie." It is nearly the reverse:

> A slowdown measured on a contended or intermittently-suspended machine is not a
> measurement of the machine. Before concluding *thermal throttling*, rule out the
> boring causes: something else on the accelerator, a blocked pipe, a suspended process.

The seductive part was that "sustained clocks drop under load on a passively-cooled
laptop" is *true in general*, which made it feel like an explanation rather than a
hypothesis. It had a real prediction — that a clean run would also come in near 0.48 —
and that prediction failed. Worth remembering that a confident causal story built on one
confounded number is exactly what "measure, don't guess" is supposed to prevent, and
that the guess is most dangerous when it arrives wearing a plausible mechanism.

Practical takeaway for anyone running long jobs on a laptop: wrap them in
`caffeinate -i`, and don't run other GPU work alongside the thing you are timing.

---

## 3. EMA — and why the paper's decay would have destroyed this run

EMA keeps a shadow copy of the weights, updated every step:

$$
\theta' \leftarrow d\,\theta' + (1-d)\,\theta
$$

Sampling from $\theta'$ beats sampling from $\theta$ because SGD's final iterate is
still bouncing around inside the basin it found; the running average sits nearer its
centre. It is widely reported as the single largest lever on diffusion sample quality,
and it costs ~20 lines.

**The decay is not a free parameter you can copy.** The averaging window is
$\approx 1/(1-d)$ steps, and after $N$ steps the weight still resting on the *random
initialization* is exactly $d^N$:

| $d$ | window | init weight after 3,800 steps |
|---|---|---|
| **0.9999** (the paper) | 10,000 | $0.9999^{3800} = e^{-0.38} =$ **0.68** |
| 0.999 | 1,000 | $e^{-3.8} = 0.022$ |
| 0.995 | 200 | $\approx 0$ |

**At the paper's 0.9999, roughly 68% of our EMA weights would still be literally
`torch.randn`.** Sampling from EMA would have returned noise — and would have looked
exactly like a catastrophic training failure, sending you off to debug the sampler,
the schedule, and the network, none of which would have been wrong.

The paper's value is correct *for the paper's run*: 800k steps, where
$0.9999^{800000} \approx 0$ and the window is a small fraction of training. Decay must
be chosen relative to run length. This is the clearest lesson of the phase.

### The fix, and a small result that falls out of it

We use the standard warmup form:

$$
d(\text{step}) = \min\!\left(0.999,\ \frac{1+\text{step}}{10+\text{step}}\right)
$$

Solving $(1+t)/(10+t) = 0.999$ gives $t = 8{,}990$. **Within a 3,800-step run the cap
never binds** — the warmup term *is* the entire schedule. At step 3,800 the effective
decay is $3801/3810 = 0.99764$, a ~420-step smoothing window. Early on it averages
nearly everything (no initialization contamination is possible, because the shadow
starts *from* the step-0 weights and is immediately dominated by real updates); late
on it settles into a sensible smoothing window.

So the schedule **self-tunes to the run length** instead of requiring us to guess one.
The `0.999` cap is retained anyway, purely so the same line stays correct if this is
ever run for 50k steps.

Implementation detail worth stating: we shadow the full `state_dict()`, not
`parameters()`, so buffers are carried along — but only **floating-point** entries are
averaged. Integer buffers are copied, since averaging them is meaningless and would
fail on dtype anyway.

**We verify this empirically rather than trusting the algebra**: `assets/ema_vs_raw.png`
samples the same $\mathbf{x}_T$ from both weight sets.

---

## 4. Deliberate deviations from the paper

Each of these is a consequence of the 20-minute budget, and each is a deviation we
should be able to defend rather than hide.

| Deviation | Paper | Here | Why |
|---|---|---|---|
| Dataset | CIFAR-10 32×32 / LSUN | MNIST 32×32 | 20-minute training budget. |
| Steps | ~800k | 3,800 | 20-min budget. |
| Params | ~35.7M | 3.6M | Under a fixed wall clock, step count dominates capacity. |
| Dropout | 0.1 | **0.0** | 0.1 regularizes an 800k-step run against overfitting. At 3,800 steps over 60k images we are massively *under*fit and will never approach memorization; dropout here only injects gradient noise and slows convergence. Removing it is free quality. |
| Grad clipping | none | 1.0 | Insurance. One bad batch costing an unrecoverable spike is a much bigger deal when there are only 3,800 steps to recover in. |
| LR schedule | constant $2\times10^{-4}$ | 100-step linear warmup, then constant | Same reasoning: an early spike would eat a noticeable fraction of a very short run. No decay — the EMA already supplies end-of-run averaging. |
| EMA decay | 0.9999 | $\min(0.999,\ (1{+}t)/(10{+}t))$ | §3. |

---

## 5. Reading the loss curve

Expect: a fast drop to ~0.1 within a few hundred steps, then a **noisy plateau** that
declines only slowly.

**The plateau is not a stall, and the noise is not instability.** Each step draws one
random $t$, and $L_\text{simple}$ is a strong function of $t$. It is worth deriving
that dependence, because the intuitive guess is wrong.

The Bayes-optimal predictor is $\mathbb{E}[\boldsymbol\epsilon\mid\mathbf{x}_t]$.
Substituting $\boldsymbol\epsilon = (\mathbf{x}_t - \sqrt{\bar\alpha_t}\mathbf{x}_0)/\sqrt{1-\bar\alpha_t}$
and taking the conditional expectation, the residual is
$\sqrt{\bar\alpha_t}(\mathbb{E}[\mathbf{x}_0\mid\mathbf{x}_t]-\mathbf{x}_0)/\sqrt{1-\bar\alpha_t}$,
so the achievable loss is

$$
L(t) = \underbrace{\frac{\bar\alpha_t}{1-\bar\alpha_t}}_{\mathrm{SNR}(t)}\cdot
\underbrace{\mathbb{E}\left\lVert\mathbf{x}_0 - \mathbb{E}[\mathbf{x}_0\mid\mathbf{x}_t]\right\rVert^2}_{\text{posterior variance of }\mathbf{x}_0}
$$

A product of two terms that go to zero at opposite ends:

- **small $t$**: $\mathrm{SNR}$ is huge, but $\mathbf{x}_t\approx\mathbf{x}_0$ so the
  posterior variance is ~0. Loss small.
- **large $t$**: the posterior variance saturates at the variance of the data, but
  $\mathrm{SNR}\to 0$. Concretely, $\bar\alpha_{999}=4\times10^{-5}$ means
  $\mathbf{x}_t\approx\boldsymbol\epsilon$ — **the target is very nearly a copy of the
  input**, and the model can score well by learning something close to the identity.
  Loss small.
- **intermediate $t$**: both terms are meaningful. This is where the loss peaks and
  where essentially all the real learning happens.

The naive guess — "at large $t$ there is nothing to condition on, so loss must
approach 1.0" — is **wrong**, and worth naming because it is a tempting misreading. It
confuses "cannot reconstruct $\mathbf{x}_0$" with "cannot predict
$\boldsymbol\epsilon$." At large $t$ recovering $\mathbf{x}_0$ is indeed hopeless, but
$\boldsymbol\epsilon$ is right there in the input.

Two practical consequences:

1. **Low absolute loss is not evidence of a good model.** MNIST reaches ~0.03 within a
   few hundred steps largely because 87% of its pixels are constant background and the
   large-$t$ regime is near-trivial. Loss magnitude is not comparable across datasets,
   and barely comparable across runs.
2. The per-step loss is a **sample from a wide $t$-dependent distribution**, not a
   measurement of quality. Mistaking its plateau for a dead run is the most common way
   people abandon a diffusion model that was training fine. Judge quality from samples.

### What the curve actually looked like

`assets/loss_curve.png`: a very fast drop from 1.00 to ~0.03 by step ~200, then an
almost flat plateau declining slowly to a final **0.0183** (mean of the last 100 steps).

Two things about it are worth calling out, because both differ from what I expected
before running it:

- **The plateau is much flatter and less noisy than the "high-variance" description
  usually attached to $L_\text{simple}$.** The reason is batch size: each step averages
  over **128 independent draws of $t$**, which cuts the per-step standard deviation by
  roughly $\sqrt{128}\approx11$. The raw per-step trace is nearly hidden behind the
  moving average. At batch 8 the same run would look dramatically noisier. So "diffusion
  loss curves are noisy" is really a statement about small batches.
- **Nearly all of the visible progress happens in the first 200 steps (5% of the run),
  and the samples keep improving long after the curve stops moving.** Compare
  `training_progression.png`: step 237 is blobby, step 3,800 is clean, and the loss
  difference between them is ~0.03 → ~0.018. This is the concrete demonstration that
  $L_\text{simple}$ is a poor proxy for sample quality — a 40% relative loss improvement
  corresponds to the difference between unrecognizable and clean. Judge from samples.

A genuinely broken run looks different: loss pinned near **1.0** means the network is
outputting ~zero and something is disconnected (a classic cause is the timestep
embedding not reaching the ResBlocks — Phase 2, checkpoint 2).

---

## 6. Phase 3a — the overfit gate (do this before spending real compute)

`python train.py --mode overfit` — 64 images, batch 64, 400 steps, ~1 minute.

The model should drive $L_\text{simple}$ far below its random-init value of ~1.0 on a
fixed tiny set, and reverse-sampling from the result should reproduce recognizable
members of that set.

**Measured: loss $1.00 \rightarrow 0.0236$ in 400 steps (1.1 min), and the 8 reverse
samples were clean, recognizable digits.**

This one-minute test gates essentially every implementation bug at once: an off-by-one
in $t$ indexing, a coefficient mismatch between `q_sample` and the sampler, a sign
error, EMA clobbering the raw weights, the `(image, label)` tuple bug, silently dropped
attention. It is also *diagnostic*, not just pass/fail — the ordering matters:

- loss plateaus at ~1.0 → the **network/conditioning** is broken.
- loss falls but samples are noise → **`sample.py`** is broken, not `train.py`.

You only get that disambiguation by checking the loss before looking at the samples.

---

## 7. Understanding checkpoints

| # | Check | Result |
|---|-------|--------|
| 1 | 3a overfit: loss → ~0, and the 8 reconstructions are recognizable | ✅ 0.0236 in 400 steps; digits clean |
| 2 | `assets/loss_curve.png` shows a clean decreasing trend on the real run | ✅ 1.00 → 0.0183 |
| 3 | Checkpoint save → load round-trips (raw + EMA) and resumes correctly | ✅ bitwise-identical loss, both sets |

`python tests_roundtrip.py`:

```
checkpoint: step_003800.pt
  [raw] loss 0.4447949529 vs 0.4447949529   identical: True
  [ema] loss 0.4357548058 vs 0.4357548058   identical: True
  [ema vs raw] max abs weight difference: 0.013043   distinct: True
PASS
```

The third line matters as much as the first two. Requiring the EMA and raw weights to be
**distinct** catches the case where the shadow dict was accidentally aliased to the live
weights instead of cloned — a very easy `state_dict()` mistake, under which the
round-trip check would pass on both while the EMA silently did nothing at all.

Note also that the EMA loss (0.4358) is below the raw loss (0.4448) on the same fixed
batch — an independent numerical confirmation of what `ema_vs_raw.png` shows visually.

### Final run

| | |
|---|---|
| Steps / batch | 3,800 / 128 (≈8.1 epochs of MNIST) |
| Wall clock | **19.9 min** at 0.3148 s/step |
| Final loss | 0.0183 (mean of last 100 steps) |
| Schedule | linear, $T=1000$ |
| Params | 3,625,409 |

---

## 8. Connection to score matching (why this works at all)

The score of the noised marginal has a closed form:

$$
\nabla_{\mathbf{x}_t}\log q(\mathbf{x}_t\mid\mathbf{x}_0)
= -\frac{\mathbf{x}_t - \sqrt{\bar\alpha_t}\mathbf{x}_0}{1-\bar\alpha_t}
= -\frac{\boldsymbol\epsilon}{\sqrt{1-\bar\alpha_t}}
$$

So training $\boldsymbol\epsilon_\theta$ to predict the noise is, up to the fixed
factor $-1/\sqrt{1-\bar\alpha_t}$, training a **score model**
$s_\theta(\mathbf{x}_t,t)$ — an estimate of "which direction increases data density
here." Algorithm 2 (Phase 4) is then recognizable as annealed Langevin-style ascent on
that estimated score, with the noise level annealed by the schedule.

This is why DDPM and score-based generative modeling (Song & Ermon) turned out to be
the same algorithm reached from two directions, and it is the vocabulary the later
literature (and the SDE formulation) is written in.

---

**Next (Phase 4):** derive Algorithm 2 from the reverse posterior
$q(\mathbf{x}_{t-1}\mid\mathbf{x}_t,\mathbf{x}_0)$, and generate the figures.
