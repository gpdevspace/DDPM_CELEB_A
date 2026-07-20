# Phase 2 — The U-Net $\boldsymbol\epsilon_\theta(\mathbf{x}_t, t)$

> Goal of this phase: build and understand the **only learned component** in the
> entire DDPM system. Phase 1 was fixed math; from here on there are weights.

Notation continues from Phase 1: bold symbols ($\mathbf{x}_t$,
$\boldsymbol\epsilon$) are tensors, non-bold ($\beta_t$, $\bar\alpha_t$) scalars.
$\theta$ denotes the network's learnable parameters.

| Symbol | Meaning | Code (`unet.py`) |
|---|---|---|
| $\boldsymbol\epsilon_\theta(\mathbf{x}_t,t)$ | the network: predicted noise | `UNet.forward(x, t)` |
| $\mathbf{x}_t$ | noised image (input) | `x` |
| $t$ | timestep, integer in $[0,T)$ | `t` |
| — | sinusoidal embedding of $t$ | `timestep_embedding` |
| — | shared time vector fed to every block | `t_emb` |

---

## 1. What exactly is being learned

Phase 1 gave us, in one shot **(paper Eq. 4)**:

$$
\mathbf{x}_t = \sqrt{\bar\alpha_t}\,\mathbf{x}_0 + \sqrt{1-\bar\alpha_t}\,\boldsymbol\epsilon,
\qquad \boldsymbol\epsilon\sim\mathcal{N}(\mathbf{0},\mathbf{I})
$$

Phase 2 builds the network that inverts it. We hand it $\mathbf{x}_t$ and $t$,
and it predicts the $\boldsymbol\epsilon$ that was used. The training objective
(Phase 3, **paper Eq. 14**) is then just a regression:

$$
L_{\text{simple}}(\theta) = \mathbb{E}_{t,\mathbf{x}_0,\boldsymbol\epsilon}
\left[\left\lVert \boldsymbol\epsilon - \boldsymbol\epsilon_\theta\!\left(\sqrt{\bar\alpha_t}\mathbf{x}_0 + \sqrt{1-\bar\alpha_t}\boldsymbol\epsilon,\ t\right)\right\rVert^2\right]
$$

Everything else in DDPM — the loss weighting, the reverse sampler — is fixed
math wrapped around this one function. **All the learning lives here.**

### 1.1 Why predict $\boldsymbol\epsilon$ and not $\mathbf{x}_0$?

The network could equally be parameterized to output the clean image, or the
posterior mean $\tilde{\boldsymbol\mu}_t$ directly. The paper tries all three
(Sec. 3.2, Table 2) and finds $\boldsymbol\epsilon$-prediction trains best.
Three reasons worth internalizing:

**(a) The target is always the same distribution.** $\boldsymbol\epsilon$ is
$\mathcal{N}(\mathbf{0},\mathbf{I})$ at *every* $t$ — zero mean, unit variance,
no matter the noise level. An $\mathbf{x}_0$-prediction target, by contrast,
would have the network regressing a target whose *difficulty* varies enormously
with $t$ while its scale stays fixed, producing wildly heteroscedastic
gradients. A constant-scale target means one set of output-layer statistics
works across the whole chain.

**(b) It's algebraically equivalent, but better conditioned.** Given a predicted
$\hat{\boldsymbol\epsilon}$ you can always recover the implied clean image by
rearranging Eq. 4:

$$
\hat{\mathbf{x}}_0 = \frac{\mathbf{x}_t - \sqrt{1-\bar\alpha_t}\,\hat{\boldsymbol\epsilon}}{\sqrt{\bar\alpha_t}}
$$

So no information is lost. But note the $1/\sqrt{\bar\alpha_t}$: at large $t$,
$\bar\alpha_t \to 0$ and that factor explodes. Predicting $\boldsymbol\epsilon$
puts the network on the *numerically stable* side of this relationship and lets
the sampler absorb the badly-scaled division as fixed arithmetic.

**(c) It connects to score matching.** The score of the noised marginal is

$$
\nabla_{\mathbf{x}_t}\log q(\mathbf{x}_t\mid\mathbf{x}_0) = -\frac{\boldsymbol\epsilon}{\sqrt{1-\bar\alpha_t}}
$$

so $\boldsymbol\epsilon_\theta$ is a rescaled score model. Predicting noise means
learning "which direction is uphill in data density" — the same object
score-based generative models (Song & Ermon) learn by a different route. The
paper makes this equivalence explicit, and it's why the two literatures merged.
Expanded on in `notes/phase3_training.md`.

---

## 2. Why a U-Net specifically

Two structural constraints fix the architecture almost entirely.

**The output is an image.** $\boldsymbol\epsilon$ has exactly the shape of
$\mathbf{x}_t$ — we predict a per-pixel noise value. So we need a
shape-preserving image-to-image network, not a classifier or an encoder.

**Denoising needs both scales at once.** Removing noise from a digit requires
knowing global structure (which digit it is, its slant and stroke width) *and* local
detail (this pixel's exact value relative to its neighbours). A pure
high-resolution stack never sees globally; a pure encoder-decoder loses the
detail. The U-Net solves this directly:

- **Down path** compresses spatially while widening channels — trading "where"
  for "what", building progressively more semantic features.
- **Bottleneck** operates where the receptive field spans the whole image.
- **Up path** expands back to full resolution.
- **Skip connections** hand the decoder the *exact* high-resolution feature maps
  the encoder computed on the way down, so fine detail doesn't have to survive
  the bottleneck.

### 2.1 Skips are concatenated, not added

`torch.cat([h, skips.pop()], dim=1)`, then a ResBlock that consumes the doubled
channel count. Addition would force a fixed 1:1 blend of decoder features and
encoder features. Concatenation keeps both intact and lets the following
block's convolution *learn* the weighting — including learning to ignore the
skip at some noise levels. It costs channels (hence parameters), which is why
the up path is the widest part of the network.

---

## 3. Time conditioning — the part that is specific to diffusion

This is what separates a diffusion U-Net from an ordinary segmentation U-Net,
and it is the single most important thing to get right in this phase.

**One network handles all $T$ noise levels.** There are not 1000 models. There
is one $\boldsymbol\epsilon_\theta$ whose behaviour must vary enormously with
$t$: at $t=10$ the input is a nearly-clean digit and the job is subtle
denoising; at $t=900$ the input is near-static and the job is closer to
hallucinating plausible structure. Same weights, opposite tasks. The only thing
telling them apart is $t$.

### 3.1 Sinusoidal embedding

Feeding the raw integer $t$ would be doubly wrong: the scale (0–999) is
absurd next to order-1 activations, and a single scalar is a thin signal to
condition millions of parameters on. Instead we use the Transformer sinusoidal
positional encoding, over timestep rather than sequence position (paper Sec. 4):

$$
\text{emb}(t)_{2i} = \sin\!\left(\frac{t}{10000^{2i/d}}\right), \qquad
\text{emb}(t)_{2i+1} = \cos\!\left(\frac{t}{10000^{2i/d}}\right)
$$

The geometric spread of frequencies is the point. High-frequency components
distinguish $t{=}500$ from $t{=}501$ (adjacent steps genuinely call for slightly
different denoising); low-frequency components encode coarse position in the
chain ($t{=}10$ vs $t{=}900$). One scalar could not do both. Output is bounded
in $[-1,1]$ by construction, so it is already well-scaled.

### 3.2 The MLP, and injection into every ResBlock

The sinusoids are a *fixed, generic* encoding. A 2-layer MLP with SiLU
(`time_mlp`) turns them into a learned, task-specific representation of "noise
level" before use.

That single vector is then handed to **every** ResBlock in the network, which
projects it to its own channel count and adds it as a **per-channel bias**:

```python
h = h + self.time_proj(F.silu(t_emb))[:, :, None, None]
```

Two things to notice:

- It is **broadcast across all spatial positions**. Correct: the noise level is
  a global property of the image, not something that varies per pixel.
- It is injected **everywhere**, not just at the input. If $t$ entered only at
  the stem, the information would have to survive every subsequent layer intact.
  Giving each block direct access lets each one modulate its own behaviour by
  noise level — cheap (one `Linear` per block) and much more reliable.

**This is exactly what checkpoint #2 tests.** If the time embedding were
silently disconnected — a plausible bug, since the network still trains and the
loss still decreases — the model would be forced to learn a single average
denoiser for all noise levels, and samples would be mush. See §7.1 for how that
test itself was initially broken.

---

## 4. Block-level choices

### 4.1 GroupNorm, not BatchNorm

BatchNorm normalizes across the batch, so a given image's activations depend on
which other images share its batch. Two problems here:

1. **Batches are modest** (MPS, fp32) so batch statistics are noisy.
2. **Sampling breaks it.** At generation time we may denoise a single image.
   Batch statistics over one sample are meaningless, and BatchNorm's
   train/eval running-average switch introduces a train-test mismatch — which is
   poison for a model whose *output is iterated 1000 times*, where any small
   systematic bias compounds.

GroupNorm normalizes within each image over groups of channels. Batch-size
independent, identical in training and sampling. `norm()` halves the group count
until it divides the channel count, so narrow configurations don't crash.

### 4.2 SiLU, not ReLU

$\text{SiLU}(x) = x\cdot\sigma(x)$ — smooth and non-monotonic. The target
$\boldsymbol\epsilon$ is zero-centred and symmetric; ReLU's hard zero at the
origin is a poor inductive fit and its dead-gradient region is unhelpful for a
regression that must be accurate near zero. Standard in diffusion U-Nets.

### 4.3 Residual blocks

`GroupNorm → SiLU → Conv3×3 → (+ time) → GroupNorm → SiLU → Dropout → Conv3×3`,
plus a skip. Pre-activation ordering (norm before conv). The skip is a plain
identity unless channel counts change, in which case a $1\times1$ conv adapts it
— keeping the gradient highway as clean as possible.

### 4.4 Learned downsample, interpolate-then-conv upsample

Downsampling uses a **strided $3\times3$ conv** rather than pooling: pooling
discards information by a fixed rule, a strided conv learns what to carry into
the coarser stage.

Upsampling uses **nearest-neighbour interpolation followed by a $3\times3$
conv**, not `ConvTranspose2d`. Transposed convolution produces checkerboard
artifacts from uneven kernel overlap — highly visible in generated images, and
an iterated sampler would amplify them. Interpolate-then-conv separates "make it
bigger" from "clean it up".

### 4.5 Zero-initialized output layers

Both `out_conv` (the head) and `SelfAttention.proj` are initialized to zero.

For the head: at step 0 the network predicts exactly $\mathbf{0}$ everywhere.
Since the target $\boldsymbol\epsilon$ is zero-mean unit-variance, that is the
*optimal constant predictor* — the loss starts at ≈1.0 rather than at whatever
a random projection produces, and there's no early spike to recover from.

For the attention block: it starts as a perfect identity ($x + 0$), so training
begins from a clean convolutional network that then *learns* how much attention
to introduce, rather than fighting random attention noise from step 0.

---

## 5. Self-attention: why one, and why at 16×16

Convolutions are local. After a few $3\times3$ layers a pixel still sees only a
small neighbourhood — but the thing that makes an image a valid sample is often
**global**, and nothing in a purely convolutional path at high resolution enforces it.

For MNIST that property is unusually sharp, and worth stating precisely. A digit's
*identity is its stroke topology*: a 3 and an 8 differ only in whether two strokes
close on the left; a 1 and a 7 differ by a stroke at the far end of the image from
where the difference is decided. A purely local denoiser can emit strokes that are
individually plausible — right thickness, right curvature, correct ink statistics —
that collectively add up to no valid digit at all. Attention is what lets the pixels
at the top of the image know what the pixels at the bottom committed to.

Self-attention gives every spatial position direct access to every other:

$$
\text{Attention}(Q,K,V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d}}\right)V
$$

with the $H\times W$ spatial grid flattened into a sequence of tokens. The paper
uses attention at the 16×16 resolution; we match that.

**Why 16×16 specifically** — it is the sweet spot on both axes:

| stage | attention matrix | verdict |
|---|---|---|
| 32×32 | $1024\times1024$ | 16× the cost of 16×16, over features still too low-level (edges, colours) to benefit from global reasoning |
| **16×16** | $256\times256$ | **cheap; features are already semantic (stroke-junction-ish, loop-ish) but still spatially resolved** |
| 8×8 | $64\times64$ | nearly free, but the convolutional receptive field already spans the map — little left to add |

Attention cost is **quadratic in the number of positions**, i.e. quartic in
resolution. That is exactly why it is placed at a downsampled stage and nowhere
else. One head is sufficient at this scale; multi-head matters when you need
several distinct relational patterns at once, which a 3.6M-param MNIST model at
32×32 does not.

We deliberately do **not** add a second attention block in the bottleneck (some
implementations do). The 16×16 layer already supplied the global wiring, and at
8×8 convolutions see everything anyway.

---

## 6. The resolution-portability decision

### 6.1 Two downsamples at 32×32, not three

A naive scale-down of a standard 64×64 DDPM (which uses 3 downsamples) would
keep 3 stages and land the bottleneck at $4\times4$ — a 16-position feature map,
too degenerate to hold useful global structure, with attention pushed to 8×8.

Instead we use **2 downsamples**:

```
32×32 @ 64  →  16×16 @ 128  →  8×8 @ 256
                  ↑ attention      ↑ bottleneck
```

Attention lands at 16×16 and the bottleneck at 8×8 — the **same absolute sizes**
they would have in a 64×64 design. We scaled the input resolution down without
distorting where the architectural machinery sits.

### 6.2 Depth is a config parameter

The stage count is never hardcoded. `channel_mults` defines both how many
resolution stages exist and how wide each is, and the down/up paths are built by
looping over it:

```python
UNet(channel_mults=(1, 2, 4), image_size=32)      # 32 → 16 → 8   (this project)
UNet(channel_mults=(1, 2, 4, 8), image_size=64)   # 64 → 32 → 16 → 8  (future run)
```

Adding a stage for 64×64 keeps attention at 16×16 and the bottleneck at 8×8
automatically, because `attn_resolutions=(16,)` is specified as an **absolute
spatial size** and tracked through the loop, not as a stage index.

**Caveat, stated plainly:** this makes the *code* portable, not the *weights*.
A 64×64 run introduces a randomly-initialized stage, so it is a **fresh training
run, not a resume** of the 32×32 checkpoint.

### 6.3 Why MNIST is padded 28→32 (the flip side of §6.2)

The same mechanism that makes §6.2 work is a trap in the other direction, and MNIST's
native 28×28 walks straight into it.

`attn_resolutions=(16,)` is matched by **absolute equality** against the stage
resolution as the constructor walks down the levels:

```python
if res in attn_resolutions:
    block.append(SelfAttention(ch))
```

MNIST is natively 28×28. With `channel_mults=(1,2,4)` the stages are then
**28 → 14 → 7**. Sixteen never appears. The `if` never fires. The model is built,
trains, and produces a perfectly normal-looking falling loss curve — **with no
attention layer anywhere in it**, and no error, no warning, nothing.

That is a nasty class of bug: it does not crash, it does not obviously degrade the
loss (attention's contribution to $L_\text{simple}$ is modest), and it removes exactly
the mechanism §5 argues is responsible for global stroke topology. You would discover
it in Phase 4, looking at digits that are locally crisp and globally incoherent, and
you would probably blame the sampler.

**Two fixes, and we take both:**

1. **Pad, don't resize.** `data.py` zero-pads 28→32, so the stages are 32→16→8 and
   everything in §5 and §6.1 stays literally true. Padding on the raw uint8 pixels
   with zeros — before normalization — is exactly right, because 0 is the MNIST
   background. Pad *after* mapping to $[-1,1]$ and you would need `fill=-1`; get that
   wrong and every image acquires a bright border which the model faithfully learns.
   (Resizing 28→32 would also work, but it resamples every stroke and softens the
   data for no benefit. Padding is information-preserving.)

2. **Make it loud.** `UNet.__init__` now records every resolution the stages actually
   visit and raises if a requested `attn_resolution` is not among them:

   ```
   ValueError: attn_resolutions [16] are never reached by this configuration.
   With image_size=28 and channel_mults=(1, 2, 4), the stages visit [28, 14, 7].
   Attention would be silently dropped — pick a resolution from that list, or pad
   the input so the stages line up.
   ```

   Five lines that convert a silent, late-discovered quality regression into an
   immediate crash at construction. This is checkpoint #5 in `python unet.py`, and it
   protects the future 64×64 run too.

The general lesson is worth keeping: **a config value matched by equality against a
derived quantity is a silent-failure generator.** Either constrain it or assert it.

---

## 7. Understanding checkpoints

Run `python unet.py`. Measured on this machine (Apple M5, MPS, fp32):

| # | Check | Result |
|---|-------|--------|
| 1 | $(4,3,32,32)$ + $t{=}(4,)$ → $(4,3,32,32)$, on **MPS** | ✅ shapes match |
| 2 | Same $\mathbf{x}$, different $t$ → different output | ✅ mean abs diff $0.0169$ |
| 3 | `loss.backward()` → finite grads on all params, none `None` | ✅ 0 missing, 0 non-finite |
| 4 | Param count; fwd+bwd fits comfortably at training batch size | ✅ 3.6M; batch 128 in 0.31 s/step |
| 5 | A requested attention resolution the stages never visit **raises** | ✅ fires at `image_size=28` |

Final configuration (MNIST, 1-channel, `base_channels=32`):

```
device: mps
parameters: 3,625,409
config: {'in_channels': 1, 'base_channels': 32, 'channel_mults': (1, 2, 4),
         'num_res_blocks': 2, 'attn_resolutions': (16,), 'time_dim': 128,
         'dropout': 0.0, 'image_size': 32, 'norm_groups': 8}

[1] in (4, 1, 32, 32) -> out (4, 1, 32, 32)  (match: True)
[2] mean |eps(x,t=0) - eps(x,t=999)| = 0.016931  (must be > 0)
[3] loss = 1.0137   params without grad: 0   non-finite grads: 0
[4] batch 128 fwd+bwd+step: 0.3083 s/step  (415 img/s)
[5] attention guard fires at image_size=28: attn_resolutions [16] are never...
```

(The original RGB / `base_channels=64` numbers — 14.5M params, 0.78 s/step — are
in the §8 table, which is what the sizing decision was made from.)

Checkpoint 3 is worth more than it looks. A `None` gradient means a parameter
never reached the output — a dead branch, most commonly a skip connection wired
to the wrong stage or a module built but never called in `forward`. That kind of
bug does not raise an error and does not stop the loss from decreasing; it just
quietly wastes capacity. Checking for it costs three lines.

### 7.1 Checkpoint 2 failed on the first run — and the *test* was the bug

First run reported `mean |eps(x,t=0) - eps(x,t=999)| = 0.000000`.

The cause was §4.5: the zero-initialized head makes the network output *exactly
zero for every input at initialization*. The difference between two zero outputs
is zero regardless of how the time embedding is wired. The test would have
reported the identical `0.000000` on a network with the time embedding
completely disconnected — a **vacuous test that could never fail**, which is
worse than no test.

Fix: re-randomize `out_conv` inside the check so it probes the trunk rather than
the deliberately-dead head. The architecture was correct; the verification was
not. Worth recording because a diffusion model with broken time conditioning
still trains and still produces a falling loss curve — it just never generates
anything coherent, and by then you are debugging Phase 4.

---

## 8. Model size — measured, then resolved

The plan's cost model assumed **~5M params**, extrapolated from a benchmark
*proxy* network. The real architecture at the standard DDPM width
(`base_channels=64`, `num_res_blocks=2`) is **14.5M** — roughly 3× larger, and
3× slower per step than the proxy suggested. The gap is mostly the up path,
where every block consumes concatenated skips at doubled channel width (§2.1).

Rather than guess, all four candidate configurations were timed on this machine
(batch 128, fp32, MPS):

| config | params | s/step | img/s | 10k steps |
|---|---|---|---|---|
| `base=64, blocks=2` (default) | 14.5M | 0.791 | 162 | **132 min** |
| `base=64, blocks=1` | 10.1M | 0.546 | 234 | 91 min |
| `base=48, blocks=2` | 8.1M | 0.591 | 217 | 99 min |
| `base=32, blocks=2` | 3.6M | 0.319 | 401 | **53 min** |

### Resolved: `base_channels=32`

This was left open at the end of Phase 2, to be settled once we knew how many
gradient steps quality actually needed. The **hard 20-minute training budget**
settles it, and reframes the question completely.

Under a *fixed wall clock* the quantity to maximize is not capacity but
**gradient steps × quality-per-step**. Reading the same table by that measure:

| config | params | s/step | steps in 1200 s |
|---|---|---|---|
| `base=64, blocks=2` | 14.5M | 0.791 | 1,517 |
| `base=64, blocks=1` | 10.1M | 0.546 | 2,198 |
| `base=48, blocks=2` | 8.1M | 0.591 | 2,030 |
| **`base=32, blocks=2`** | **3.6M** | **0.319** | **3,762** |

`base=32` buys **2.5× the steps** of the standard-width config. For MNIST — ten
classes of high-contrast strokes on a uniform background, with no texture or
colour — 3.6M parameters is not the binding constraint; step count is. An
undertrained 14.5M net produces worse digits than a better-trained 3.6M one.

`num_res_blocks=2` is kept (rather than dropping to 1 at a wider base) so the
"ResBlock ×2" structure described throughout this note stays literally true.

Two things had to change alongside the width, both covered above: `norm_groups`
32→8 (§4.1 — `GroupNorm(32, 32)` is InstanceNorm) and `dropout` 0.1→0.0
(regularization for an overfitting regime we are nowhere near at 3.8k steps).

The general lesson, and the reason this was worth leaving open: **"how big should
the model be" is not answerable in isolation.** It became answerable the moment
there was a wall-clock budget to divide.

---

## 9. What we deliberately did NOT do yet

- **No training.** The network is randomly initialized; the only losses shown
  above are on random targets, purely to verify gradient flow.
- **No reverse sampling.** $\boldsymbol\epsilon_\theta$ exists but nothing calls
  it in a loop yet — that's Phase 4.
- **No EMA.** The shadow-weight machinery belongs to the training loop.
- **No attention beyond one layer, no multi-head, no classifier-free guidance.**
  All are real improvements from later papers; none belong in a faithful 2020
  reimplementation, and each would obscure which part is doing the work.

**Next (Phase 3):** the training loop — $L_\text{simple}$ (Algorithm 1), Adam at
$2\times10^{-4}$, EMA (with a decay chosen for *this* run's length, not the
paper's — see `notes/phase3_training.md` §3), and the 3a overfit test that proves
the forward process, the network, and the loss are all mutually consistent
before spending real compute.
