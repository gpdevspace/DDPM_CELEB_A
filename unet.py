"""
Phase 2 — The U-Net: eps_theta(x_t, t), the ONLY learned component in DDPM.

Phase 1 built the forward process: given a clean image x_0 and a timestep t, we
can jump straight to a noised image in one shot (paper Eq. 4):

    x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps ,  eps ~ N(0, I)

This file builds the network that *inverts* it. Given the noised image x_t and
the timestep t that produced it, the network predicts the noise that was added:

    eps_theta(x_t, t)  ~=  eps

That is the entire learning problem (paper Eq. 14 / Algorithm 1). Everything
else in DDPM — the training loss, the reverse sampler — is fixed math around
this one regression.

Two structural facts drive the whole design:

  1. The output has the same shape as the input (predict a per-pixel noise
     image). That is exactly what a U-Net is for: an encoder that compresses to
     a low-resolution, wide-channel representation, a decoder that expands back,
     and skip connections carrying fine detail across.

  2. ONE network must handle ALL timesteps. eps_theta is a single function over
     {images} x {1000 noise levels}. At t=10 the job is near-imperceptible
     denoising; at t=900 it is closer to hallucinating structure from static.
     The network needs to know *which* job it is doing, so t is embedded and
     injected into every residual block.

Architecture (32x32 grayscale MNIST, 2 downsamples, base_channels=32):

    32x32 @ 32   ResBlock x2                     ->  skip
    16x16 @ 64   ResBlock x2 + SelfAttention     ->  skip
     8x8  @ 128  ResBlock x2                     ->  skip
     8x8  bottleneck: ResBlock -> ResBlock
    ... mirrored up path, concatenating the skips ...
    32x32 -> Conv3x3 -> 1 channel (the predicted eps)

~3.6M parameters. Sized against a hard 20-minute training budget: under a fixed
wall clock the binding constraint is gradient STEPS, not capacity, and base=32
buys ~2.5x the steps of base=64 (measured — see notes/phase2_unet.md 8).

The number of stages is a config parameter (`channel_mults`), not hardcoded
blocks — see the note on resolution portability at the bottom of this docstring.

See notes/phase2_unet.md for the reasoning behind every choice here.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Timestep embedding
# ---------------------------------------------------------------------------

def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Transformer-style sinusoidal position embedding, but over *timestep*
    instead of sequence position (paper Sec. 4: "Transformer sinusoidal
    position embedding").

    Input  t: integer tensor of shape (B,), each in [0, T-1].
    Output:   float tensor of shape (B, dim).

    Why not just feed the raw scalar t? Two reasons:
      * Scale. t ranges over 0..999 while activations are order-1; a raw
        integer is a terrible input to a linear layer.
      * Resolution. We need the network to distinguish t=500 from t=501 (they
        call for slightly different denoising) *and* t=10 from t=900 (wildly
        different). Sinusoids at geometrically-spaced frequencies give both:
        high-frequency components separate neighbours, low-frequency ones
        encode coarse position in the chain.

    Construction: for i = 0..dim/2-1, frequency omega_i = 1 / 10000^(2i/dim),
    then concatenate [sin(t * omega), cos(t * omega)].
    """
    half = dim // 2
    # Geometrically spaced frequencies from 1 down to 1/10000.
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=t.device) / half
    )                                        # (half,)
    args = t.float()[:, None] * freqs[None]  # (B, half)
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)  # (B, dim)


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

def norm(channels: int, groups: int = 8) -> nn.GroupNorm:
    """GroupNorm, not BatchNorm.

    BatchNorm normalizes across the batch, so its statistics depend on which
    other images happen to share the batch. Two problems here: our batches are
    modest (MPS, fp32) so those statistics are noisy, and at *sampling* time we
    may generate a single image, where batch statistics are meaningless and the
    train/eval running-average mismatch bites. GroupNorm normalizes within each
    image over groups of channels — batch-size independent, identical behaviour
    in training and sampling. Every modern diffusion U-Net uses it.

    `groups` is clamped so it always divides the channel count (matters for the
    narrow first stage if someone configures a small base_channels).

    Why the default is 8 and not the more common 32: the clamp below only fires
    when `groups` does NOT divide `channels`. At base_channels=32 (our MNIST
    config) the first stage has exactly 32 channels, so 32 % 32 == 0, the clamp
    never fires, and you get GroupNorm(32, 32) — one channel per group, which is
    InstanceNorm. Per-channel statistics on a 3.6M-param net are needlessly
    noisy, and the degradation is completely silent. Eight groups keeps 4+
    channels per group at every stage width we use.
    """
    while channels % groups != 0:
        groups //= 2
    return nn.GroupNorm(groups, channels)


class ResBlock(nn.Module):
    """The workhorse: GroupNorm -> SiLU -> Conv3x3, add the time embedding,
    then GroupNorm -> SiLU -> (dropout) -> Conv3x3, plus a residual skip.

    Time conditioning: the shared time embedding vector is projected to this
    block's channel count and added as a **per-channel bias** —
    h = h + t_emb[:, :, None, None]. It is broadcast across every spatial
    position, which is right: the noise level is a property of the whole image,
    not of any pixel. Adding it after the first conv lets the block's second
    half modulate its behaviour based on where we are in the chain.

    SiLU (x * sigmoid(x)) rather than ReLU: smooth and non-monotonic, the
    activation the paper's architecture uses. ReLU's hard zero is a poor fit for
    a network regressing a symmetric, zero-centred noise target.

    The residual skip is 1x1-convolved only when in/out channels differ, so the
    identity path stays a true identity wherever possible.
    """

    def __init__(self, in_ch: int, out_ch: int, time_dim: int, dropout: float = 0.0,
                 norm_groups: int = 8):
        super().__init__()
        self.norm1 = norm(in_ch, norm_groups)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)

        # Projects the shared time embedding into this block's channel space.
        self.time_proj = nn.Linear(time_dim, out_ch)

        self.norm2 = norm(out_ch, norm_groups)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)

        # 1x1 conv on the skip only if we changed the channel count.
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))

        # (B, time_dim) -> (B, out_ch) -> (B, out_ch, 1, 1), broadcast over H,W.
        h = h + self.time_proj(F.silu(t_emb))[:, :, None, None]

        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.skip(x)


class SelfAttention(nn.Module):
    """Single-head self-attention over the spatial positions of a feature map.

    Convolutions are local: after a few 3x3 layers a pixel still only sees a
    small neighbourhood. But a digit's identity is a *global* property of its
    stroke topology: a 3 and an 8 differ only in whether two strokes close on the
    left. A purely local denoiser can emit strokes that are individually
    plausible and collectively add up to no valid digit. One attention layer lets
    every spatial position attend to every other directly, which is exactly that
    missing long-range wiring.

    Placed once, at the 16x16 stage: 256 positions is a cheap 256x256 attention
    matrix, and it is where features are already semantic (stroke junctions,
    loop closures) but still spatially resolved. At 32x32 attention would be 4x
    the cost over features too low-level to benefit; at 8x8 the receptive field
    of the convs already spans the map, so there is little left to gain.

    The output projection is zero-initialized, so at init the whole block is an
    identity (x + 0) and training starts from a clean convolutional net that
    then *learns* how much attention to use.
    """

    def __init__(self, channels: int, norm_groups: int = 8):
        super().__init__()
        self.norm = norm(channels, norm_groups)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)   # 1x1 conv == per-position linear
        self.proj = nn.Conv2d(channels, channels, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self.channels = channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        q, k, v = self.qkv(self.norm(x)).chunk(3, dim=1)   # each (B, C, H, W)

        # Flatten space into a sequence of H*W "tokens" of C features each.
        q = q.reshape(B, C, H * W).transpose(1, 2)         # (B, HW, C)
        k = k.reshape(B, C, H * W)                         # (B, C, HW)
        v = v.reshape(B, C, H * W).transpose(1, 2)         # (B, HW, C)

        # Scaled dot-product attention: how much each position attends to each other.
        attn = torch.softmax(q @ k / math.sqrt(C), dim=-1)  # (B, HW, HW)
        out = (attn @ v).transpose(1, 2).reshape(B, C, H, W)

        return x + self.proj(out)                          # residual


class Downsample(nn.Module):
    """Halve the spatial resolution with a strided 3x3 conv.

    A learned downsample rather than average/max pooling: pooling throws away
    information by a fixed rule, while a strided conv learns *which* information
    to carry into the coarser stage.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.op = nn.Conv2d(channels, channels, 3, stride=2, padding=1)

    def forward(self, x):
        return self.op(x)


class Upsample(nn.Module):
    """Double the spatial resolution: nearest-neighbour interpolation followed
    by a 3x3 conv.

    Preferred over ConvTranspose2d, which produces the well-known checkerboard
    artifacts from uneven kernel overlap — very visible in generated images.
    Interpolate-then-conv separates "make it bigger" from "clean it up".
    """

    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


# ---------------------------------------------------------------------------
# The U-Net
# ---------------------------------------------------------------------------

class UNet(nn.Module):
    """eps_theta(x_t, t) -> predicted noise, same shape as x_t.

    Config-driven depth. `channel_mults` defines both the number of resolution
    stages and the channel width at each one:

        channel_mults=(1, 2, 4), base_channels=64, image_size=32
            -> 32x32 @ 64,  16x16 @ 128,  8x8 @ 256

    Going to 64x64 later is then a config change, not a rewrite: pass
    channel_mults=(1, 2, 4, 8) and the stages become 64/32/16/8, which keeps
    attention at 16x16 and the bottleneck at 8x8 — the same *absolute* sizes
    they have here. That is the reason we use 2 downsamples at 32x32 rather than
    naively scaling a 64x64 design's 3 stages down to a degenerate 4x4
    bottleneck.

    Caveat, stated plainly: this makes the *code* portable, not the *weights*.
    Adding a stage adds randomly-initialized parameters, so a 64x64 run is a
    fresh training run, not a resume of the 32x32 checkpoint.

    Args:
        in_channels:      image channels (1 for MNIST grayscale, 3 for RGB).
        base_channels:    width of the highest-resolution stage.
        channel_mults:    width multiplier per stage; len() == number of stages.
        num_res_blocks:   ResBlocks per stage, per path.
        attn_resolutions: spatial sizes at which to insert self-attention.
                          Matched by ABSOLUTE equality — a value the stages never
                          visit now raises rather than being silently ignored.
        time_dim:         width of the time-embedding MLP (defaults to 4x base).
        dropout:          dropout inside ResBlocks. Defaults to 0.0: the paper's
                          0.1 regularizes an 800k-step run against overfitting,
                          but at ~3.6k steps on 60k images we are massively
                          UNDERfit, so dropout only adds gradient noise.
        image_size:       input resolution, used to track which stage is which
                          spatial size (so attn_resolutions can be absolute).
        norm_groups:      GroupNorm groups. See norm() — 32 would degenerate to
                          InstanceNorm at base_channels=32.
    """

    def __init__(
        self,
        in_channels: int = 1,
        base_channels: int = 32,
        channel_mults: tuple[int, ...] = (1, 2, 4),
        num_res_blocks: int = 2,
        attn_resolutions: tuple[int, ...] = (16,),
        time_dim: int | None = None,
        dropout: float = 0.0,
        image_size: int = 32,
        norm_groups: int = 8,
    ):
        super().__init__()
        self.image_size = image_size
        self.in_channels = in_channels
        time_dim = time_dim or base_channels * 4
        self.time_dim = time_dim
        self.base_channels = base_channels

        # Recorded so we can round-trip the architecture from a checkpoint
        # rather than relying on these defaults still being what they are today.
        self.config = dict(
            in_channels=in_channels, base_channels=base_channels,
            channel_mults=tuple(channel_mults), num_res_blocks=num_res_blocks,
            attn_resolutions=tuple(attn_resolutions), time_dim=time_dim,
            dropout=dropout, image_size=image_size, norm_groups=norm_groups,
        )

        # --- time embedding: sinusoids -> 2-layer MLP ----------------------
        # The raw sinusoidal features are a fixed, generic encoding of t. The
        # MLP gives the network a chance to learn a *task-specific* function of
        # the noise level before it gets broadcast to every ResBlock.
        self.time_mlp = nn.Sequential(
            nn.Linear(base_channels, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        # --- stem: lift RGB into feature space -----------------------------
        self.stem = nn.Conv2d(in_channels, base_channels, 3, padding=1)

        # --- down path -----------------------------------------------------
        # We record the channel count of every tensor we will later concatenate
        # as a skip, so the up path can size its ResBlocks correctly.
        self.down_blocks = nn.ModuleList()
        skip_channels = [base_channels]      # the stem output is also a skip
        ch = base_channels
        res = image_size
        visited_res = set()                  # every resolution the stages touch

        for level, mult in enumerate(channel_mults):
            out_ch = base_channels * mult
            visited_res.add(res)
            for _ in range(num_res_blocks):
                block = nn.ModuleList([ResBlock(ch, out_ch, time_dim, dropout, norm_groups)])
                ch = out_ch
                if res in attn_resolutions:
                    block.append(SelfAttention(ch, norm_groups))
                self.down_blocks.append(block)
                skip_channels.append(ch)
            # Downsample after every stage except the last (the last IS the
            # bottleneck resolution).
            if level != len(channel_mults) - 1:
                self.down_blocks.append(nn.ModuleList([Downsample(ch)]))
                skip_channels.append(ch)
                res //= 2

        # `attn_resolutions` is matched by ABSOLUTE equality against `res`, so a
        # requested resolution the stages never actually visit is simply ignored
        # — the attention layer vanishes with no error and the model silently
        # loses its only global-context mechanism. That is exactly what would
        # happen at a native 28x28 MNIST (stages 28 -> 14 -> 7, never 16), and
        # it is why data.py pads to 32. Fail loudly instead.
        unseen = set(attn_resolutions) - visited_res
        if unseen:
            raise ValueError(
                f"attn_resolutions {sorted(unseen)} are never reached by this "
                f"configuration. With image_size={image_size} and "
                f"channel_mults={tuple(channel_mults)}, the stages visit "
                f"{sorted(visited_res, reverse=True)}. Attention would be "
                f"silently dropped — pick a resolution from that list, or pad "
                f"the input so the stages line up."
            )

        # --- bottleneck ----------------------------------------------------
        # Two ResBlocks at the coarsest resolution (8x8), where the receptive
        # field already covers the whole image. No attention here: the 16x16
        # layer already provided the global wiring, and stacking a second one
        # buys little at 5M params.
        self.mid_block1 = ResBlock(ch, ch, time_dim, dropout, norm_groups)
        self.mid_block2 = ResBlock(ch, ch, time_dim, dropout, norm_groups)

        # --- up path (mirror of the down path) ------------------------------
        # num_res_blocks + 1 blocks per level: the extra one consumes the skip
        # produced by the corresponding Downsample (or, at the top level, the
        # stem output). Each block's input is [current features ; popped skip]
        # concatenated along channels — hence `ch + skip_channels.pop()`.
        self.up_blocks = nn.ModuleList()
        for level, mult in reversed(list(enumerate(channel_mults))):
            out_ch = base_channels * mult
            for i in range(num_res_blocks + 1):
                block = nn.ModuleList([
                    ResBlock(ch + skip_channels.pop(), out_ch, time_dim, dropout, norm_groups)
                ])
                ch = out_ch
                if res in attn_resolutions:
                    block.append(SelfAttention(ch, norm_groups))
                # Upsample at the end of the level, except at the top.
                if level != 0 and i == num_res_blocks:
                    block.append(Upsample(ch))
                    res *= 2
                self.up_blocks.append(block)

        # --- head ----------------------------------------------------------
        # Zero-initialized final conv: at step 0 the network predicts exactly
        # zero noise everywhere. That is a neutral, well-scaled starting point
        # (the target eps is zero-mean) and avoids a large random-output loss
        # spike in the first few hundred steps.
        self.out_norm = norm(ch, norm_groups)
        self.out_conv = nn.Conv2d(ch, in_channels, 3, padding=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Args:
            x: noised images x_t, shape (B, C, H, W).
            t: timesteps,        shape (B,), integer in [0, T-1].

        Returns:
            predicted noise, same shape as x.
        """
        # Shared time conditioning, computed once and handed to every ResBlock.
        t_emb = self.time_mlp(timestep_embedding(t, self.base_channels))

        h = self.stem(x)
        skips = [h]

        for block in self.down_blocks:
            for layer in block:
                h = layer(h, t_emb) if isinstance(layer, ResBlock) else layer(h)
            skips.append(h)

        h = self.mid_block1(h, t_emb)
        h = self.mid_block2(h, t_emb)

        for block in self.up_blocks:
            # Concatenate (not add) the matching down-path feature map. The
            # encoder discarded fine spatial detail on the way down; the skip
            # hands it back verbatim, and concatenation lets the decoder decide
            # how to weigh it against its own upsampled features instead of
            # forcing a fixed 1:1 sum.
            h = torch.cat([h, skips.pop()], dim=1)
            for layer in block:
                h = layer(h, t_emb) if isinstance(layer, ResBlock) else layer(h)

        return self.out_conv(F.silu(self.out_norm(h)))


if __name__ == "__main__":
    # Phase 2 understanding checkpoints (see notes/phase2_unet.md).
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(0)

    model = UNet().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    C, S = model.in_channels, model.image_size
    print(f"device: {device}")
    print(f"parameters: {n_params:,}")
    print(f"config: {model.config}")

    # --- Checkpoint 1: shapes round-trip on MPS ---------------------------
    x = torch.randn(4, C, S, S, device=device)
    t = torch.randint(0, 1000, (4,), device=device)
    out = model(x, t)
    print(f"\n[1] in {tuple(x.shape)} -> out {tuple(out.shape)}  "
          f"(match: {out.shape == x.shape})")

    # --- Checkpoint 2: time conditioning is really wired in ---------------
    # Same images, different timesteps -> the outputs must differ. If they were
    # identical, the time embedding would be silently disconnected and the model
    # would be trying to learn one denoiser for all 1000 noise levels at once.
    #
    # Note the head is zero-initialized (see __init__), so at init the model
    # outputs exactly zero for *every* input and this test would trivially
    # "pass" with a difference of 0 no matter how the network is wired. We
    # re-randomize the head here so the check actually probes the trunk.
    nn.init.normal_(model.out_conv.weight, std=0.02)
    model.eval()  # disable dropout so the only difference is t
    with torch.no_grad():
        a = model(x, torch.zeros(4, dtype=torch.long, device=device))
        b = model(x, torch.full((4,), 999, dtype=torch.long, device=device))
    print(f"[2] mean |eps(x,t=0) - eps(x,t=999)| = {(a - b).abs().mean():.6f}  "
          f"(must be > 0)")
    model.train()

    # --- Checkpoint 3: gradients are finite on every parameter ------------
    # Catches dead branches: any module that never reached the output would show
    # up here as a None gradient.
    loss = F.mse_loss(model(x, t), torch.randn_like(x))
    loss.backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None]
    nonfinite = [n for n, p in model.named_parameters()
                 if p.grad is not None and not torch.isfinite(p.grad).all()]
    print(f"[3] loss = {loss.item():.4f}   params without grad: {len(missing)}   "
          f"non-finite grads: {len(nonfinite)}")
    if missing:
        print(f"    MISSING: {missing}")

    # --- Checkpoint 4: a real training batch fits and is fast enough -------
    import time

    model.zero_grad(set_to_none=True)
    xb = torch.randn(128, C, S, S, device=device)
    tb = torch.randint(0, 1000, (128,), device=device)
    opt = torch.optim.Adam(model.parameters(), lr=2e-4)
    for i in range(6):  # first couple of steps include lazy MPS kernel compiles
        if i == 2:
            if device == "mps":
                torch.mps.synchronize()
            start = time.time()
        opt.zero_grad(set_to_none=True)
        F.mse_loss(model(xb, tb), torch.randn_like(xb)).backward()
        opt.step()
    if device == "mps":
        torch.mps.synchronize()
    per_step = (time.time() - start) / 4
    print(f"[4] batch 128 fwd+bwd+step: {per_step:.4f} s/step  "
          f"({128 / per_step:.0f} img/s)")

    # --- Checkpoint 5: the silent-attention-loss trap now fails loudly -----
    # At a native 28x28 the stages are 28 -> 14 -> 7, so attn_resolutions=(16,)
    # is never matched and attention would vanish without a word. This is the
    # reason data.py pads MNIST to 32x32.
    try:
        UNet(image_size=28, channel_mults=(1, 2, 4), attn_resolutions=(16,))
        print("[5] FAIL — image_size=28 silently dropped attention")
    except ValueError as e:
        print(f"[5] attention guard fires at image_size=28: {str(e)[:72]}...")
