"""
Phase 1 — MNIST data pipeline.

Diffusion models expect image pixels normalized to [-1, 1], so that pure noise
x_T ~ N(0, I) lives on the same scale as the data. This module handles:

    MNIST digit (28 x 28, grayscale)  ->  zero-pad to 32 x 32
    ->  float in [0, 1]  ->  normalize to [-1, 1]

Shapes are (1, 32, 32): ONE channel, not three. MNIST is grayscale.

MNIST is chosen because the whole project is scoped to a hard budget of 20
minutes total training time on an Apple M5 — about 3,800 gradient steps. Ten
classes of high-contrast strokes on a uniform background is a distribution that
genuinely converges in that budget, and every mechanism the project exists to
teach (Eq. 4, L_simple, Algorithm 2, EMA, slerp interpolation) is exercised on
it in full.

--- Why PAD 28 -> 32 rather than resize, or just train at 28? -----------------

This is the most instructive detail in the file, and it is a trap.

`unet.py` places its single self-attention layer by ABSOLUTE spatial size:
`attn_resolutions=(16,)`, matched by equality against the resolution as the
U-Net walks down its stages. At 32x32 the stages are 32 -> 16 -> 8, so the
match fires and attention lands at 16x16 as designed.

At a native 28x28 the stages would be 28 -> 14 -> 7. Sixteen never appears, so
the attention layer would be **silently dropped** — no error, no warning, just a
model quietly missing its only global-context mechanism. Padding to 32 keeps the
architecture, and every claim in `notes/phase2_unet.md` about it, exactly true.
(`unet.py` now also raises if a requested attention resolution is never visited,
so this can't recur.)

Padding is done on the raw uint8 pixels with zeros, BEFORE normalization. Order
matters: zero is the MNIST background, so a zero pad is invisible. If you padded
*after* mapping to [-1, 1] you would need fill=-1, and getting that wrong gives
every image a bright white border which the model dutifully learns to reproduce.

Two entry points:
  * sample_images(n)     -> a few images, for visualization / quick checks.
  * get_dataloader(...)  -> the training DataLoader (Phase 3).
"""

import os

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import MNIST

IMG_SIZE = 32
MNIST_NATIVE = 28
PAD = (IMG_SIZE - MNIST_NATIVE) // 2      # 2 pixels on every side

DATA_ROOT = os.path.join(os.path.dirname(__file__), "data")


def to_pil(x: torch.Tensor):
    """Inverse of the normalization, for visualization.
    Maps a [-1, 1] tensor (C,H,W) back to a uint8 PIL image.

    For C=1 this yields a mode-'L' (grayscale) image, which is what we want —
    the stacking helpers in visualize.py paste it onto an RGB canvas and PIL
    converts automatically.
    """
    x = (x.detach().cpu().clamp(-1, 1) + 1.0) / 2.0   # [-1,1] -> [0,1]
    return transforms.ToPILImage()(x)


def _load_mnist_tensor(train: bool = True, image_size: int = IMG_SIZE) -> torch.Tensor:
    """Load all of MNIST into one uint8 tensor of shape (N, 1, S, S).

    We go straight to `dataset.data` (already a uint8 tensor) instead of
    iterating PIL images through a torchvision transform pipeline. MNIST is only
    60k x 28 x 28 = 47 MB, so holding it in memory is free, and it removes a
    per-batch PIL decode + convert that would otherwise be ~5-10% of every
    training step. The arithmetic is identical to
    `Pad(2, fill=0) -> ToTensor() -> x*2-1`, just done once and vectorized.

    Kept as uint8 (61 MB padded) rather than float32 (245 MB); the cast to float
    and the shift to [-1, 1] happen per-sample, which is trivially cheap.
    """
    ds = MNIST(root=DATA_ROOT, train=train, download=True)
    x = ds.data.unsqueeze(1)                      # (N, 28, 28) -> (N, 1, 28, 28) uint8

    if image_size == IMG_SIZE:
        pad = (image_size - MNIST_NATIVE) // 2
        # F.pad takes (left, right, top, bottom). Zero = MNIST background.
        x = F.pad(x, (pad, pad, pad, pad), mode="constant", value=0)
    elif image_size != MNIST_NATIVE:
        # Escape hatch for other resolutions. Note the TUPLE form: the int form
        # of Resize scales the *shorter side* and preserves aspect ratio, which
        # only happens to give a square when the input is already square.
        x = F.interpolate(x.float(), size=(image_size, image_size),
                          mode="bilinear", align_corners=False).round().to(torch.uint8)

    return x.contiguous()


class _MNIST(Dataset):
    """Serves normalized image tensors in [-1, 1], shape (1, S, S).

    Note we return the image ALONE. `torchvision.datasets.MNIST` yields
    `(image, label)` tuples, and a Dataset that passed the tuple through would
    make the DataLoader hand back a *list* `[images, labels]` — which then fails
    confusingly inside q_sample. This is unconditional generation: the model
    never sees a class label, so the label is dropped here, deliberately.
    """

    def __init__(self, data_u8: torch.Tensor):
        self.data = data_u8

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, i):
        return self.data[i].float().div_(255.0).mul_(2.0).sub_(1.0)   # -> [-1, 1]


def get_dataloader(
    batch_size: int,
    image_size: int = IMG_SIZE,
    subset: int | None = None,
    subset_seed: int = 42,
    shuffle: bool = True,
    num_workers: int = 0,
    train: bool = True,
) -> DataLoader:
    """MNIST as a shuffled DataLoader of tensors in [-1, 1].

    `subset=N` keeps a *random* N-image sample — used for the Phase 3a overfit
    sanity run.

    We shuffle before selecting rather than taking the first N images. MNIST is
    not stored in random class order, so `data[:N]` would hand back a
    class-skewed slice while looking like a representative sample.
    """
    data = _load_mnist_tensor(train=train, image_size=image_size)

    if subset is not None:
        g = torch.Generator().manual_seed(subset_seed)
        idx = torch.randperm(data.shape[0], generator=g)[:subset]
        data = data[idx]

    return DataLoader(
        _MNIST(data),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=True,
    )


def sample_images(n: int = 8, image_size: int = IMG_SIZE, seed: int = 0) -> torch.Tensor:
    """Grab `n` MNIST images for visualization / quick checks.

    Returns a tensor of shape (n, 1, image_size, image_size) in [-1, 1].

    Drawn via a seeded permutation rather than `data[:n]`, so you get a spread of
    different digits instead of n near-copies of whatever sorts first.

    No caching layer: MNIST is a local ~10 MB file that loads in milliseconds, so
    there is nothing to amortize.
    """
    data = _load_mnist_tensor(train=True, image_size=image_size)
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(data.shape[0], generator=g)[:n]
    return data[idx].float().div_(255.0).mul_(2.0).sub_(1.0)   # -> [-1, 1]


if __name__ == "__main__":
    x = sample_images(4)
    print(f"batch shape: {tuple(x.shape)}  (expect (4, 1, 32, 32))")
    print(f"value range: [{x.min():.3f}, {x.max():.3f}]  (expect within [-1, 1])")
    print(f"dtype: {x.dtype}")

    # MNIST is mostly black background, which maps to exactly -1.0. A high
    # background fraction is a cheap one-line confirmation that BOTH the padding
    # (zeros, not ones) and the normalization (0 -> -1, not 0 -> 0) are correct.
    frac_bg = (x == -1.0).float().mean()
    print(f"background fraction: {frac_bg:.3f}  (expect ~0.8 for padded MNIST)")

    loader = get_dataloader(batch_size=16)
    batch = next(iter(loader))
    print(f"dataloader batch: {tuple(batch.shape)}  dtype {batch.dtype}  "
          f"(expect (16, 1, 32, 32), float32 — a tensor, NOT a [images, labels] list)")
