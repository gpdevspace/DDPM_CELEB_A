"""
Phase 1 — CelebA data pipeline.

Diffusion models expect image pixels normalized to [-1, 1] (so that pure noise
x_T ~ N(0, I) lives on the same scale as the data). This module handles:

    raw CelebA face (178 x 218)  ->  center-crop to 178 x 178  ->  resize to 32 x 32
    ->  tensor in [0, 1]  ->  normalize to [-1, 1]

    Target resolution is 32x32 (not the more common 64x64) — chosen after timing
    real forward+backward passes on the training machine (Apple M5, MPS backend):
    32x32 gets a full CelebA epoch in ~6-7 minutes vs ~26 minutes at 64x64, which
    keeps the whole train/inspect/retrain loop fast enough to stay interactive
    while still producing genuinely recognizable generated faces.

We pull CelebA from the Hugging Face mirror `nielsr/CelebA-faces` (just images,
already face-aligned) instead of torchvision.datasets.CelebA, whose Google-Drive
download is chronically rate-limited/broken.

Two entry points:
  * sample_images(n)     -> a few images fast, via streaming (no full download).
                            Used for Phase 1 visualization & quick sanity checks.
  * get_dataloader(...)  -> a shuffled DataLoader over the full (cached) set.
                            Used by the Phase 3 training loop.
"""

import os

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

HF_DATASET = "nielsr/CelebA-faces"
IMG_SIZE = 32
CELEBA_CROP = 178  # the aligned faces are 178 wide; crop the 218 height to match


def build_transform(image_size: int = IMG_SIZE):
    """PIL image -> normalized tensor in [-1, 1], shape (3, image_size, image_size)."""
    return transforms.Compose([
        transforms.CenterCrop(CELEBA_CROP),       # 178x218 -> 178x178 (centered)
        transforms.Resize(image_size),            # -> image_size x image_size
        transforms.ToTensor(),                    # -> (3,H,W) float in [0, 1]
        transforms.Lambda(lambda x: x * 2.0 - 1.0),  # [0,1] -> [-1,1]
    ])


def to_pil(x: torch.Tensor):
    """Inverse of the normalization, for visualization.
    Maps a [-1, 1] tensor (C,H,W) back to a uint8 PIL image.
    """
    x = (x.detach().cpu().clamp(-1, 1) + 1.0) / 2.0   # [-1,1] -> [0,1]
    return transforms.ToPILImage()(x)


class _CelebA(Dataset):
    """Wraps a Hugging Face map-style dataset and applies the transform,
    returning only the image tensor (this is unconditional generation — no labels).
    """

    def __init__(self, hf_dataset, transform):
        self.ds = hf_dataset
        self.transform = transform

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        img = self.ds[i]["image"].convert("RGB")
        return self.transform(img)


def get_dataloader(
    batch_size: int,
    image_size: int = IMG_SIZE,
    subset: int | None = None,
    subset_seed: int = 42,
    shuffle: bool = True,
    num_workers: int = 0,
) -> DataLoader:
    """Full (cached) CelebA as a shuffled DataLoader.

    The first call downloads & caches the dataset (~1.3 GB) via Hugging Face;
    later calls are instant. `subset=N` keeps a *random* N-image sample (used
    for the Phase 3a fast-prototype run, and for training on a moderate subset
    to trade dataset diversity for faster convergence to crisp samples).

    We explicitly shuffle before selecting rather than taking the first N
    images: CelebA mirrors may store images in an order correlated with
    identity, so `select(range(N))` on unshuffled data risks silently pulling
    a low-diversity slice (few unique people) instead of a broad random sample.
    """
    from datasets import load_dataset

    ds = load_dataset(HF_DATASET, split="train")
    if subset is not None:
        ds = ds.shuffle(seed=subset_seed).select(range(subset))
    dataset = _CelebA(ds, build_transform(image_size))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=True,
    )


CACHE_DIR = os.path.join(os.path.dirname(__file__), "data")


def sample_images(n: int = 8, image_size: int = IMG_SIZE, seed: int = 0) -> torch.Tensor:
    """Grab `n` CelebA images quickly, for visualization / quick checks.

    Returns a tensor of shape (n, 3, image_size, image_size) in [-1, 1].

    The first call streams the images from the HF mirror (no full download) and
    caches the result to `data/`. Later calls load the cache instantly — this
    avoids re-streaming (and re-hitting unauthenticated HF rate limits) every
    time we render a figure.
    """
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache = os.path.join(CACHE_DIR, f"sample_{n}_{image_size}.pt")
    if os.path.exists(cache):
        return torch.load(cache)

    from datasets import load_dataset

    tf = build_transform(image_size)
    ds = load_dataset(HF_DATASET, split="train", streaming=True)
    imgs = []
    for ex in ds:
        imgs.append(tf(ex["image"].convert("RGB")))
        if len(imgs) >= n:
            break
    batch = torch.stack(imgs)
    torch.save(batch, cache)
    return batch


if __name__ == "__main__":
    # Quick sanity: pull 4 images via streaming, check shape and value range.
    x = sample_images(4)
    print(f"batch shape: {tuple(x.shape)}  (expect (4, 3, 32, 32))")
    print(f"value range: [{x.min():.3f}, {x.max():.3f}]  (expect within [-1, 1])")
    print(f"dtype: {x.dtype}")
