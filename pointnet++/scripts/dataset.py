"""
PyTorch Dataset for Maya archaeological remains segmentation from ALS blocks.

Each block is an .npz with:
  points: (N, 3) float32
  labels: (N,)   int64    -- 0..5 (ground, low/med/high veg, platform, building)

Class mapping (from Ziga Kokalj, ZRC SAZU, southern Chactun):
  ASPRS  2 -> 0 ground
  ASPRS  3 -> 1 low_veg
  ASPRS  4 -> 2 med_veg
  ASPRS  5 -> 3 high_veg
  ASPRS 13 -> 4 platform
  ASPRS 14 -> 5 building
  ASPRS 15 -> 6 aguada  (currently disabled: no aguada tiles yet)

Labels equal to -1 are ignored (unclassified, noise, etc.).
"""
import glob
import os

import numpy as np
import torch
from torch.utils.data import Dataset


# Training uses 6 classes for now. Switch to 7 and add "aguada" once
# tiles containing aguada (ASPRS 15) are available.
NUM_CLASSES = 6
CLASS_NAMES = ["ground", "low_veg", "med_veg", "high_veg", "platform", "building"]

# Classes considered "rare" for --require_rare filtering.
# Add 6 (aguada) once aguada tiles are available.
RARE_CLASSES = (4, 5)


def normalize_points(points: np.ndarray) -> np.ndarray:
    """Center at centroid, scale so max distance from centroid = 1."""
    centroid = points.mean(axis=0, keepdims=True)
    pts = points - centroid
    max_norm = np.linalg.norm(pts, axis=1).max()
    if max_norm > 0:
        pts = pts / max_norm
    return pts.astype(np.float32)


class MayaBlocksDataset(Dataset):
    def __init__(self, block_dir, split="train", val_frac=0.15, test_frac=0.15,
                 seed=42, require_rare=False, rare_classes=RARE_CLASSES):
        """
        block_dir: folder containing *.npz files
        split: 'train' | 'val' | 'test'
        require_rare: keep only blocks containing at least one rare class
        """
        all_files = sorted(glob.glob(os.path.join(block_dir, "*.npz")))
        if not all_files:
            raise FileNotFoundError(f"No .npz files in {block_dir}")

        if require_rare:
            kept = []
            for f in all_files:
                labels = np.load(f)["labels"]
                if any(np.isin(labels, rare_classes)):
                    kept.append(f)
            all_files = kept
            print(f"[dataset] require_rare=True -> kept {len(all_files)} blocks")

        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(all_files))
        n = len(all_files)
        n_test = int(n * test_frac)
        n_val = int(n * val_frac)
        test_idx = idx[:n_test]
        val_idx = idx[n_test:n_test + n_val]
        train_idx = idx[n_test + n_val:]

        split_map = {"train": train_idx, "val": val_idx, "test": test_idx}
        if split not in split_map:
            raise ValueError(f"split must be one of {list(split_map)}")
        self.files = [all_files[i] for i in split_map[split]]
        self.split = split
        print(f"[dataset] {split}: {len(self.files)} blocks")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        d = np.load(self.files[i])
        pts = normalize_points(d["points"])
        labels = d["labels"].astype(np.int64)
        return torch.from_numpy(pts), torch.from_numpy(labels)


def compute_class_weights(block_dir, max_blocks=None, num_classes=NUM_CLASSES):
    """
    Inverse-frequency class weights over a subset of blocks.
    Classes with zero points get weight 0 (they contribute no loss).

    Use as: criterion = nn.CrossEntropyLoss(weight=w, ignore_index=-1)
    """
    files = sorted(glob.glob(os.path.join(block_dir, "*.npz")))
    if max_blocks:
        files = files[:max_blocks]
    counts = np.zeros(num_classes, dtype=np.int64)
    for f in files:
        labels = np.load(f)["labels"]
        for c in range(num_classes):
            counts[c] += int((labels == c).sum())

    total = counts.sum()
    print("[dataset] class counts:", dict(enumerate(counts.tolist())))

    present = counts > 0
    weights = np.zeros(num_classes, dtype=np.float64)
    if present.any():
        freq = counts[present] / total
        w = 1.0 / freq
        w = w / w.mean()          # mean over PRESENT classes = 1
        weights[present] = w

    print("[dataset] class weights:", dict(enumerate(np.round(weights, 4).tolist())))
    return torch.tensor(weights, dtype=torch.float32)   