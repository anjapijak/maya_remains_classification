r"""

Train PointNet++ (semantic segmentation) on Maya ALS blocks.

Usage (smoke test):
    python scripts\train_pointnet2.py --blocks .\blocks --epochs 1 --batch_size 4 --max_blocks 10 --out runs\smoke

Usage (real training, on GPU):
    python scripts\train_pointnet2.py --blocks .\blocks --epochs 100 --batch_size 8 --out runs\pointnet2
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter

# Make repo imports work
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "extern" / "pointnet2"))

from dataset import MayaBlocksDataset, compute_class_weights, NUM_CLASSES, CLASS_NAMES

# PointNet++ sem-seg model from the cloned repo
from models.pointnet2_sem_seg import get_model as get_pointnet2_semseg


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--blocks", required=True, help="folder with .npz blocks")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--num_points", type=int, default=8192)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--max_blocks", type=int, default=None,
                   help="cap each split to N blocks (for smoke tests)")
    p.add_argument("--out", required=True, help="output dir for checkpoints + logs")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--require_rare", action="store_true",
                   help="keep only blocks containing building/platform")
    return p.parse_args()


def seed_everything(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_loaders(args):
    train_ds = MayaBlocksDataset(args.blocks, split="train", require_rare=args.require_rare)
    val_ds   = MayaBlocksDataset(args.blocks, split="val",   require_rare=args.require_rare)
    test_ds  = MayaBlocksDataset(args.blocks, split="test",  require_rare=args.require_rare)

    if args.max_blocks:
        train_ds = Subset(train_ds, range(min(args.max_blocks, len(train_ds))))
        val_ds   = Subset(val_ds,   range(min(args.max_blocks, len(val_ds))))
        test_ds  = Subset(test_ds,  range(min(args.max_blocks, len(test_ds))))

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers)
    test_loader  = DataLoader(test_ds,  batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers)
    return train_loader, val_loader, test_loader


def pointnet2_forward(model, points):
    """
    The yanx27 PointNet++ sem-seg model expects (B, C, N) and returns (B, N, num_class).
    Our DataLoader gives (B, N, 3), so we transpose.
    """
    points = points.transpose(1, 2).contiguous()   # (B, 3, N)
    # return model(points)                           # (B, N, num_class)
    logits, _ = model(points)    # model returns (logits, l4_points)
    return logits


@torch.no_grad()
def evaluate(model, loader, criterion, device, num_classes):
    model.eval()
    total_loss = 0.0
    n_batches = 0
    # confusion matrix: rows = true, cols = pred
    cm = torch.zeros(num_classes, num_classes, dtype=torch.int64, device=device)

    for points, labels in loader:
        points = points.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = pointnet2_forward(model, points)              # (B, N, C)
        loss = criterion(logits.reshape(-1, num_classes), labels.reshape(-1))
        total_loss += loss.item()
        n_batches += 1

        preds = logits.argmax(dim=-1)                          # (B, N)
        for t, p in zip(labels.reshape(-1), preds.reshape(-1)):
            cm[t.long(), p.long()] += 1

    avg_loss = total_loss / max(n_batches, 1)
    cm_cpu = cm.cpu().numpy()

    # per-class metrics
    tp = np.diag(cm_cpu).astype(np.float64)
    fp = cm_cpu.sum(axis=0) - tp
    fn = cm_cpu.sum(axis=1) - tp
    precision = tp / np.clip(tp + fp, 1e-8, None)
    recall    = tp / np.clip(tp + fn, 1e-8, None)
    f1        = 2 * precision * recall / np.clip(precision + recall, 1e-8, None)

    present = cm_cpu.sum(axis=1) > 0
    miou = np.mean( (tp / np.clip(tp + fp + fn, 1e-8, None))[present] )

    metrics = {
        "loss": avg_loss,
        "mIoU": float(miou),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }
    return metrics


def print_metrics(prefix, metrics):
    print(f"{prefix} loss={metrics['loss']:.4f} mIoU={metrics['mIoU']:.4f}")
    for i, name in enumerate(CLASS_NAMES):
        print(f"  {name:>9}: P={metrics['precision'][i]:.3f} "
              f"R={metrics['recall'][i]:.3f} F1={metrics['f1'][i]:.3f}")


def main():
    args = parse_args()
    seed_everything(args.seed)
    os.makedirs(args.out, exist_ok=True)
    writer = SummaryWriter(log_dir=os.path.join(args.out, "tb"))

    device = torch.device(args.device)
    print(f"[train] device = {device}")

    train_loader, val_loader, test_loader = make_loaders(args)
    print(f"[train] train={len(train_loader.dataset)} val={len(val_loader.dataset)} test={len(test_loader.dataset)}")

    # Class weights: computed over the whole blocks folder (cheap, once)
    class_weights = compute_class_weights(args.blocks).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, ignore_index=-1)

    model = get_pointnet2_semseg(num_classes=NUM_CLASSES).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_miou = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        running_loss = 0.0
        n_batches = 0

        for points, labels in train_loader:
            points = points.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad()
            logits = pointnet2_forward(model, points)          # (B, N, C)
            loss = criterion(logits.reshape(-1, NUM_CLASSES), labels.reshape(-1))
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            n_batches += 1

        train_loss = running_loss / max(n_batches, 1)
        val_metrics = evaluate(model, val_loader, criterion, device, NUM_CLASSES)
        scheduler.step()

        dt = time.time() - t0
        print(f"[epoch {epoch:03d}] train_loss={train_loss:.4f} | "
              f"val_loss={val_metrics['loss']:.4f} val_mIoU={val_metrics['mIoU']:.4f} "
              f"({dt:.1f}s)")
        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("loss/val", val_metrics["loss"], epoch)
        writer.add_scalar("mIoU/val", val_metrics["mIoU"], epoch)

        # Save best
        if val_metrics["mIoU"] > best_miou:
            best_miou = val_metrics["mIoU"]
            ckpt = os.path.join(args.out, "best.pt")
            torch.save({"epoch": epoch, "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "val_mIoU": best_miou}, ckpt)
            print(f"  -> saved {ckpt} (val mIoU {best_miou:.4f})")

        # Always save last
        torch.save({"epoch": epoch, "model": model.state_dict()},
                   os.path.join(args.out, "last.pt"))

    # Final test with best checkpoint
    print("\n[train] loading best checkpoint and evaluating on test set...")
    ckpt = torch.load(os.path.join(args.out, "best.pt"), map_location=device)
    model.load_state_dict(ckpt["model"])
    test_metrics = evaluate(model, test_loader, criterion, device, NUM_CLASSES)
    print_metrics("[test]", test_metrics)
    writer.close()


if __name__ == "__main__":
    main()