"""
Train the 4-class recycling classifier (plastic, paper, glass, metal)
using transfer learning on MobileNetV2.

Usage:
    python src/train.py --data data/ --out models/classifier.pt

Expects data/train, data/val, data/test, each with 4 class subfolders
(output of prepare_data.py).

Training runs in two stages when pretrained ImageNet weights are available:
  1. Head only: the pretrained feature extractor is frozen and only the new
     4-class layer trains. Fast, and safe on a small dataset.
  2. Fine-tune: the last few MobileNet blocks are unfrozen and trained
     together with the head at a 10x lower learning rate. This adapts the
     high-level features (shapes, textures, shine) to trash specifically and
     is usually worth several points of accuracy over stage 1 alone.
The best checkpoint across both stages (by validation accuracy) is saved.
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import archs

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]  # ImageNet stats


def build_dataloaders(data_dir: Path, batch_size: int, img_size: int = 224, workers: int = 2):
    # Augmentation is tuned toward what the live webcam demo sees: items held
    # at different distances and angles, uneven room lighting, slight blur.
    train_tfms = transforms.Compose(
        [
            transforms.RandomResizedCrop(img_size, scale=(0.6, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.RandomRotation(20),
            transforms.RandomPerspective(distortion_scale=0.2, p=0.3),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.03),
            transforms.RandomApply([transforms.GaussianBlur(5, sigma=(0.1, 1.5))], p=0.2),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )
    eval_tfms = transforms.Compose(
        [
            transforms.Resize(int(img_size * 1.14)),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )

    train_ds = datasets.ImageFolder(data_dir / "train", transform=train_tfms)
    val_ds = datasets.ImageFolder(data_dir / "val", transform=eval_tfms)
    test_ds = datasets.ImageFolder(data_dir / "test", transform=eval_tfms)
    assert train_ds.classes == val_ds.classes == test_ds.classes
    print(f"Classes (index order): {train_ds.classes}")
    print(f"Images: train {len(train_ds)}, val {len(val_ds)}, test {len(test_ds)}")

    kw = dict(batch_size=batch_size, num_workers=workers)
    return (
        DataLoader(train_ds, shuffle=True, **kw),
        DataLoader(val_ds, shuffle=False, **kw),
        DataLoader(test_ds, shuffle=False, **kw),
        train_ds.classes,
    )


def build_model(arch: str, num_classes: int, device: torch.device):
    try:
        model = archs.create(arch, num_classes, pretrained=True)
        pretrained = True
    except Exception as e:
        # Some sandboxed/offline environments block download.pytorch.org.
        # Fall back to training from scratch rather than failing outright.
        # On an unrestricted machine the pretrained path above will work.
        print(f"Could not download pretrained weights ({e}); training from scratch instead.")
        model = archs.create(arch, num_classes, pretrained=False)
        pretrained = False

    if pretrained:
        for param in model.features.parameters():
            param.requires_grad = False
    return model.to(device), pretrained


def unfreeze_last_blocks(model, n_blocks: int):
    """Make the last n_blocks of the feature extractor trainable."""
    for block in model.features[-n_blocks:]:
        for param in block.parameters():
            param.requires_grad = True


def set_train_mode(model):
    """model.train(), except BatchNorm layers whose weights are frozen stay in
    eval mode. Otherwise their running mean/variance would drift toward this
    small dataset's statistics even though the layer is supposed to be frozen,
    which quietly degrades the pretrained features."""
    model.train()
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d) and not any(p.requires_grad for p in m.parameters()):
            m.eval()


def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    set_train_mode(model) if train else model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            if train:
                optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            if train:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * imgs.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += imgs.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate_detailed(model, loader, classes, device, tta: bool):
    """Accuracy, per-class accuracy, and a confusion matrix. With tta=True,
    averages each prediction with its mirrored image, same as infer.py."""
    model.eval()
    n = len(classes)
    confusion = [[0] * n for _ in range(n)]  # rows = true class, cols = predicted
    for imgs, labels in loader:
        imgs = imgs.to(device)
        probs = model(imgs).softmax(1)
        if tta:
            probs = (probs + model(torch.flip(imgs, dims=[3])).softmax(1)) / 2
        for t, p in zip(labels.tolist(), probs.argmax(1).tolist()):
            confusion[t][p] += 1
    total = sum(map(sum, confusion))
    acc = sum(confusion[i][i] for i in range(n)) / total
    per_class = {classes[i]: confusion[i][i] / max(1, sum(confusion[i])) for i in range(n)}
    return acc, per_class, confusion


def train_stage(name, model, loaders, criterion, optimizer, scheduler, epochs, device,
                state, out_path, classes, history, arch):
    train_loader, val_loader = loaders
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, True)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, optimizer, device, False)
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(val_loss)
        else:
            scheduler.step()
        print(
            f"[{name}] epoch {epoch:2d}/{epochs} | "
            f"train loss {train_loss:.3f} acc {train_acc:.3f} | "
            f"val loss {val_loss:.3f} acc {val_acc:.3f} | {time.time() - t0:.1f}s"
        )
        history.append({"stage": name, "epoch": epoch, "train_loss": train_loss,
                        "train_acc": train_acc, "val_loss": val_loss, "val_acc": val_acc})
        # Best = highest val accuracy, ties broken by lower val loss.
        if (val_acc, -val_loss) > (state["best_acc"], -state["best_loss"]):
            state["best_acc"], state["best_loss"] = val_acc, val_loss
            torch.save({"model_state": model.state_dict(), "classes": classes, "arch": arch}, out_path)
            print(f"  -> new best (val acc {val_acc:.3f}), saved to {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data", type=Path)
    ap.add_argument("--arch", default="mobilenet_v2", choices=sorted(archs.ARCHS))
    ap.add_argument("--seed", default=0, type=int)
    ap.add_argument("--epochs", default=10, type=int, help="stage 1 (head only) epochs")
    ap.add_argument("--finetune-epochs", default=8, type=int,
                    help="stage 2 epochs with the last blocks unfrozen (0 to skip)")
    ap.add_argument("--unfreeze-blocks", default=4, type=int,
                    help="how many of the last feature blocks to fine-tune (large number = all)")
    ap.add_argument("--batch-size", default=32, type=int)
    ap.add_argument("--lr", default=1e-3, type=float)
    ap.add_argument("--workers", default=2, type=int)
    ap.add_argument("--out", default="models/classifier.pt", type=Path)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available()
                          else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, val_loader, test_loader, classes = build_dataloaders(
        args.data, args.batch_size, workers=args.workers
    )
    model, pretrained = build_model(args.arch, len(classes), device)
    print(f"Architecture: {args.arch}")
    # Label smoothing keeps the model from becoming overconfident on a small
    # dataset, which also makes the live demo's confidence numbers more honest.
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    state = {"best_acc": -1.0, "best_loss": float("inf")}
    history = []
    loaders = (train_loader, val_loader)

    # Stage 1: head only (pretrained) or the whole network (scratch fallback).
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=2)
    train_stage("head" if pretrained else "scratch", model, loaders, criterion, opt, sched,
                args.epochs, device, state, args.out, classes, history, args.arch)

    # Stage 2: fine-tune the last blocks, starting from the best stage 1 weights.
    if pretrained and args.finetune_epochs > 0:
        model.load_state_dict(torch.load(args.out, map_location=device)["model_state"])
        unfreeze_last_blocks(model, args.unfreeze_blocks)
        ft_lr = args.lr / 10
        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=ft_lr, weight_decay=1e-4
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.finetune_epochs)
        print(f"\nStage 2: fine-tuning last {args.unfreeze_blocks} blocks at lr {ft_lr:g}")
        train_stage("finetune", model, loaders, criterion, opt, sched,
                    args.finetune_epochs, device, state, args.out, classes, history, args.arch)

    # Final held-out test evaluation using the best checkpoint.
    model.load_state_dict(torch.load(args.out, map_location=device)["model_state"])
    test_acc, _, _ = evaluate_detailed(model, test_loader, classes, device, tta=False)
    tta_acc, per_class, confusion = evaluate_detailed(model, test_loader, classes, device, tta=True)

    print(f"\nTest accuracy (best checkpoint):           {test_acc:.1%}")
    print(f"Test accuracy with flip TTA (as infer.py): {tta_acc:.1%}")
    print("Per-class accuracy (with TTA):")
    for cls, acc in per_class.items():
        print(f"  {cls:8s} {acc:.1%}")
    print("Confusion matrix (rows = true, columns = predicted):")
    print("          " + " ".join(f"{c[:7]:>7s}" for c in classes))
    for cls, row in zip(classes, confusion):
        print(f"  {cls[:7]:7s} " + " ".join(f"{v:7d}" for v in row))
    print("Charter target: >= 85%. " + ("MET" if tta_acc >= 0.85 else "NOT YET MET"))
    if not pretrained:
        print("NOTE: this run trained from scratch (no pretrained weights). "
              "Re-run on a machine that can reach download.pytorch.org for the real number.")

    with open(args.out.with_suffix(".history.json"), "w") as f:
        json.dump({"arch": args.arch, "best_val_acc": state["best_acc"], "history": history, "pretrained": pretrained, "test_acc": test_acc,
                   "test_acc_tta": tta_acc, "per_class": per_class,
                   "confusion": confusion, "classes": classes}, f, indent=2)


if __name__ == "__main__":
    main()
