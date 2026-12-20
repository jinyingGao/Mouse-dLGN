"""Paired grayscale classification with and without Shape initialization."""
import argparse
import csv
import random
from pathlib import Path

import numpy as np
import timm
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets as D, transforms as T

from analyze import DATASETS, GROUPS, REF
from pretrain import ARCH, NORM


def transforms(ds, train):
    if ds == "imagenet100":
        ops = ([T.RandomResizedCrop(224), T.RandomHorizontalFlip()] if train
               else [T.Resize(256), T.CenterCrop(224)])
        norm = NORM
    elif ds == "mnist":
        ops = [T.Resize(224)] + ([T.RandomCrop(224, padding=8)] if train else [])
        norm = T.Normalize((.5,) * 3, (.5,) * 3)
    else:
        ops = [T.Resize(224)] + ([T.RandomHorizontalFlip()] if train else [])
        norm = T.Normalize((.4914, .4822, .4465), (.2023, .1994, .2010))
    return T.Compose(ops + [T.Grayscale(3), T.ToTensor(), norm])


def loader(ds, root, train):
    transform = transforms(ds, train)
    if ds == "imagenet100":
        data = D.ImageFolder(root / ("train" if train else "val"), transform=transform)
        if data.classes != (REF / "imagenet100.txt").read_text().splitlines():
            raise ValueError("ImageNet-100 class IDs differ from the reference")
        size = 128320 if train else 5000
        batch, workers = (256 if train else 128), 4
    else:
        cls = D.MNIST if ds == "mnist" else D.CIFAR10
        data = cls(root=root, train=train, download=False, transform=transform)
        size = (60000 if ds == "mnist" else 50000) if train else 10000
        batch, workers = (128 if ds == "mnist" else 64), 2
    if len(data) != size:
        raise ValueError(f"Expected {size} observations, found {len(data)} at {root}")
    return DataLoader(data, batch_size=batch, shuffle=train, num_workers=workers, pin_memory=True)


def classifier(nclasses, seed, checkpoint=None):
    model = timm.create_model(ARCH, pretrained=False)
    model.head = nn.Linear(model.head.in_features, nclasses)
    nn.init.trunc_normal_(model.head.weight, std=.02)
    nn.init.zeros_(model.head.bias)
    if checkpoint is not None:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["seed"] != seed or state["epochs"] != 300:
            raise ValueError("Expected the same seed and 300 Shape epochs")
        missing, extra = model.load_state_dict(state["model"], strict=False)
        if set(missing) != {"head.weight", "head.bias"} or extra:
            raise ValueError(f"Incompatible backbone: {missing}, {extra}")
    return model


def epoch(model, batches, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    correct = total = 0
    total_loss = 0.
    with torch.set_grad_enabled(training):
        for x, y in batches:
            x, y = x.to(device), y.to(device)
            if training:
                optimizer.zero_grad()
            # One optimizer update per logical batch, including a shorter final batch.
            for inputs, labels in zip(x.split(128), y.split(128)):
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    logits = model(inputs)
                    loss = nn.functional.cross_entropy(logits, labels)
                if training:
                    (loss * (len(labels) / len(y))).backward()
                total_loss += loss.item() * len(labels)
                correct += (logits.argmax(1) == labels).sum().item()
                total += len(labels)
            if training:
                optimizer.step()
    return total_loss / total, correct / total


def run(seed, ds, group, root, out):
    path = out / ds / (group + ".csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Output exists: {path}. Use another run directory.")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    train, test = (loader(ds, root, flag) for flag in (True, False))
    ck = out / "shape/backbone.pt" if group == "pretrained" else None
    model = classifier(100 if ds == "imagenet100" else 10, seed, ck)
    device = torch.device("cuda")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=.01)
    with path.open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "train_acc", "test_acc"])
        for i in range(1, 101):
            loss, train_acc = epoch(model, train, device, optimizer)
            _, acc = epoch(model, test, device)
            writer.writerow([i, loss, train_acc, acc])
            f.flush()
            print(ds, seed, group, i, acc, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--dataset", choices=DATASETS, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--condition", choices=(*GROUPS, "both"), default="both")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.check:
        for split in (True, False):
            data = loader(args.dataset, args.root, split).dataset
            print(args.dataset, len(data), data[0][0].shape)
    else:
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("A BF16-capable CUDA GPU is required for training")
        for group in GROUPS if args.condition == "both" else [args.condition]:
            run(args.seed, args.dataset, group, args.root, args.runs / f"seed_{args.seed}")
