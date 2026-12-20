"""Train a ViT-B/16 on the Shape dLGN dissimilarity matrix."""
import argparse
from pathlib import Path

import lightning as L
import timm
import torch
import torch.nn.functional as F
from lightning.pytorch.callbacks import ModelCheckpoint
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from analyze import REF
from prepare import FILES, images, target

ARCH = "vit_base_patch16_224"
NORM = T.Normalize((.485, .456, .406), (.229, .224, .225))


class Shape(Dataset):
    def __init__(self, root):
        self.paths = [root / name for name in FILES]
        self.transform = T.Compose([T.Resize(256), T.RandomCrop(224), T.ToTensor(), NORM])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            return self.transform(im.convert("RGB")), i


def alignment(features, ids, rdm):
    """Count each unordered image pair once, without self comparisons."""
    i, j = torch.triu_indices(len(ids), len(ids), offset=1, device=ids.device)
    with torch.autocast(features.device.type, enabled=False):
        z = F.normalize(features.float(), dim=-1)
        distances = 1 - z @ z.T
        return F.mse_loss(distances[i, j], rdm[ids[i], ids[j]])


class Align(L.LightningModule):
    def __init__(self, rdm):
        super().__init__()
        self.net = timm.create_model(ARCH, pretrained=False, num_classes=0)
        self.net.init_weights()  # Repeat initialization as in the original training module.
        self.register_buffer("rdm", torch.as_tensor(rdm, dtype=torch.float32), persistent=False)

    def forward(self, x):
        _, layers = self.net.forward_intermediates(x, return_prefix_tokens=True)
        return torch.cat([layer[1].squeeze(1) for layer in layers[:3]], dim=1)

    def training_step(self, batch, batch_idx):
        x, ids = batch
        z = self(x)
        if self.trainer.world_size > 1:
            z = self.all_gather(z, sync_grads=True).flatten(0, 1)
            ids = self.all_gather(ids).flatten()
        loss = alignment(z, ids, self.rdm)
        self.log("train_loss", loss, on_epoch=True, on_step=False, sync_dist=True)
        return loss

    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.parameters(), lr=5e-4, weight_decay=.1)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=1e-4, total_steps=self.trainer.estimated_stepping_batches, pct_start=.3)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "step"}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--images", type=Path, default=Path("data/shape"))
    p.add_argument("--rdm", type=Path, default=REF / "target_rdm.npy")
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--devices", type=int, choices=[1, 2])
    args = p.parse_args()
    devices = args.devices or (2 if args.seed == 0 else 1)
    out = args.runs.resolve() / f"seed_{args.seed}" / "shape"
    final = out / "backbone.pt"
    if final.exists():
        raise FileExistsError(final)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A BF16-capable CUDA GPU is required for training")
    images(args.images)
    torch.set_float32_matmul_precision("high")
    L.seed_everything(args.seed, workers=True)
    model = Align(target(args.rdm))
    loader = DataLoader(Shape(args.images), batch_size=64 // devices, shuffle=True,
                        drop_last=True, num_workers=4, pin_memory=True)
    save = ModelCheckpoint(dirpath=out, save_last=True, save_top_k=0, every_n_epochs=5)
    trainer = L.Trainer(accelerator="gpu", devices=devices, precision="bf16-mixed",
                        strategy="ddp_find_unused_parameters_true" if devices == 2 else "auto",
                        deterministic=True, max_epochs=300, default_root_dir=out,
                        callbacks=[save], logger=L.pytorch.loggers.CSVLogger(str(out)))
    last = out / "last.ckpt"
    trainer.fit(model, loader, ckpt_path=str(last) if last.exists() else None)
    if trainer.is_global_zero and trainer.current_epoch == 300:
        torch.save({"seed": args.seed, "epochs": 300, "model": model.net.state_dict()},
                   final.with_suffix(".tmp"))
        final.with_suffix(".tmp").replace(final)


if __name__ == "__main__":
    main()
