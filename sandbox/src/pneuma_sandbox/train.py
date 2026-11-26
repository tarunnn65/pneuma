"""Train the 2D U-Net on synthetic shapes with nnU-Net's recipe.

Loss: binary cross-entropy + soft Dice, weighted equally (nnU-Net's default).
Optimiser: SGD with Nesterov momentum 0.99 and weight decay 3e-5. The learning rate follows
nnU-Net's "poly" schedule, falling from 0.01 to 0 over training. Gradient norm clipped to 12.

Run from the repo root (writes to sandbox/runs/<name>/):
    uv run python -m pneuma_sandbox.train --epochs 30
"""

import argparse
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from pneuma_sandbox.baselines import dice
from pneuma_sandbox.shapes import FreshShapesDataset, ShapesDataset
from pneuma_sandbox.unet import UNet

RUNS = Path(__file__).resolve().parents[2] / "runs"  # sandbox/runs


def default_device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


def soft_dice_loss(logits: torch.Tensor, masks: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """1 - Dice, using probabilities instead of a hard mask so that it has a gradient.

    Pooled over the whole batch, matching the evaluation metric. `eps` avoids 0/0.
    """
    p = torch.sigmoid(logits)
    overlap = (p * masks).sum()
    return 1 - (2 * overlap + eps) / (p.sum() + masks.sum() + eps)


def loss_fn(logits: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """BCE (every pixel counts equally) + soft Dice (only overlap with the blobs counts).

    BCE-with-logits applies the sigmoid and the log together, which stays accurate for
    very large or very small logits where sigmoid-then-log would round to log(0).
    """
    return F.binary_cross_entropy_with_logits(logits, masks) + soft_dice_loss(logits, masks)


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader: DataLoader, device: str) -> float:
    """Pooled Dice of hard masks (logit > 0, i.e. probability > 0.5) over everything in `loader`."""
    model.eval()
    preds, targets = [], []
    for images, masks in loader:
        preds.append((model(images.to(device)) > 0).float().cpu())
        targets.append(masks)
    return dice(torch.cat(preds).numpy(), torch.cat(targets).numpy())


@dataclass
class Config:
    epochs: int = 30
    batch_size: int = 16
    lr: float = 0.01
    seed: int = 0
    device: str = field(default_factory=default_device)


def train(cfg: Config, train_ds: Dataset, val_ds: Dataset) -> tuple[UNet, list[dict]]:
    """Train a fresh U-Net. Returns the model and one log entry per epoch."""
    torch.manual_seed(cfg.seed)
    model = UNet().to(cfg.device)
    opt = torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=0.99, nesterov=True, weight_decay=3e-5)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size)

    total_steps = cfg.epochs * len(train_loader)
    # Poly schedule: multiply the base lr by (1 - progress)^0.9, reaching 0 at the last step.
    poly = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: max(0.0, 1 - step / total_steps) ** 0.9)

    history = []
    for epoch in range(1, cfg.epochs + 1):
        if hasattr(train_ds, "set_epoch"):  # FreshShapesDataset: new images every epoch
            train_ds.set_epoch(epoch)
        model.train()
        start, losses = time.time(), []
        for images, masks in train_loader:
            images, masks = images.to(cfg.device), masks.to(cfg.device)
            loss = loss_fn(model(images), masks)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=12)  # guards against rare huge steps
            opt.step()
            poly.step()
            losses.append(loss.item())
        history.append({
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "first_batch_loss": losses[0],
            "val_dice": evaluate(model, val_loader, cfg.device),
            "lr_at_end": opt.param_groups[0]["lr"],
            "seconds": time.time() - start,
        })
        print(f"epoch {epoch:3d}  loss {history[-1]['train_loss']:.4f}  val Dice {history[-1]['val_dice']:.4f}"
              f"  ({history[-1]['seconds']:.0f} s)")
    return model, history


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the 2D U-Net on synthetic shapes.")
    parser.add_argument("--name", default="bce_dice_sgd")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--n-train", type=int, default=2000)
    parser.add_argument("--n-val", type=int, default=200)
    parser.add_argument("--fresh", action="store_true", help="new training images every epoch")
    args = parser.parse_args(argv)

    cfg = Config(epochs=args.epochs)
    train_ds = (FreshShapesDataset if args.fresh else ShapesDataset)(args.n_train, seed=0)
    model, history = train(cfg, train_ds, ShapesDataset(args.n_val, seed=1))

    out = RUNS / args.name
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "model.pt")
    (out / "history.json").write_text(json.dumps({"config": asdict(cfg), "history": history}, indent=2))
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
