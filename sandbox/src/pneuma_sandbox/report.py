"""Report card for trained U-Nets: pixel Dice, and blob-level sensitivity and false alarms.

Every number is computed on the validation set train.py uses (200 images, seed 1), with
the model's probabilities cut at 0.5. Sensitivity is shown next to the ceiling: what a
perfect segmentation scores with the same matcher (touching ellipses merge into one blob).

Run from the repo root (reads and writes sandbox/runs/<name>/):
    uv run python -m pneuma_sandbox.report --runs bce_dice_sgd bce_dice_sgd_fresh
"""

import argparse
import json

import numpy as np
import torch
from torch.utils.data import DataLoader

from pneuma_sandbox.analysis import components, match_blobs
from pneuma_sandbox.baselines import dice
from pneuma_sandbox.shapes import ShapesDataset
from pneuma_sandbox.train import RUNS, default_device
from pneuma_sandbox.unet import UNet

N_VAL, VAL_SEED = 200, 1  # must match the validation set in train.py
CUTOFF = 0.5              # probability above which a pixel counts as blob
SIZE_BINS = {"<6": (0, 6), "6-10": (6, 10), ">=10": (10, np.inf)}  # equivalent radius, px


def size_bin(area: int) -> str:
    """Bin of a blob by equivalent radius: the radius of a circle with the same area."""
    r = np.sqrt(area / np.pi)
    return next(name for name, (lo, hi) in SIZE_BINS.items() if lo <= r < hi)


@torch.no_grad()
def predict(model: torch.nn.Module, ds: ShapesDataset, device: str) -> np.ndarray:
    """Probability maps, float32 of shape (len(ds), 128, 128). Batches of 16, as in training."""
    model.eval()
    probs = [torch.sigmoid(model(images.to(device))).cpu() for images, _ in DataLoader(ds, batch_size=16)]
    return torch.cat(probs)[:, 0].numpy()


def by_bin(blobs: list[tuple[int, bool]]) -> dict:
    """{bin: {"found", "total"}} plus "all", from (area, found) for every true blob."""
    table = {name: {"found": 0, "total": 0} for name in [*SIZE_BINS, "all"]}
    for area, found in blobs:
        for name in (size_bin(area), "all"):
            table[name]["found"] += int(found)
            table[name]["total"] += 1
    return table


def summarise(probs: np.ndarray, ds: ShapesDataset) -> dict:
    preds = probs > CUTOFF
    masks = np.stack([ds[i][1][0].numpy() for i in range(len(ds))]) == 1
    per_image = np.array([dice(p, m) for p, m in zip(preds, masks)])
    model_blobs, ceiling_blobs, alarm_areas, n_pred_blobs = [], [], [], 0
    for i, pred in enumerate(preds):
        ids = ds.instances(i)
        m = match_blobs(pred, ids)
        model_blobs += [(a, True) for *_, a in m.hits] + [(a, False) for _, a in m.misses]
        alarm_areas += [a for _, a in m.false_alarms]
        n_pred_blobs += components(pred)[1]
        c = match_blobs(ids > 0, ids)  # a perfect segmentation, for the ceiling
        ceiling_blobs += [(a, True) for *_, a in c.hits] + [(a, False) for _, a in c.misses]
    worst = np.argsort(per_image)[:5]
    return {
        "pooled_dice": dice(preds, masks),
        "per_image_dice": {"median": float(np.median(per_image)), "p10": float(np.percentile(per_image, 10)),
                           "worst": [(int(i), float(per_image[i])) for i in worst]},
        "sensitivity": {"model": by_bin(model_blobs), "ceiling": by_bin(ceiling_blobs)},
        "false_alarms": {"per_image": len(alarm_areas) / len(ds),
                         "by_size": {name: sum(size_bin(a) == name for a in alarm_areas) for name in SIZE_BINS}},
        "predicted_blobs": n_pred_blobs,
    }


def print_report(name: str, r: dict) -> None:
    d = r["per_image_dice"]
    print(f"\n== {name} ==\npooled Dice {r['pooled_dice']:.4f}   per image: median {d['median']:.3f}, "
          f"10th percentile {d['p10']:.3f}, worst {d['worst']}")
    print(f"{'radius':>8} {'model':>14} {'ceiling':>14}")
    for b in [*SIZE_BINS, "all"]:
        m, c = r["sensitivity"]["model"][b], r["sensitivity"]["ceiling"][b]
        print(f"{b:>8} {m['found']:>4}/{m['total']:<4}{m['found'] / max(m['total'], 1):.3f}"
              f" {c['found']:>4}/{c['total']:<4}{c['found'] / max(c['total'], 1):.3f}")
    fa = r["false_alarms"]
    print(f"false alarms per image {fa['per_image']:.2f}, by radius {fa['by_size']}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained U-Nets on the validation set.")
    parser.add_argument("--runs", nargs="+", default=["bce_dice_sgd", "bce_dice_sgd_fresh"])
    args = parser.parse_args(argv)
    device, ds = default_device(), ShapesDataset(N_VAL, seed=VAL_SEED)
    for name in args.runs:
        model = UNet().to(device)
        model.load_state_dict(torch.load(RUNS / name / "model.pt", map_location=device))
        report = summarise(predict(model, ds, device), ds)
        (RUNS / name / "report.json").write_text(json.dumps(report, indent=2))
        print_report(name, report)


if __name__ == "__main__":
    main()
