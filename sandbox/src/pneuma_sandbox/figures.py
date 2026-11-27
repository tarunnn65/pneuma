"""Figures for the 2D U-Net warm-up: a gallery of failures, and the effective receptive field.

Run from the repo root (writes PNGs into sandbox/runs/):
    uv run python -m pneuma_sandbox.figures
"""

import matplotlib

matplotlib.use("Agg")  # draw to files, no window
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Circle, Rectangle

from pneuma_sandbox.analysis import components, match_blobs
from pneuma_sandbox.baselines import dice
from pneuma_sandbox.report import CUTOFF, N_VAL, VAL_SEED, predict
from pneuma_sandbox.shapes import ShapesDataset
from pneuma_sandbox.train import RUNS, default_device
from pneuma_sandbox.unet import UNet

CENTRE = (64, 64)  # the output pixel whose receptive field is measured
WINDOW = (25, 95)  # rows/cols the convolutions can reach from CENTRE (measured in step 2)


def load(name: str, device: str) -> UNet:
    model = UNet().to(device)
    model.load_state_dict(torch.load(RUNS / name / "model.pt", map_location=device))
    return model


# --- Gallery ---

def pick_images(probs: np.ndarray, ds: ShapesDataset, n_worst: int = 6, n_typical: int = 2):
    """Indices of the n_worst lowest-Dice images, then n_typical from the middle; and all scores."""
    scores = np.array([dice(probs[i] > CUTOFF, ds[i][1][0].numpy() == 1) for i in range(len(ds))])
    order = np.argsort(scores)
    mid = len(order) // 2
    return [int(i) for i in [*order[:n_worst], *order[mid:mid + n_typical]]], scores


def gallery(probs: np.ndarray, ds: ShapesDataset, path) -> None:
    picks, scores = pick_images(probs, ds)
    fig, axes = plt.subplots(len(picks), 3, figsize=(9, 3 * len(picks)))
    for k, (row, i) in enumerate(zip(axes, picks)):
        image, ids, pred = ds[i][0][0].numpy(), ds.instances(i), probs[i] > CUTOFF
        m, (labels, _) = match_blobs(pred, ids), components(pred)
        row[0].imshow(image, cmap="gray")
        row[1].imshow(probs[i], cmap="magma", vmin=0, vmax=1)
        row[2].imshow(image, cmap="gray")
        # contour at 0.5 on a 0/1 array draws the region's outline.
        for colour, regions in [("lime", [ids == t for t, *_ in m.hits]), ("red", [ids == t for t, _ in m.misses]),
                                ("yellow", [labels == p for p, _ in m.false_alarms])]:
            for region in regions:
                row[2].contour(region, levels=[0.5], colors=colour, linewidths=1.2)
        row[2].contour(pred, levels=[0.5], colors="cyan", linewidths=0.6, linestyles="dashed")
        row[0].set_title(f"#{i}  Dice {scores[i]:.2f}" + ("  (typical)" if k >= len(picks) - 2 else ""))
        row[1].set_title(f"probability (max in blobs {probs[i][ids > 0].max():.2f})")
        row[2].set_title(f"{len(m.hits)} found, {len(m.misses)} missed, {len(m.false_alarms)} false alarms")
        for ax in row:
            ax.axis("off")
    fig.suptitle("green = found, red = missed, yellow = false alarm, dashed cyan = model's mask", y=1.0)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


# --- Effective receptive field ---

def input_gradient_map(model: torch.nn.Module, images: torch.Tensor, cy: int = CENTRE[0], cx: int = CENTRE[1]) -> np.ndarray:
    """Mean over images of |d output[cy, cx] / d input pixel|: shape (H, W).

    One backward pass for the whole batch: summing the outputs is safe because each image's
    output depends only on its own input (InstanceNorm normalises each image separately).
    """
    model.eval()
    x = images.clone().requires_grad_(True)       # (n, 1, H, W); we want gradients for the input
    model(x)[:, 0, cy, cx].sum().backward()       # fills x.grad with d output / d input
    return x.grad[:, 0].abs().mean(dim=0).detach().cpu().numpy()


def mass_radii(grad: np.ndarray, fractions=(0.5, 0.9), cy: int = CENTRE[0], cx: int = CENTRE[1]) -> list[float]:
    """Smallest radius around (cy, cx) whose disc holds each fraction of the total gradient."""
    yy, xx = np.mgrid[0:grad.shape[0], 0:grad.shape[1]]
    r = np.hypot(yy - cy, xx - cx).ravel()
    order = np.argsort(r, kind="stable")          # pixels from nearest to farthest
    held = np.cumsum(grad.ravel()[order]) / grad.sum()
    return [float(r[order][np.searchsorted(held, f)]) for f in fractions]


def window_radii(grad: np.ndarray) -> list[float]:
    """mass_radii of the gradient inside the conv window only: the local field, without the leak.

    The leak is thin but spread over 11,343 outside pixels, so on the whole map it would
    drag the 90% radius out into the haze. It is reported separately by outside_window.
    """
    lo, hi = WINDOW
    inside = np.zeros_like(grad)
    inside[lo:hi + 1, lo:hi + 1] = grad[lo:hi + 1, lo:hi + 1]
    return mass_radii(inside)


def outside_window(grad: np.ndarray) -> float:
    """Fraction of the gradient outside the conv window: the InstanceNorm leak."""
    # Sum the outside pixels directly, in float64: "1 - inside / total" in float32 leaves
    # rounding crumbs (~1e-7) even when every outside pixel is exactly 0.
    lo, hi = WINDOW
    outside = grad.astype(np.float64)
    outside[lo:hi + 1, lo:hi + 1] = 0
    return float(outside.sum() / grad.astype(np.float64).sum())


def erf_figure(maps: dict[str, np.ndarray], path) -> None:
    fig, axes = plt.subplots(1, len(maps), figsize=(6 * len(maps), 6))
    for ax, (name, grad) in zip(axes, maps.items()):
        r50, r90 = window_radii(grad)
        ax.imshow(np.log10(grad / grad.max() + 1e-6), cmap="viridis", vmin=-4, vmax=0)  # log: shows the leak too
        lo, hi = WINDOW
        ax.add_patch(Rectangle((lo - 0.5, lo - 0.5), hi - lo + 1, hi - lo + 1, fill=False, color="white", ls="--"))
        for r in (r50, r90):
            ax.add_patch(Circle(CENTRE[::-1], r, fill=False, color="red"))
        ax.set_title(f"{name}\ninside the window: 50% within {r50:.1f} px, 90% within {r90:.1f} px\n"
                     f"{outside_window(grad):.2%} outside the window", fontsize=10)
        ax.axis("off")
    fig.suptitle("log10 of |d output(64, 64) / d input|, mean over 50 validation images")
    fig.tight_layout(rect=(0, 0, 1, 0.94))  # leave room for the overall title
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main() -> None:
    device, ds = default_device(), ShapesDataset(N_VAL, seed=VAL_SEED)
    gallery(predict(load("bce_dice_sgd_fresh", device), ds, device), ds, RUNS / "bce_dice_sgd_fresh" / "gallery.png")

    images = torch.stack([ds[i][0] for i in range(50)])  # on the CPU: gradients are reproducible there
    torch.manual_seed(0)
    models = {"untrained (seed 0)": UNet(), "fixed set": load("bce_dice_sgd", "cpu"),
              "fresh data": load("bce_dice_sgd_fresh", "cpu")}
    maps = {name: input_gradient_map(m, images) for name, m in models.items()}
    erf_figure(maps, RUNS / "receptive_field.png")
    for name, g in maps.items():
        r50, r90 = window_radii(g)
        print(f"{name:20s} inside the window: r50 {r50:5.1f}  r90 {r90:5.1f}   outside the window {outside_window(g):.2%}")
    print(f"saved {RUNS / 'bce_dice_sgd_fresh' / 'gallery.png'} and {RUNS / 'receptive_field.png'}")


if __name__ == "__main__":
    main()
