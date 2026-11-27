"""Checks for pneuma_sandbox.report. The ones that need trained weights skip if the runs are missing
(sandbox/runs/ is not in git; recreate with `python -m pneuma_sandbox.train --fresh --name bce_dice_sgd_fresh`)."""

import json

import numpy as np
import pytest
import torch

from pneuma_sandbox.report import N_VAL, VAL_SEED, predict, size_bin, summarise
from pneuma_sandbox.shapes import ShapesDataset
from pneuma_sandbox.train import RUNS, default_device
from pneuma_sandbox.unet import UNet

FRESH = RUNS / "bce_dice_sgd_fresh"
needs_fresh_run = pytest.mark.skipif(not (FRESH / "model.pt").exists(), reason="trained fresh-data model not found")


@pytest.fixture(scope="module")
def val():
    return ShapesDataset(N_VAL, seed=VAL_SEED)


@pytest.fixture(scope="module")
def fresh_report(val):
    device = default_device()
    model = UNet().to(device)
    model.load_state_dict(torch.load(FRESH / "model.pt", map_location=device))
    return summarise(predict(model, val, device), val)


def test_size_bins_by_equivalent_radius():
    # A circle of radius r has area pi r^2. Lower edges belong to the bin above.
    assert size_bin(round(np.pi * 3**2)) == "<6"
    assert size_bin(int(np.ceil(np.pi * 6**2))) == "6-10"
    assert size_bin(int(np.floor(np.pi * 6**2))) == "<6"
    assert size_bin(round(np.pi * 20**2)) == ">=10"


def test_a_perfect_prediction_scores_exactly_the_ceiling(val):
    # Check (b): the ceiling inside the report equals the 346/398 measured separately,
    # and a perfect prediction's own row matches it, with Dice 1 everywhere and no false alarms.
    masks = np.stack([val[i][1][0].numpy() for i in range(len(val))])
    r = summarise(masks, val)  # probabilities of exactly 0 or 1
    assert r["sensitivity"]["ceiling"]["all"] == {"found": 346, "total": 398}
    assert r["sensitivity"]["model"] == r["sensitivity"]["ceiling"]
    assert r["pooled_dice"] == 1.0 and r["per_image_dice"]["median"] == 1.0
    assert r["false_alarms"]["per_image"] == 0


@needs_fresh_run
def test_pooled_dice_matches_the_training_log(fresh_report):
    # Check (a): the same number as train.evaluate logged at the last epoch, by another code path.
    logged = json.loads((FRESH / "history.json").read_text())["history"][-1]["val_dice"]
    assert fresh_report["pooled_dice"] == pytest.approx(logged, abs=1e-4)


@needs_fresh_run
def test_the_books_balance_on_real_predictions(fresh_report):
    # Check (c): every true blob is found or missed; every predicted blob is a hit or a false alarm.
    model = fresh_report["sensitivity"]["model"]["all"]
    alarms = round(fresh_report["false_alarms"]["per_image"] * N_VAL)
    assert model["total"] == 398
    assert model["found"] + alarms == fresh_report["predicted_blobs"]
    assert sum(fresh_report["false_alarms"]["by_size"].values()) == alarms
