"""Checks for pneuma_sandbox.train: the loss, its starting value, and that training can learn at all."""

import math

import pytest
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from pneuma_sandbox.shapes import ShapesDataset
from pneuma_sandbox.train import Config, loss_fn, soft_dice_loss, train
from pneuma_sandbox.unet import UNet

MASK = torch.tensor([[1.0, 1.0, 0.0, 0.0]])  # half blob, half background


def confident(pattern):
    """Logits that say `pattern` with near certainty: +20 where 1, -20 where 0."""
    return 40 * pattern - 20


def test_perfect_prediction_has_near_zero_loss():
    assert loss_fn(confident(MASK), MASK) < 1e-3


def test_confidently_wrong_prediction_has_high_loss():
    wrong = loss_fn(confident(1 - MASK), MASK)
    assert wrong > 10          # BCE ~ 20 per pixel, plus Dice loss ~ 1


def test_predicting_all_background_gives_the_worst_dice():
    # BCE alone would score this low when blobs are rare; Dice does not.
    assert soft_dice_loss(confident(torch.zeros_like(MASK)), MASK) == pytest.approx(1.0, abs=1e-4)


def test_soft_dice_equals_hard_dice_when_the_model_is_certain():
    pred = torch.tensor([[1.0, 0.0, 1.0, 0.0]])  # 1 of 2 blob pixels found, 1 false alarm
    assert soft_dice_loss(confident(pred), MASK) == pytest.approx(1 - 2 * 1 / (2 + 2), abs=1e-4)


@pytest.fixture
def batch():
    return next(iter(DataLoader(ShapesDataset(16, seed=0), batch_size=16)))


def test_loss_with_all_zero_logits_is_exactly_predicted(batch):
    # Zero the head, so every logit is exactly 0 (p = 0.5 everywhere). Then BCE = ln 2 and
    # soft Dice loss = 1 - f / (0.5 + f) for blob fraction f, with no randomness involved.
    images, masks = batch
    model = UNet()
    torch.nn.init.zeros_(model.head.weight)
    torch.nn.init.zeros_(model.head.bias)
    with torch.no_grad():
        logits = model(images)
    f = masks.mean().item()
    assert F.binary_cross_entropy_with_logits(logits, masks).item() == pytest.approx(math.log(2), abs=1e-4)
    assert soft_dice_loss(logits, masks).item() == pytest.approx(1 - f / (0.5 + f), abs=1e-4)


@pytest.mark.parametrize("seed", range(5))
def test_soft_dice_at_random_initialisation_matches_the_prediction(batch, seed):
    # With random weights the logits' mean drifts (-0.6 to +0.45 over 20 seeds), which moves
    # BCE between ~0.5 and ~0.95, so BCE is not checked here. Soft Dice barely moves.
    images, masks = batch
    torch.manual_seed(seed)
    with torch.no_grad():
        logits = UNet()(images)
    f = masks.mean().item()
    assert soft_dice_loss(logits, masks).item() == pytest.approx(1 - f / (0.5 + f), abs=0.02)


def test_can_memorise_four_images():
    # Check (c): if model + loss + optimiser cannot overfit 4 images, something is broken.
    four = ShapesDataset(4, seed=0)
    _, history = train(Config(epochs=100, batch_size=4), four, four)
    assert history[-1]["val_dice"] > 0.95
