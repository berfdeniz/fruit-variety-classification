import pytest
import torch
from torch import nn

from fruitcls.train import build_model


@pytest.mark.parametrize("builder", ["baseline_cnn", "compact_residual_cnn"])
def test_scratch_model_forward_and_backward(builder):
    model = build_model({
        "num_classes": 20,
        "model": {"builder": f"fruitcls.models.scratch:{builder}"},
    })
    images = torch.rand(2, 3, 100, 100)
    labels = torch.tensor([0, 19])

    logits = model(images)
    assert logits.shape == (2, 20)
    assert torch.isfinite(logits).all()

    nn.functional.cross_entropy(logits, labels).backward()
    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
    assert model[-1].weight.grad.abs().sum() > 0


def test_compact_residual_parameter_budget():
    model = build_model({
        "num_classes": 20,
        "model": {"builder": "fruitcls.models.scratch:compact_residual_cnn"},
    })
    assert sum(parameter.numel() for parameter in model.parameters()) < 1_000_000
