import torch
from torch import nn
from torchvision import models


class TransferModel(nn.Module):
    def __init__(self, backbone: nn.Module, head: nn.Module):
        super().__init__()
        self.backbone = backbone
        self.head = head

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(inputs))


def resolve_weights(enum, name):
    if name is None:
        return None
    if name == "DEFAULT" or name not in enum.__members__:
        choices = [member for member in enum.__members__ if member != "DEFAULT"]
        raise ValueError(f"Unknown weights {name!r} for {enum.__name__}; use one of {choices} or null")
    return enum[name]


def _split_classifier(model, attribute, num_classes):
    head = getattr(model, attribute)
    if isinstance(head, nn.Linear):
        head = nn.Linear(head.in_features, num_classes)
    else:
        head[-1] = nn.Linear(head[-1].in_features, num_classes)
    setattr(model, attribute, nn.Identity())
    return TransferModel(model, head)


def mobilenet_v2(num_classes: int, *, weights) -> TransferModel:
    model = models.mobilenet_v2(weights=resolve_weights(models.MobileNet_V2_Weights, weights))
    return _split_classifier(model, "classifier", num_classes)


def efficientnet_b0(num_classes: int, *, weights) -> TransferModel:
    model = models.efficientnet_b0(weights=resolve_weights(models.EfficientNet_B0_Weights, weights))
    return _split_classifier(model, "classifier", num_classes)


def resnet50(num_classes: int, *, weights) -> TransferModel:
    model = models.resnet50(weights=resolve_weights(models.ResNet50_Weights, weights))
    return _split_classifier(model, "fc", num_classes)


LATE_BLOCKS = (
    (models.MobileNetV2, lambda net: net.features[17:]),
    (models.EfficientNet, lambda net: net.features[7:]),
    (models.ResNet, lambda net: net.layer4),
)


def late_blocks(model: TransferModel) -> nn.Module:
    for kind, select in LATE_BLOCKS:
        if isinstance(model.backbone, kind):
            return select(model.backbone)
    raise ValueError(f"No late blocks are defined for {type(model.backbone).__name__}")
