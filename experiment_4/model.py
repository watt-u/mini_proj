from __future__ import annotations

import torch.nn as nn
from torchvision import models


def build_model(backbone: str, num_classes: int, pretrained: bool) -> nn.Module:
    normalized_backbone = backbone.lower()

    if normalized_backbone == "convnext_base":
        weights = models.ConvNeXt_Base_Weights.DEFAULT if pretrained else None
        model = models.convnext_base(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model

    if normalized_backbone == "densenet121":
        weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
        model = models.densenet121(weights=weights)
        in_features = model.classifier.in_features
        model.classifier = nn.Linear(in_features, num_classes)
        return model

    if normalized_backbone == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model

    if normalized_backbone == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        return model

    raise ValueError(
        f"Unsupported backbone '{backbone}'. Expected one of: convnext_base, densenet121, efficientnet_b0, resnet18"
    )


def split_backbone_and_head(model: nn.Module, backbone: str) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    normalized_backbone = backbone.lower()

    if normalized_backbone == "convnext_base":
        return list(model.features.parameters()), list(model.classifier.parameters())
    if normalized_backbone == "densenet121":
        return list(model.features.parameters()), list(model.classifier.parameters())
    if normalized_backbone == "efficientnet_b0":
        return list(model.features.parameters()), list(model.classifier.parameters())
    if normalized_backbone == "resnet18":
        head_parameters = list(model.fc.parameters())
        head_parameter_ids = {id(parameter) for parameter in head_parameters}
        backbone_parameters = [parameter for parameter in model.parameters() if id(parameter) not in head_parameter_ids]
        return backbone_parameters, head_parameters

    raise ValueError(
        f"Unsupported backbone '{backbone}'. Expected one of: convnext_base, densenet121, efficientnet_b0, resnet18"
    )
