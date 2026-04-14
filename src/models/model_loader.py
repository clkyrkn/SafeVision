import torch.nn as nn
from torchvision import models


def get_model(model_name: str = "resnet18", num_classes: int = 43, pretrained: bool = True):
    """
    Loads a classification model and adapts the final layer for GTSRB.
    """

    if model_name == "resnet18":
        if pretrained:
            weights = models.ResNet18_Weights.DEFAULT
        else:
            weights = None

        model = models.resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        return model

    raise ValueError(f"Unsupported model: {model_name}")        #right now only using resnet18 