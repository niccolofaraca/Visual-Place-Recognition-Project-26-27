import torch
import torch.nn.functional as F
from torchvision import models

from models.salad import SALAD


class ResNetDescriptor(torch.nn.Module):
    def __init__(
        self,
        aggregation="gem",
        pretrained=False,
        backbone_training="full",
        backbone_name="resnet50",
        truncate=False,
    ):
        super().__init__()
        if backbone_training not in {"frozen", "partial", "full"}:
            raise ValueError(f"Unsupported backbone training mode: {backbone_training}")
        if aggregation not in {"gem", "avg", "salad"}:
            raise ValueError(f"Unsupported aggregation: {aggregation}")

        if backbone_name == "resnet50":
            weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            resnet = models.resnet50(weights=weights)
            feature_dim = 1024 if truncate else 2048
        elif backbone_name == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            resnet = models.resnet18(weights=weights)
            feature_dim = 256 if truncate else 512
        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}")

        self.backbone_training = backbone_training
        self.backbone_name = backbone_name
        self.backbone = resnet
        self.aggregation = aggregation
        self.truncate = truncate
        if aggregation == "salad":
            if truncate:
                self.salad = SALAD(
                    in_channels=feature_dim,
                    num_clusters=64,
                    cluster_dim=64,
                    hidden_dim=256,
                    token_dim=128,
                )
            else:
                self.salad = SALAD(
                    in_channels=feature_dim,
                    num_clusters=32,
                    cluster_dim=64,
                    hidden_dim=256,
                    token_dim=64,
                )
            self.output_dim = self.salad.output_dim
        else:
            self.salad = None
            self.output_dim = feature_dim
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(backbone_training == "full")

        if backbone_training == "partial":
            last_layer = self.backbone.layer3 if truncate else self.backbone.layer4

            for parameter in last_layer.parameters():
                parameter.requires_grad_(True)

    def forward(self, images):
        features = self.extract_features(images)
        descriptors = self.pool_features(features)
        return F.normalize(descriptors.flatten(1), p=2, dim=1)

    def extract_features(self, images):
        """Return the required spatial feature map from the ResNet backbone."""
        x = self.backbone.conv1(images)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)

        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)

        if not self.truncate:
            x = self.backbone.layer4(x)

        return x


    def pool_features(self, features):
        """Aggregate a spatial feature map into one vector per image."""
        if self.aggregation == "avg":
            return F.adaptive_avg_pool2d(features, 1)
        if self.aggregation == "salad":
            return self.salad(features)
        return self.gem_pool(features)

    def gem_pool(self, features):
        """TODO: implement GeM pooling and return shape [batch, channels, 1, 1]."""
        raise NotImplementedError("Students should implement GeM pooling.")

    def train(self, mode=True):
        super().train(mode)
        for module in self.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                module.eval()
        return self
