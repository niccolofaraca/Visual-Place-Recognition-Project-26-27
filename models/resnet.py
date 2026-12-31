import torch
import torch.nn.functional as F
from torchvision import models

from models.gem import GeM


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
        if aggregation not in {"gem", "avg"}:
            raise ValueError(f"Unsupported aggregation: {aggregation}")

        if backbone_name == "resnet50":
            weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            resnet = models.resnet50(weights=weights)
            self.output_dim = 1024 if truncate else 2048
        elif backbone_name == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            resnet = models.resnet18(weights=weights)
            self.output_dim = 256 if truncate else 512
        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}")

        self.backbone_training = backbone_training
        self.backbone_name = backbone_name
        self.backbone = resnet
        self.aggregation = aggregation
        self.truncate = truncate
        self.gem = GeM(p=3.0, eps=1e-6, flatten=False) if aggregation == "gem" else None
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(backbone_training == "full")

        if backbone_training == "partial":
                    last_layer = self.backbone.layer3 if truncate else self.backbone.layer4
        
                    for parameter in last_layer.parameters():
                        parameter.requires_grad_(True)

    @property
    def p(self):
        """Return the learnable GeM pooling exponent when using GeM aggregation."""
        if self.gem is None:
            raise AttributeError("Parameter 'p' is only available when aggregation='gem'.")
        return self.gem.p
        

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
        return self.gem_pool(features)

    def gem_pool(self, features):
        """Use GeM pooling and return shape [batch, channels, 1, 1]."""
        if self.gem is None:
            raise ValueError("GeM pooling requires aggregation='gem'.")
        return self.gem(features)


    def train(self, mode=True):
        super().train(mode)
        for module in self.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                module.eval()
        return self
