"""
ResNet model wrappers for UnifiedSplitting.

FP32 only, PyTorch eager mode only.
"""

import torch
import torchvision.models as models


def make_resnet18_fp32(device: str = 'cuda') -> torch.nn.Module:
    """
    Create a ResNet-18 model in FP32 eval mode.

    Args:
        device: Target device ('cuda' or 'cpu')

    Returns:
        ResNet-18 model in eval mode on specified device
    """
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model = model.to(device=device, dtype=torch.float32)
    model.eval()
    return model


def make_resnet50_fp32(device: str = 'cuda') -> torch.nn.Module:
    """
    Create a ResNet-50 model in FP32 eval mode.

    Args:
        device: Target device ('cuda' or 'cpu')

    Returns:
        ResNet-50 model in eval mode on specified device
    """
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    model = model.to(device=device, dtype=torch.float32)
    model.eval()
    return model


def get_model(model_name: str, device: str = 'cuda') -> torch.nn.Module:
    """
    Factory function to get a model by name.

    Args:
        model_name: One of 'resnet18' or 'resnet50'
        device: Target device

    Returns:
        Model in eval mode on specified device
    """
    if model_name == 'resnet18':
        return make_resnet18_fp32(device)
    elif model_name == 'resnet50':
        return make_resnet50_fp32(device)
    else:
        raise ValueError(f"Unknown model: {model_name}. Choose from 'resnet18', 'resnet50'")


class ResNetBackbone(torch.nn.Module):
    """
    ResNet backbone: all layers except the final FC layer.
    Output is the flattened avgpool features.
    """

    def __init__(self, base_model: torch.nn.Module):
        super().__init__()
        self.conv1 = base_model.conv1
        self.bn1 = base_model.bn1
        self.relu = base_model.relu
        self.maxpool = base_model.maxpool
        self.layer1 = base_model.layer1
        self.layer2 = base_model.layer2
        self.layer3 = base_model.layer3
        self.layer4 = base_model.layer4
        self.avgpool = base_model.avgpool

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return x


class ResNetFC(torch.nn.Module):
    """
    ResNet FC head only.
    """

    def __init__(self, base_model: torch.nn.Module):
        super().__init__()
        self.fc = base_model.fc

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


def split_resnet(model: torch.nn.Module, backbone_device: str = 'cuda',
                 fc_device: str = 'cpu') -> tuple:
    """
    Split a ResNet model into backbone (GPU) and FC (CPU) parts.

    Args:
        model: Full ResNet model
        backbone_device: Device for backbone ('cuda')
        fc_device: Device for FC layer ('cpu')

    Returns:
        Tuple of (backbone, fc_head)
    """
    backbone = ResNetBackbone(model)
    backbone = backbone.to(device=backbone_device, dtype=torch.float32)
    backbone.eval()

    fc_head = ResNetFC(model)
    fc_head = fc_head.to(device=fc_device, dtype=torch.float32)
    fc_head.eval()

    return backbone, fc_head


def make_split_resnet18(backbone_device: str = 'cuda',
                        fc_device: str = 'cpu') -> tuple:
    """
    Create split ResNet-18 (backbone on GPU, FC on CPU).

    Returns:
        Tuple of (backbone, fc_head)
    """
    full_model = make_resnet18_fp32(device='cpu')  # Load to CPU first
    return split_resnet(full_model, backbone_device, fc_device)


def make_split_resnet50(backbone_device: str = 'cuda',
                        fc_device: str = 'cpu') -> tuple:
    """
    Create split ResNet-50 (backbone on GPU, FC on CPU).

    Returns:
        Tuple of (backbone, fc_head)
    """
    full_model = make_resnet50_fp32(device='cpu')  # Load to CPU first
    return split_resnet(full_model, backbone_device, fc_device)
