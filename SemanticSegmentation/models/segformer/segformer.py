import torch
import torch.nn as nn
from torch import Tensor
from torch.nn import functional as F
from .heads import SegFormerHead
from .mit_hg import MiTBackbone

class SegFormer(nn.Module):
    def __init__(self, backbone_name: str = 'nvidia/mit-b0', num_classes: int = 19) -> None:
        super().__init__()
        self.backbone = MiTBackbone(backbone_name)
        self.decode_head = SegFormerHead(self.backbone.channels, 256 if 'b0' in backbone_name or 'b1' in backbone_name else 768, num_classes)

    def forward(self, x: Tensor) -> Tensor:
        y = self.backbone(x)
        y = self.decode_head(y)   # 4x reduction in image size
        y = F.interpolate(y, size=x.shape[2:], mode='bilinear', align_corners=False)    # to original image shape
        return y


if __name__ == '__main__':
    model = SegFormer(backbone_name='nvidia/mit-b0', num_classes=19)
    x = torch.zeros(1, 3, 512, 512)
    y = model(x)
    print(y.shape)