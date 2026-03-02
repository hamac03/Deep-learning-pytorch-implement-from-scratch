import torch
import torch.nn as nn
import torch.nn.functional as F

class SegFormerHead(nn.Module):
    def __init__(self, in_channels=[32, 64, 160, 256], embedding_dim=256, num_classes=19):
        super().__init__()
        
        self.linear_layers = nn.ModuleList([
            nn.Conv2d(ch, embedding_dim, kernel_size=1) for ch in in_channels
        ])
        
        self.linear_fuse = nn.Sequential(
            nn.Conv2d(embedding_dim * 4, embedding_dim, kernel_size=1),
            nn.BatchNorm2d(embedding_dim),
            nn.ReLU(inplace=True)
        )
        
        self.classifier = nn.Conv2d(embedding_dim, num_classes, kernel_size=1)

    def forward(self, inputs):
        """
        F1: H/4, W/4
        F2: H/8, W/8
        F3: H/16, W/16
        F4: H/32, W/32
        """
        c1, c2, c3, c4 = inputs
        
        target_size = c1.size()[2:] # H, W
        
        n, _, _, _ = c1.shape
        
        out1 = self.linear_layers[0](c1) # Shape: H/4
        
        out2 = self.linear_layers[1](c2) # Shape: H/8
        out2 = F.interpolate(out2, size=target_size, mode='bilinear', align_corners=False) # Shape: H/8 -> H/4
        
        out3 = self.linear_layers[2](c3) # Shape: H/16
        out3 = F.interpolate(out3, size=target_size, mode='bilinear', align_corners=False) # Shape:H/16 -> H/4
        
        out4 = self.linear_layers[3](c4) # Shape: H/32
        out4 = F.interpolate(out4, size=target_size, mode='bilinear', align_corners=False) # Shape: H/32 -> H/4
        
        out = torch.cat([out1, out2, out3, out4], dim=1) # Shape: [N, 4*embedding_dim, H/4, W/4]
        
        out = self.linear_fuse(out) # Shape: [N, 4*embedding_dim, H/4, W/4] -> [N, embedding_dim, H/4, W/4]
        out = self.classifier(out) # Shape: [N, num_classes, H/4, W/4]
        
        return out
