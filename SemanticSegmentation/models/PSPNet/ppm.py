import torch
import torch.nn as nn
import torch.nn.functional as F

class PyramidPoolingModule(nn.Module):
    def __init__(self, in_channels, pool_sizes=(1, 2, 3, 6)):
        super().__init__()
        
        out_channels = in_channels // len(pool_sizes)
        
        self.stages = nn.ModuleList([
            self._make_stage(in_channels, out_channels, size) 
            for size in pool_sizes
        ])
        
    def _make_stage(self, in_channels, out_channels, size):
        prior = nn.AdaptiveAvgPool2d(output_size=(size, size))
        conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        bn = nn.BatchNorm2d(out_channels)
        relu = nn.ReLU(inplace=True)
        return nn.Sequential(prior, conv, bn, relu)
        
    def forward(self, x):
        h, w = x.size(2), x.size(3)
        pyramids = [x]
        for stage in self.stages:
            pooled = stage(x)
            upsampled = F.interpolate(pooled, size=(h, w), mode='bilinear', align_corners=True)
            pyramids.append(upsampled)
            
        return torch.cat(pyramids, dim=1)

if __name__ == "__main__":
    # Test PPM
    dummy_input = torch.randn(2, 2048, 60, 60)
    ppm = PyramidPoolingModule(in_channels=2048)
    output = ppm(dummy_input)
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    print(ppm)
    # Expect 2048 + (2048 // 4) * 4 = 4096 channels
