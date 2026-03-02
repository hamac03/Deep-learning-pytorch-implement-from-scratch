import torch
import torch.nn as nn
import torch.nn.functional as F

class ASPPConv(nn.Module):
    def __init__(self, in_channels, out_channels, dilation):
        super().__init__()
        # padding=dilation ensures the spatial dimensions remain unchanged
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, 
                              padding=dilation, dilation=dilation, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))

class ASPPPooling(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        # Captures global image-level context to prevent local confusion
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        size = x.shape[-2:]
        x = self.pool(x)
        x = self.relu(self.bn(self.conv(x)))
        # Upsample back to the feature map size before concatenation
        return F.interpolate(x, size=size, mode='bilinear', align_corners=False)

class ASPP(nn.Module):
    def __init__(self, in_channels, out_channels, atrous_rates):
        super().__init__()
        
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
        self.conv2 = ASPPConv(in_channels, out_channels, atrous_rates[0])
        self.conv3 = ASPPConv(in_channels, out_channels, atrous_rates[1])
        self.conv4 = ASPPConv(in_channels, out_channels, atrous_rates[2])
        
        self.image_pool = ASPPPooling(in_channels, out_channels)
        
        # Projects concatenated features and applies dropout for regularization
        self.project = nn.Sequential(
            nn.Conv2d(5 * out_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5)
        )

    def forward(self, x):
        res = [
            self.conv1(x),
            self.conv2(x),
            self.conv3(x),
            self.conv4(x),
            self.image_pool(x)
        ]
        x = torch.cat(res, dim=1)
        return self.project(x)