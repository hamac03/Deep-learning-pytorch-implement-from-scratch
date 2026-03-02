import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50, ResNet50_Weights

from .aspp import ASPP 

class DeepLabV3PlusDecoder(nn.Module):
    def __init__(self, num_classes, low_level_channels=256, low_level_proj_channels=48, aspp_channels=256):
        super().__init__()
        
        ## Best experiment low_level_proj_channels in paper is 48
        self.project_low_level = nn.Sequential(
            nn.Conv2d(low_level_channels, low_level_proj_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(low_level_proj_channels),
            nn.ReLU(inplace=True)
        )
        
        
        self.classifier = nn.Sequential(
            nn.Conv2d(aspp_channels + low_level_proj_channels, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(256, num_classes, kernel_size=1)
        )

    def forward(self, aspp_features, low_level_features):
        low_level = self.project_low_level(low_level_features)
        
        # Resize ASPP features to fit with low_level features
        aspp_features = F.interpolate(aspp_features, 
                                      size=low_level.shape[-2:], 
                                      mode='bilinear', 
                                      align_corners=False)
        
        x = torch.cat((aspp_features, low_level), dim=1)
        
        return self.classifier(x)


class DeepLabV3Plus(nn.Module):
    def __init__(self, num_classes=21, os=16, multi_grid=(1, 2, 4)):
        super().__init__()
        
        # 1. Configure Output Stride
        if os == 16:
            resnet = resnet50(weights=ResNet50_Weights.DEFAULT, 
                              replace_stride_with_dilation=[False, False, True])
            base_rate = 2
            aspp_rates = [6, 12, 18]
        elif os == 8:
            resnet = resnet50(weights=ResNet50_Weights.DEFAULT, 
                              replace_stride_with_dilation=[False, True, True])
            base_rate = 4
            aspp_rates = [12, 24, 36]
        else:
            raise ValueError("Output Stride must be 16 or 8.")

        # 2. Multi-Grid for layer4
        for i, block in enumerate(resnet.layer4):
            atrous_rate = base_rate * multi_grid[i]
            block.conv2.dilation = (atrous_rate, atrous_rate)
            block.conv2.padding = (atrous_rate, atrous_rate)

        # 3. Split Backbone into Low-Level and High-Level extractors
        self.backbone_low_level = nn.Sequential(
            resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool,
            resnet.layer1
        )
        
        self.backbone_high_level = nn.Sequential(
            resnet.layer2, resnet.layer3, resnet.layer4
        )
        
        in_channels = 2048 
        low_level_channels = 256 
        
        # 4. ASPP and Decoder
        self.aspp = ASPP(in_channels=in_channels, out_channels=256, atrous_rates=aspp_rates)
        self.decoder = DeepLabV3PlusDecoder(num_classes=num_classes, 
                                            low_level_channels=low_level_channels, 
                                            aspp_channels=256)

    def forward(self, x):
        input_size = x.shape[-2:] 
        
        low_level_features = self.backbone_low_level(x)
        high_level_features = self.backbone_high_level(low_level_features)
        
        aspp_features = self.aspp(high_level_features)
        
        out = self.decoder(aspp_features, low_level_features)
        out = F.interpolate(out, size=input_size, mode='bilinear', align_corners=False)
        
        return out


if __name__ == "__main__":
    model = DeepLabV3Plus(num_classes=21, os=16)

    summary(
        model,
        input_size=(2, 3, 512, 512),   
        col_names=["input_size", "output_size", "num_params", "trainable"],
        depth=3,                       
        device="cpu"                   
    )

    dummy_input = torch.randn(2, 3, 512, 512)
    output = model(dummy_input)

    print(f"\nInput shape : {dummy_input.shape}")
    print(f"Output shape: {output.shape}")