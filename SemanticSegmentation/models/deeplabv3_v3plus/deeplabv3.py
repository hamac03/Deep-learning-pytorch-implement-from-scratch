import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50, ResNet50_Weights

from .aspp import ASPP 

class DeepLabV3(nn.Module):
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

            ## Only apply for conv2 3x3 kerner, so skip for conv1 1x1 and conv3 1x1
            block.conv2.dilation = (atrous_rate, atrous_rate)
            block.conv2.padding = (atrous_rate, atrous_rate)

        # 3. Backbone
        self.backbone = nn.Sequential(
            resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool,
            resnet.layer1, resnet.layer2, resnet.layer3, resnet.layer4
        )
        
        ## ResNet-50 layer4 output channels
        in_channels = 2048 
        
        # 4. ASPP and Classifier Head
        self.aspp = ASPP(in_channels=in_channels, out_channels=256, atrous_rates=aspp_rates)
        self.classifier = nn.Conv2d(256, num_classes, kernel_size=1)

    def forward(self, x):
        input_size = x.shape[-2:] 
        
        x = self.backbone(x)
        x = self.aspp(x)
        x = self.classifier(x)
        
        # Bilinear upsampling to match the original image resolution
        out = F.interpolate(x, size=input_size, mode='bilinear', align_corners=False)
        
        return out


# if __name__ == "__main__":
#     model = DeepLabV3(num_classes=21, os=16)
#     print(model)
#     dummy_input = torch.randn(2, 3, 512, 512)
#     output = model(dummy_input)
    
#     print(f"Input shape : {dummy_input.shape}")
#     print(f"Output shape: {output.shape}")

if __name__ == "__main__":
    from torchinfo import summary
    
    model = DeepLabV3(num_classes=21, os=16)

    summary(
        model,
        input_size=(2, 3, 512, 512),   # batch_size, channels, H, W
        col_names=["input_size", "output_size", "num_params", "trainable"],
        depth=3,
        device="cpu"
    )

    dummy_input = torch.randn(2, 3, 512, 512)
    output = model(dummy_input)

    print(f"Input shape : {dummy_input.shape}")
    print(f"Output shape: {output.shape}")