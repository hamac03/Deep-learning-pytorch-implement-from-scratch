import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50, ResNet50_Weights

from .ppm import PyramidPoolingModule

class PSPNet(nn.Module):
    """
    Pyramid Scene Parsing Network (PSPNet) implementation.
    Standard ResNet-50 backbone with Dilated Convolutions.
    """
    def __init__(self, num_classes=21, os=16, use_aux=False):
        super(PSPNet, self).__init__()
        
        # 1. Configure Output Stride
        # For PSPNet, OS=8 is preferred, but OS=16 is common for efficiency.
        if os == 16:
            resnet = resnet50(weights=ResNet50_Weights.DEFAULT, 
                              replace_stride_with_dilation=[False, False, True])
        elif os == 8:
            resnet = resnet50(weights=ResNet50_Weights.DEFAULT, 
                              replace_stride_with_dilation=[False, True, True])
        else:
            raise ValueError("Output Stride must be 16 or 8.")

        # ResNet stages
        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        
        # 2. Pyramid Pooling Module
        # In ResNet-50, layer4 output channels is 2048
        self.ppm = PyramidPoolingModule(in_channels=2048, pool_sizes=(1, 2, 3, 6))
        
        # 3. Final Prediction Head
        # PPM output channels: 2048 + (2048 // 4) * 4 = 4096
        self.classifier = nn.Sequential(
            nn.Conv2d(4096, 512, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=0.1),
            nn.Conv2d(512, num_classes, kernel_size=1)
        )
        
        # 4. Optional Auxiliary branch (from layer3)
        self.use_aux = use_aux
        if self.use_aux:
            self.aux = nn.Sequential(
                nn.Conv2d(1024, 256, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.Dropout2d(p=0.1),
                nn.Conv2d(256, num_classes, kernel_size=1)
            )

    def forward(self, x):
        input_size = x.shape[-2:]
        
        # Backbone
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x_aux = self.layer3(x)
        x = self.layer4(x_aux)
        
        # PPM
        x = self.ppm(x)
        
        # Final prediction
        x = self.classifier(x)
        out = F.interpolate(x, size=input_size, mode='bilinear', align_corners=True)
        
        if self.training and self.use_aux:
            aux_out = self.aux(x_aux)
            aux_out = F.interpolate(aux_out, size=input_size, mode='bilinear', align_corners=True)
            return out, aux_out
        
        return out

if __name__ == "__main__":
    from torchinfo import summary
    
    # Test OS=16
    model = PSPNet(num_classes=19, os=16, use_aux=True)
    
    summary(
        model,
        input_size=(2, 3, 512, 1024),   # batch_size, channels, H, W
        col_names=["input_size", "output_size", "num_params", "trainable"],
        depth=3,
        device="cpu"
    )

    dummy_input = torch.randn(2, 3, 512, 1024)
    model.train() # Check auxiliary output
    outputs = model(dummy_input)
    if isinstance(outputs, tuple):
        print(f"Main output shape: {outputs[0].shape}")
        print(f"Aux output shape : {outputs[1].shape}")
    else:
        print(f"Output shape: {outputs.shape}")
