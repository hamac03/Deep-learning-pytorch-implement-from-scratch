import torch
import torch.nn as nn

class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=stride, padding=1, groups=in_channels, bias=False)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn_d = nn.BatchNorm2d(in_channels)
        self.bn_p = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.bn_d(self.depthwise(x)))
        x = self.relu(self.bn_p(self.pointwise(x)))
        return x

class MobileNetv1(nn.Module):
    def __init__(self, num_classes=1000):
        super().__init__()
        self.initial_conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )

        self.layers = nn.Sequential(
            DepthwiseSeparableConv(32, 64, stride=1),
            DepthwiseSeparableConv(64, 128, stride=2),
            DepthwiseSeparableConv(128, 128, stride=1),
            DepthwiseSeparableConv(128, 256, stride=2),
            DepthwiseSeparableConv(256, 256, stride=1),
            DepthwiseSeparableConv(256, 512, stride=2),
            *[DepthwiseSeparableConv(512, 512, stride=1) for _ in range(5)],
            DepthwiseSeparableConv(512, 1024, stride=2),
            DepthwiseSeparableConv(1024, 1024, stride=1)
        )

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(1024, num_classes)
    def forward(self, x):
        x = self.initial_conv(x)
        x = self.layers(x)
        x = self.avgpool(x)
        x = x.reshape(x.shape[0], -1)
        x = self.fc(x)
        return x

# def MobileNetV1(num_classes=1000):
#     return MobileNetv1(num_classes=num_classes)

# model = MobileNetV1(num_classes=1000)
# # 1. Chuyển mô hình lên GPU
# device = "cuda" if torch.cuda.is_available() else "cpu"
# model.to(device)

# # 2. Gọi summary đúng cách
# from torchsummary import summary

# # LƯU Ý: Tham số thứ 2 là một tuple ghi kích thước (shape), KHÔNG PHẢI một tensor
# summary(model, input_size=(3, 224, 224), device=device)