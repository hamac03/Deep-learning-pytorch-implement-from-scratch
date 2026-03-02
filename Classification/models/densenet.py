import torch
import torch.nn as nn

class BottleneckLayer(nn.Module):
    def __init__(self, in_channels, growth_rate):
        super().__init__()
        inter_channels = 4 * growth_rate
        self.relu = nn.ReLU()
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.conv1 = nn.Conv2d(in_channels, inter_channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(inter_channels)
        self.conv2 = nn.Conv2d(inter_channels, growth_rate, kernel_size=3, padding=1, bias=False)

    def forward(self, x):
        out = self.conv1(self.relu(self.bn1(x)))
        out = self.conv2(self.relu(self.bn2(out)))
        return torch.cat([x, out], 1)

class TransitionLayer(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.relu = nn.ReLU()
        self.bn = nn.BatchNorm2d(in_channels)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        out = self.conv(self.relu(self.bn(x)))
        out = self.pool(out)
        return out


class DenseNet(nn.Module):
    def __init__(self, growth_rate=32, block_config=(6, 12, 24, 16), reduction=0.5, num_classes=1000):
        super().__init__()
        self.growth_rate = growth_rate

        inter_channels = 4 * growth_rate
        self.relu = nn.ReLU()
        self.conv1 = nn.Conv2d(3, inter_channels, kernel_size=7, stride=2, padding=3)
        self.bn1 = nn.BatchNorm2d(inter_channels)
        self.pool1 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        layers = []
        for i, num_blocks in enumerate(block_config):
            layers.append(self._make_dense_block(num_blocks, inter_channels))
            inter_channels += num_blocks * growth_rate
            if i != len(block_config) - 1:
                out_channels = int(inter_channels * reduction)
                layers.append(TransitionLayer(inter_channels, out_channels))
                inter_channels = out_channels
        self.features = nn.Sequential(*layers)

        self.bn2 = nn.BatchNorm2d(inter_channels)
        self.fc = nn.Linear(inter_channels, num_classes)

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.pool1(out)
        out = self.features(out)
        out = self.relu(self.bn2(out))
        out = nn.functional.adaptive_avg_pool2d(out, (1, 1)).view(out.size(0), -1)
        out = self.fc(out)
        return out
    
    def _make_dense_block(self, num_layers, in_channels):
        layers = []
        for i in range(num_layers):
            layers.append(BottleneckLayer(in_channels + i * self.growth_rate, self.growth_rate))
        return nn.Sequential(*layers)

    
# model = DenseNet(growth_rate=32, block_config=(6, 12, 24, 16), reduction=0.5, num_classes=1000)
# # 1. Chuyển mô hình lên GPU
# device = "cuda" if torch.cuda.is_available() else "cpu"
# model.to(device)

# # 2. Gọi summary đúng cách
# from torchsummary import summary

# # LƯU Ý: Tham số thứ 2 là một tuple ghi kích thước (shape), KHÔNG PHẢI một tensor
# summary(model, input_size=(3, 224, 224), device=device)