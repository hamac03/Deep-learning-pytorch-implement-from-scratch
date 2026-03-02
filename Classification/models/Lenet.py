import torch
import torch.nn as nn

class LeNet(nn.Module):
    def __init__(self, num_classes=1000):
        super().__init__()
        self.relu = nn.ReLU()
        self.pool = nn.AvgPool2d(kernel_size=(2,2), stride=(2,2))
        
        # 1. Chỉnh in_channels=3 cho ảnh màu RGB của ImageNet
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=6, kernel_size=(5,5), stride=(1,1), padding=(0,0))
        
        self.conv2 = nn.Conv2d(in_channels=6, out_channels=16, kernel_size=(5,5), stride=(1,1), padding=(0,0))
        self.conv3 = nn.Conv2d(in_channels=16, out_channels=120, kernel_size=(5,5), stride=(1,1), padding=(0,0))
        
        self.fc1 = nn.Linear(in_features=120, out_features=84)
        
        # 2. Chỉnh out_features=1000 cho 1000 lớp của ImageNet-1k
        self.fc2 = nn.Linear(in_features=84, out_features=num_classes)

    def forward(self, x):
        # Input: (B, 3, 32, 32)
        x = self.pool(self.relu(self.conv1(x)))  # -> (B, 6, 14, 14)
        x = self.pool(self.relu(self.conv2(x)))  # -> (B, 16, 5, 5)
        x = self.relu(self.conv3(x))             # -> (B, 120, 1, 1)
        
        x = x.view(x.shape[0], -1)               # Flatten: (B, 120)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# # Test thử với input 3 kênh, kích thước 32x32
# model = LeNet()
# x = torch.randn(64, 3, 32, 32) 
# print(f"Output shape: {model(x).shape}") # Mong đợi: torch.Size([64, 1000])