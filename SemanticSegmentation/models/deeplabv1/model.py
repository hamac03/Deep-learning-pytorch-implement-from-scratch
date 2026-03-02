import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import itertools
import numpy as np
from PIL import Image
import pydensecrf.densecrf as dcrf
import pydensecrf.utils

class VGG16_LargeFOV(nn.Module):
    def __init__(self, num_classes, init_weights=False):
        super().__init__()
        
        vgg16 = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1).features
        
        self.conv1 = nn.Sequential(*vgg16[:4])    # conv1_1, relu, conv1_2, relu
        self.pool1 = nn.MaxPool2d(3, stride=2, padding=1)
        
        self.conv2 = nn.Sequential(*vgg16[5:9])   # conv2_1, relu, conv2_2, relu
        self.pool2 = nn.MaxPool2d(3, stride=2, padding=1)
        
        self.conv3 = nn.Sequential(*vgg16[10:16]) # conv3_1, 3_2, 3_3 + relus
        self.pool3 = nn.MaxPool2d(3, stride=2, padding=1)
        
        self.conv4 = nn.Sequential(*vgg16[17:23]) # conv4_1, 4_2, 4_3 + relus
        self.pool4 = nn.MaxPool2d(3, stride=1, padding=1) # Stride 1 giữ resolution
        
        # Block 5: Thay đổi dilation sang 2
        self.conv5 = nn.Sequential(*vgg16[24:30]) # conv5_1, 5_2, 5_3 + relus
        for layer in self.conv5:
            if isinstance(layer, nn.Conv2d):
                layer.dilation = (2, 2)
                layer.padding = (2, 2)
                
        self.pool5 = nn.MaxPool2d(3, stride=1, padding=1)
        self.pool_avg = nn.AvgPool2d(3, stride=1, padding=1)
        
        # Lớp Classifier (LargeFOV)
        self.conv67 = nn.Sequential(
            # FC6 -> Conv 3x3, dilation 12
            nn.Conv2d(512, 1024, kernel_size=3, padding=12, dilation=12),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.5),
            # FC7 -> Conv 1x1
            nn.Conv2d(1024, 1024, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.5),
            # FC8 -> Classifier
            nn.Conv2d(1024, num_classes, kernel_size=1)
        )

        if init_weights:
            self._initialize_weights()

    def _initialize_weights(self):
        # Chỉ khởi tạo lớp conv67 vì các lớp trước đã có weights ImageNet
        for m in self.conv67:
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        input_size = x.shape[-2:]
        x = self.pool1(self.conv1(x))
        x = self.pool2(self.conv2(x))
        x = self.pool3(self.conv3(x))
        x = self.pool4(self.conv4(x))
        x = self.pool_avg(self.pool5(self.conv5(x)))
        x = self.conv67(x)
        
        # Upsample to match original resolution
        x = F.interpolate(x, size=input_size, mode='bilinear', align_corners=True)
        return x

class DenseCRF():
    def __init__(self, iter_max, bi_w, bi_xy_std, bi_rgb_std, pos_w, pos_xy_std):
        self.iter_max = iter_max
        self.bi_w = bi_w
        self.bi_xy_std = bi_xy_std
        self.bi_rgb_std = bi_rgb_std
        self.pos_w = pos_w
        self.pos_xy_std = pos_xy_std

    def __call__(self, image, prob_map):
        # image: (C, H, W) Tensor, prob_map: (Num_classes, H, W) Tensor
        C, H, W = prob_map.shape
        image = image.permute(1, 2, 0).cpu().numpy().astype(np.uint8)
        prob_map = prob_map.cpu().numpy()
        
        U = pydensecrf.utils.unary_from_softmax(prob_map)
        U = np.ascontiguousarray(U)
        image = np.ascontiguousarray(image)
        
        d = dcrf.DenseCRF2D(W, H, C)
        d.setUnaryEnergy(U)
        # Spatial-only Gaussian term
        d.addPairwiseGaussian(sxy=self.pos_xy_std, compat=self.pos_w)
        # Color-dependent Bilateral term
        d.addPairwiseBilateral(sxy=self.bi_xy_std, srgb=self.bi_rgb_std, rgbim=image, compat=self.bi_w)

        Q = d.inference(self.iter_max)
        return np.array(Q).reshape((C, H, W))

class DeepLab_v1():
    def __init__(self, num_classes, gpu_id=0, weight_file=None):
        self.num_classes = num_classes
        self.gpu = gpu_id
        torch.cuda.set_device(self.gpu)

        self.model = VGG16_LargeFOV(self.num_classes).cuda(self.gpu)
        if weight_file:
            self.model.load_state_dict(torch.load(weight_file, map_location=f'cuda:{self.gpu}'))
        
        # Chuẩn hóa ImageNet
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(-1, 1, 1).cuda(self.gpu)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(-1, 1, 1).cuda(self.gpu)
        self.best_mIoU = 0.

    def grid_search(self, data, iter_max, bi_ws, bi_xy_stds, bi_rgb_stds, pos_ws, pos_xy_stds):
        self.model.eval()
        with torch.no_grad():
            for bi_w, bi_xy_std, bi_rgb_std, pos_w, pos_xy_std in itertools.product(bi_ws, bi_xy_stds, bi_rgb_stds, pos_ws, pos_xy_stds):
                tps = torch.zeros(self.num_classes).cuda(self.gpu)
                total_inter = torch.zeros(self.num_classes).cuda(self.gpu)
                total_union = torch.zeros(self.num_classes).cuda(self.gpu)
                
                crf_tool = DenseCRF(iter_max, bi_w, bi_xy_std, bi_rgb_std, pos_w, pos_xy_std)
                
                for i, (image, label) in enumerate(data):
                    if i == 100: break # Giới hạn test 100 sample cho nhanh
                    
                    # image: (B, C, H, W), label: (B, H, W)
                    image_cuda = image.cuda(self.gpu).float().div(255)
                    image_norm = (image_cuda - self.mean) / self.std
                    
                    output = self.model(image_norm)
                    # Upsample bằng F.interpolate cho nhanh
                    output = F.interpolate(output, size=label.shape[1:], mode='bilinear', align_corners=True)
                    output = F.softmax(output, dim=1)

                    for j in range(image.shape[0]): # Duyệt qua batch
                        # CRF
                        prob_crf = crf_tool(image[j], output[j])
                        predict = np.argmax(prob_crf, axis=0)
                        predict = torch.from_numpy(predict).cuda(self.gpu)
                        
                        target = label[j].cuda(self.gpu)
                        mask = (target != 255) # Bỏ qua vùng ignore
                        
                        for cls in range(self.num_classes):
                            inter = ((predict == cls) & (target == cls) & mask).sum()
                            union = (((predict == cls) | (target == cls)) & mask).sum()
                            total_inter[cls] += inter
                            total_union[cls] += union

                mIoU = torch.mean(total_inter / (total_union + 1e-10))
                print(f"Params: bi_w:{bi_w}, bi_xy:{bi_xy_std} | mIoU: {mIoU.item()*100:.2f}%")
                
                if mIoU > self.best_mIoU:
                    self.best_mIoU = mIoU
                    print("--- New Best mIoU! ---")

    def inference(self, image_path, iter_max, bi_w, bi_xy_std, bi_rgb_std, pos_w, pos_xy_std):
        self.model.eval()
        image_pil = Image.open(image_path).convert('RGB')
        img_np = np.array(image_pil).transpose(2, 0, 1) # (C, H, W)
        img_tensor = torch.from_numpy(img_np).float()
        
        with torch.no_grad():
            x = img_tensor.unsqueeze(0).cuda(self.gpu).div(255)
            x = (x - self.mean) / self.std
            
            output = self.model(x)
            output = F.interpolate(output, size=img_np.shape[1:], mode='bilinear', align_corners=True)
            output = F.softmax(output, dim=1)[0]
            
            crf_tool = DenseCRF(iter_max, bi_w, bi_xy_std, bi_rgb_std, pos_w, pos_xy_std)
            predict = crf_tool(img_tensor, output)
            return np.argmax(predict, axis=0)


if __name__ == "__main__":
    model = DeepLab_v1(num_classes=21, gpu_id=0)
    import torchinfo
    torchinfo.summary(model.model, input_size=(1, 3, 224, 224))