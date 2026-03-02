import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from datasets import load_dataset
import numpy as np

class CutMix:
    """CutMix augmentation: mixes two images and their labels"""
    def __init__(self, alpha=1.0):
        self.alpha = alpha
    
    def __call__(self, images, labels):
        """Apply CutMix to a batch of images and labels"""
        batch_size = images.size(0)
        
        # Randomly select mixing indices
        index = torch.randperm(batch_size)
        
        # Sample lambda from Beta distribution
        lam = np.random.beta(self.alpha, self.alpha)
        
        # Random box location
        cut_ratio = np.sqrt(1.0 - lam)
        cut_h = int(images.size(2) * cut_ratio)
        cut_w = int(images.size(3) * cut_ratio)
        
        cx = np.random.randint(0, images.size(3))
        cy = np.random.randint(0, images.size(2))
        
        bbx1 = np.clip(cx - cut_w // 2, 0, images.size(3))
        bby1 = np.clip(cy - cut_h // 2, 0, images.size(2))
        bbx2 = np.clip(cx + cut_w // 2, 0, images.size(3))
        bby2 = np.clip(cy + cut_h // 2, 0, images.size(2))
        
        # Apply CutMix
        images_mixed = images.clone()
        images_mixed[:, :, bby1:bby2, bbx1:bbx2] = images[index, :, bby1:bby2, bbx1:bbx2]
        
        # Adjust lambda based on actual cut area
        lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (images.size(2) * images.size(3)))
        
        return images_mixed, labels, labels[index], lam

def get_imagenet_dataloader(split='train', batch_size=32, num_workers=10, cache_dir="Dataset", hf_token=None):
    # 1. Load dataset
    dataset = load_dataset(
        "ILSVRC/imagenet-1k",
        split=split,
        cache_dir=cache_dir,
        token=hf_token,
        # streaming=True
    )

    # 2. Định nghĩa Transform chuẩn cho ViT
    if split == 'train':
        # Enhanced augmentation strategy
        transform = transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(0.08, 1.0), ratio=(3./4., 4./3.)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.1),
            transforms.RandomRotation(degrees=8),
            transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            transforms.RandomAutocontrast(p=0.2),
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
            transforms.AutoAugment(transforms.AutoAugmentPolicy.IMAGENET),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.33))
        ])
    else:
        transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    # 3. Sử dụng .with_transform thay vì viết class CustomDataset
    def transform_fn(examples):
        # Chuyển đổi list ảnh sang tensor đã qua transform
        examples["pixel_values"] = [transform(image.convert("RGB")) for image in examples["image"]]
        return examples

    dataset = dataset.with_transform(transform_fn)

    # 4. DataLoader
    def collate_fn(examples):
        pixel_values = torch.stack([example["pixel_values"] for example in examples])
        labels = torch.tensor([example["label"] for example in examples])
        return pixel_values, labels

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=(split == 'train'),
        pin_memory=True,
        collate_fn=collate_fn
    )

    return dataloader