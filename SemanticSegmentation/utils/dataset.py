import torch
import numpy as np
import os
from torch.utils.data import Dataset
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2


class CityscapesDataset(Dataset):
    """
    Cityscapes Dataset for semantic segmentation
    
    Expected structure:
    cityscapes/
    ├── leftImg8bit/ (or images/)
    │   ├── train/
    │   ├── val/
    │   └── test/
    └── gtFine/
        ├── train/
        ├── val/
        └── test/
    """
    
    # Cityscapes class definitions
    CLASSES = [
        'road', 'sidewalk', 'building', 'wall', 'fence',
        'pole', 'traffic light', 'traffic sign', 'vegetation', 'terrain',
        'sky', 'person', 'rider', 'car', 'truck',
        'bus', 'train', 'motorcycle', 'bicycle'
    ]
    
    # Class ID to ignore (void/unlabeled)
    IGNORE_INDEX = 255
    
    # Cityscapes labelID to trainID mapping
    # This maps the 34 labelIDs to 19 trainIDs
    ID_TO_TRAINID = {
        0: 255,   # road
        1: 0,     # road
        2: 1,     # sidewalk
        3: 255,   # building
        4: 2,     # building
        5: 3,     # wall
        6: 4,     # fence
        7: 255,   # pole
        8: 5,     # pole
        9: 6,     # traffic light
        10: 7,    # traffic sign
        11: 255,  # vegetation
        12: 8,    # vegetation
        13: 9,    # terrain
        14: 255,  # sky
        15: 10,   # sky
        16: 11,   # person
        17: 12,   # rider
        18: 255,  # car
        19: 13,   # car
        20: 14,   # truck
        21: 15,   # bus
        22: 16,   # train
        23: 17,   # motorcycle
        24: 18,   # bicycle
        25: 255,  # void
        26: 255,  # etc (unused)
        27: 255,
        28: 255,
        29: 255,
        30: 255,
        31: 255,
        32: 255,
        33: 255,
        -1: 255   # void
    }
    
    def __init__(self, dataset_dir, split='train', transform=None, output_stride=1):
        """
        Args:
            dataset_dir: Path to Cityscapes root directory
            split: 'train', 'val', or 'test'
            transform: Albumentations transforms
            output_stride: For resizing if needed (1 = no resize)
        """
        self.dataset_dir = dataset_dir
        self.split = split
        self.transform = transform
        self.output_stride = output_stride
        self.ignore_index = self.IGNORE_INDEX
        
        if os.path.exists(os.path.join(dataset_dir, 'images')):
            img_folder = 'images'
        else:
            raise ValueError(f"'images' folder not found in {dataset_dir}")
        
        self.img_dir = os.path.join(dataset_dir, img_folder, split)
        self.mask_dir = os.path.join(dataset_dir, 'gtFine', split)
        
        self.images = []
        
        # Collect all image files
        for city in sorted(os.listdir(self.img_dir)):
            city_img_dir = os.path.join(self.img_dir, city)
            if not os.path.isdir(city_img_dir):
                continue
            
            for img_file in sorted(os.listdir(city_img_dir)):
                # Support both naming conventions
                if img_file.endswith(('.png', '.jpg', '.jpeg')):
                    # Filter out masks (they have specific patterns)
                    if '_gt' not in img_file:
                        self.images.append((city, img_file))
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        city, img_file = self.images[idx]
        
        # Load image
        img_path = os.path.join(self.img_dir, city, img_file)
        image = Image.open(img_path).convert('RGB')
        
        # Load mask - using labelTrainIds as requested
        base_name = img_file.rsplit('.', 1)[0]  # Remove extension
        # Cityscapes labelTrainIds naming convention
        mask_file = base_name.replace('_leftImg8bit', '') + '_gtFine_labelTrainIds.png'
        mask_path = os.path.join(self.mask_dir, city, mask_file)
        
        if not os.path.exists(mask_path):
            # Fallback to standard naming if replace didn't work as expected
            mask_file = base_name + '_gtFine_labelTrainIds.png'
            mask_path = os.path.join(self.mask_dir, city, mask_file)
        
        if not os.path.exists(mask_path):
            # Try labelIds as ultimate fallback
            mask_file = base_name.replace('_leftImg8bit', '') + '_gtFine_labelIds.png'
            mask_path = os.path.join(self.mask_dir, city, mask_file)
            
        mask = Image.open(mask_path)
        
        # Convert mask to numpy for processing
        mask_array = np.array(mask)
        
        # If it's a color image, convert to class IDs
        if len(mask_array.shape) == 3:
            mask_array = mask_array[:, :, 0]
        
        # Labels are already in 0-18 / 255 format in labelTrainIds.png
        # No additional mapping from labelID to trainID is needed
        # mask_array = self._labelid_to_trainid(mask_array)
        
        image = np.array(image)
        
        # Apply transforms
        if self.transform:
            augmented = self.transform(image=image, mask=mask_array)
            image = augmented['image']
            mask = augmented['mask']
            # Ensure mask is Long type
            if isinstance(mask, torch.Tensor):
                mask = mask.long()
            else:
                mask = torch.from_numpy(mask).long()
        else:
            # Default: just convert to tensor
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
            mask = torch.from_numpy(mask_array).long()
        
        return image, mask
    
    def _color_to_id(self, mask_rgb):
        """Convert RGB mask to class IDs if needed"""
        # This is a placeholder - Cityscapes provides labelIds directly
        # If you have color masks, implement the mapping here
        return mask_rgb[:, :, 0]  # Use first channel as ID
    
    
    @staticmethod
    def get_class_weights(dataset_dir, split='train'):
        """Calculate class weights for weighted cross-entropy"""
        class_counts = np.zeros(19)
        
        img_dir = os.path.join(dataset_dir, 'leftImg8bit', split)
        mask_dir = os.path.join(dataset_dir, 'gtFine', split)
        
        for city in os.listdir(img_dir):
            city_img_dir = os.path.join(img_dir, city)
            if not os.path.isdir(city_img_dir):
                continue
            
            for img_file in os.listdir(city_img_dir):
                if img_file.endswith('_leftImg8bit.png'):
                    mask_file = img_file.replace('_leftImg8bit.png', '_gtFine_labelIds.png')
                    mask_path = os.path.join(mask_dir, city, mask_file)
                    
                    if os.path.exists(mask_path):
                        mask = Image.open(mask_path)
                        mask_array = np.array(mask)
                        
                        for class_id in range(19):
                            class_counts[class_id] += np.sum(mask_array == class_id)
        
        # Calculate weights (inverse of class frequency)
        class_weights = 1.0 / (class_counts + 1e-6)
        class_weights = class_weights / class_weights.sum() * 19
        
        return torch.tensor(class_weights, dtype=torch.float32)


def get_cityscapes_loaders(
    dataset_dir,
    batch_size=16,
    num_workers=4,
    img_size=(1024, 512),
    augment=True
):
    """
    Create DataLoaders for Cityscapes
    
    Args:
        dataset_dir: Path to Cityscapes root directory
        batch_size: Batch size
        num_workers: Number of workers for DataLoader
        img_size: (height, width) for resizing
        augment: Whether to apply augmentations
    
    Returns:
        train_loader, val_loader, test_loader
    """
    
    # Define transforms
    if augment:
        train_transform = A.Compose([
            A.Resize(*img_size),
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.2),
            A.GaussNoise(p=0.1),
            A.Rotate(limit=10, p=0.5),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2()
        ], is_check_shapes=False)
    else:
        train_transform = A.Compose([
            A.Resize(*img_size),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2()
        ], is_check_shapes=False)
    
    val_transform = A.Compose([
        A.Resize(*img_size),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
        ToTensorV2()
    ], is_check_shapes=False)
    
    # Create datasets
    train_dataset = CityscapesDataset(dataset_dir, 'train', transform=train_transform)
    val_dataset = CityscapesDataset(dataset_dir, 'val', transform=val_transform)
    
    # Check if test split exists, otherwise use val split for testing
    test_split_exists = os.path.exists(os.path.join(dataset_dir, 'images', 'test')) or \
                        os.path.exists(os.path.join(dataset_dir, 'leftImg8bit', 'test'))
    
    if test_split_exists:
        test_dataset = CityscapesDataset(dataset_dir, 'test', transform=val_transform)
    else:
        # Use val split for testing if test split doesn't exist
        test_dataset = CityscapesDataset(dataset_dir, 'val', transform=val_transform)
    
    # Create DataLoaders
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader
