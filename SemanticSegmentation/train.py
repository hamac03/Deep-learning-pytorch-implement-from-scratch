"""
Complete training pipeline for semantic segmentation on Cityscapes
Supports: UNet, DeepLabV1, DeepLabV3, DeepLabV3+
"""

import torch
import torch.nn as nn
import argparse
import os
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from utils.trainer import SemanticSegmentationTrainer
from utils.dataset import get_cityscapes_loaders
from config import get_config, print_config

# Import models
from models.unet.model import UNET
from models.deeplabv1.model import VGG16_LargeFOV
from models.deeplabv3_v3plus.deeplabv3 import DeepLabV3
from models.deeplabv3_v3plus.deeplabv3plus import DeepLabV3Plus
from models.segformer.segformer import SegFormer
from models.PSPNet.pspnet import PSPNet


def get_model(model_name, num_classes=19):
    """Get segmentation model by name"""
    
    if model_name.lower() == 'unet':
        model = UNET(in_channels=3, out_channels=num_classes, features=[64, 128, 256, 512])
    
    elif model_name.lower() == 'deeplabv1':
        model = VGG16_LargeFOV(num_classes=num_classes)
    
    elif model_name.lower() == 'deeplabv3':
        model = DeepLabV3(num_classes=num_classes, os=16)
    
    elif model_name.lower() == 'deeplabv3plus':
        model = DeepLabV3Plus(num_classes=num_classes, os=16)
    
    elif model_name.lower() == 'segformer':
        model = SegFormer(backbone_name='nvidia/mit-b1', num_classes=num_classes)
    
    elif model_name.lower() == 'pspnet':
        model = PSPNet(num_classes=num_classes, os=16, use_aux=True)
    
    else:
        raise ValueError(f"Unknown model: {model_name}")
    
    return model


def main():
    parser = argparse.ArgumentParser(description='Train semantic segmentation model')
    
    # Dataset
    parser.add_argument('--dataset_dir', type=str, default=None,
                       help='Path to Cityscapes dataset')
    parser.add_argument('--split', type=str, default=None,
                       choices=['train', 'val', 'test'],
                       help='Which split to use for testing')
    
    # Model
    parser.add_argument('--model', type=str, default=None,
                        choices=['unet', 'deeplabv1', 'deeplabv3', 'deeplabv3plus', 'segformer', 'pspnet'],
                       help='Model architecture')
    parser.add_argument('--preset', type=str, default=None,
                       help='Preset configuration name (e.g., unet_fast, deeplabv3plus_best)')
    
    # Training
    parser.add_argument('--epochs', type=int, default=None,
                       help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=None,
                       help='Batch size')
    parser.add_argument('--lr', type=float, default=None,
                       help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=None,
                       help='Weight decay')
    parser.add_argument('--optimizer', type=str, default=None,
                       choices=['adam', 'sgd'],
                       help='Optimizer type')
    
    # Loss
    parser.add_argument('--loss', type=str, default=None,
                       choices=['ce', 'dice', 'focal', 'combo', 'ohem', 'cityscapes'],
                       help='Loss function')
    
    # Dataset / Image Size
    parser.add_argument('--img_size_h', type=int, default=None,
                       help='Image height')
    parser.add_argument('--img_size_w', type=int, default=None,
                       help='Image width')
    
    # Hardware
    parser.add_argument('--device', type=str, default=None,
                       help='Device (cuda or cpu)')
    parser.add_argument('--num_workers', type=int, default=None,
                       help='Number of workers for DataLoader')
    
    # Checkpoints & Logging
    parser.add_argument('--checkpoint_dir', type=str, default=None,
                       help='Root directory to save checkpoints')
    parser.add_argument('--tensorboard_dir', type=str, default=None,
                       help='Root directory to save TensorBoard logs')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume from')
    
    # Mode
    parser.add_argument('--mode', type=str, default='train',
                       choices=['train', 'test'],
                       help='Train or test mode')
    
    args = parser.parse_args()
    
    # 1. Load configuration (potentially using a preset)
    config = get_config(preset=args.preset, model_name=args.model)
    
    # 2. Map CLI arguments to config structure with None checks
    if args.dataset_dir is not None:
        config['dataset']['dataset_dir'] = args.dataset_dir
    if args.model is not None:
        config['model']['model_name'] = args.model
    if args.epochs is not None:
        config['training']['epochs'] = args.epochs
    if args.batch_size is not None:
        config['training']['batch_size'] = args.batch_size
    if args.lr is not None:
        config['training']['learning_rate'] = args.lr
    if args.weight_decay is not None:
        config['training']['weight_decay'] = args.weight_decay
    if args.optimizer is not None:
        config['training']['optimizer'] = args.optimizer
    if args.loss is not None:
        config['loss']['loss_type'] = args.loss
    if args.device is not None:
        config['hardware']['device'] = args.device
    if args.num_workers is not None:
        config['training']['num_workers'] = args.num_workers
    if args.checkpoint_dir is not None:
        config['training']['checkpoint_dir'] = args.checkpoint_dir
    
    # Handle separate tensorboard root
    tensorboard_root = args.tensorboard_dir if args.tensorboard_dir is not None else "tensorboard"
    
    # 3. Construct model-specific subfolders
    model_checkpoint_dir = os.path.join(config['training']['checkpoint_dir'], config['model']['model_name'])
    model_tensorboard_dir = os.path.join(tensorboard_root, config['model']['model_name'])
    
    # Handle image size
    img_h = args.img_size_h if args.img_size_h is not None else config['dataset']['img_size'][0]
    img_w = args.img_size_w if args.img_size_w is not None else config['dataset']['img_size'][1]
    config['dataset']['img_size'] = (img_h, img_w)
    
    # Validate dataset
    if not os.path.exists(config['dataset']['dataset_dir']):
        print(f"Error: Dataset directory not found: {config['dataset']['dataset_dir']}")
        sys.exit(1)
    
    print(f"\n{'='*60}")
    print(f"Semantic Segmentation Training Pipeline")
    print(f"Configuration loaded and merged with CLI overrides")
    print(f"{'='*60}")
    
    # Print the final configuration for transparency
    print_config(config)
    
    # Set device
    device = torch.device(config['hardware']['device'])
    print(f"\nUsing device: {device}")
    
    # Create model
    model_name = config['model']['model_name']
    num_classes = config['dataset']['num_classes']
    
    print(f"Creating {model_name} model...")
    model = get_model(model_name, num_classes=num_classes)
    model = model.to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}\n")
    
    # Create trainer
    trainer = SemanticSegmentationTrainer(
        model=model,
        device=device,
        num_classes=num_classes,
        ignore_index=config['dataset']['ignore_index']
    )
    
    # Load checkpoint if provided
    if args.resume:
        trainer.load_checkpoint(args.resume)
    
    if args.mode == 'train':
        # Create data loaders
        print("Loading Cityscapes dataset...")
        train_loader, val_loader, test_loader = get_cityscapes_loaders(
            config['dataset']['dataset_dir'],
            batch_size=config['training']['batch_size'],
            num_workers=config['training']['num_workers'],
            img_size=config['dataset']['img_size'],
            augment=config['dataset']['augmentation']
        )
        
        print(f"Train samples: {len(train_loader.dataset)}")
        print(f"Val samples: {len(val_loader.dataset)}")
        print(f"Test samples: {len(test_loader.dataset)}\n")
        
        # Prepare loss parameters
        loss_type = config['loss']['loss_type']
        loss_kwargs = config['loss'].get(loss_type, {}).copy()
        if 'ignore_index' in loss_kwargs:
            loss_kwargs.pop('ignore_index') # Already handled by trainer
        
        # Train
        history = trainer.train(
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=config['training']['epochs'],
            lr=config['training']['learning_rate'],
            loss_type=loss_type,
            optimizer_type=config['training']['optimizer'],
            checkpoint_dir=model_checkpoint_dir,
            tensorboard_dir=model_tensorboard_dir,
            use_amp=config['hardware']['mixed_precision'],
            warmup_epochs=config['training'].get('warmup_epochs', 5),
            scheduler_type=config['training'].get('scheduler_type', 'cosine'),
            **loss_kwargs
        )
        
        # Test with best model
        print("\nTesting with best model...")
        best_checkpoint = os.path.join(model_checkpoint_dir, 'best_model.pth')
        if os.path.exists(best_checkpoint):
            trainer.load_checkpoint(best_checkpoint)
        
        test_results = trainer.test(test_loader)
    
    elif args.mode == 'test':
        # Only test
        print("Loading Cityscapes dataset for testing...")
        _, _, test_loader = get_cityscapes_loaders(
            config['dataset']['dataset_dir'],
            batch_size=config['training']['batch_size'],
            num_workers=config['training']['num_workers'],
            img_size=config['dataset']['img_size'],
            augment=False
        )
        
        if not args.resume:
            print("Error: Must provide checkpoint path with --resume for test mode")
            sys.exit(1)
        
        test_results = trainer.test(test_loader)


if __name__ == '__main__':
    main()
