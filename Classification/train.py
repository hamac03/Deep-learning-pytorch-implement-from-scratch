"""
Train script for a single model
Usage: python Classification/train_single_model.py --model resnet --epochs 100 --batch_size 128
"""
import os
import sys
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from dotenv import load_dotenv
import importlib

import warnings
warnings.filterwarnings("ignore", category=UserWarning)

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from Classification.utils_train.logger import WandBLogger, setup_tensorboard
from Classification.utils_train.data_loader import get_imagenet_dataloader, CutMix
from Classification.utils_train.trainer import Trainer, LabelSmoothingCrossEntropy
from Classification.configs_train.model_config import MODELS_CONFIG
from Classification.models import resnet, densenet, vgg, mobilenet, mobilenetv2, inception, Lenet, visiontransformer, efficientnet


def load_model(model_name, num_classes=1000):
    """Dynamically load model from config"""
    config = MODELS_CONFIG.get(model_name.lower())
    if not config:
        raise ValueError(f"Model {model_name} not found in config")
    
    # Import module dynamically
    module = importlib.import_module(config['module'])
    model_class = getattr(module, config['class_name'])
    
    # Initialize model with different signatures based on model type
    model_type = model_name.lower()
    
    if model_type == 'resnet':
        # ResNet requires img_channels and num_classes
        model = model_class(img_channels=3, num_classes=num_classes)
    elif model_type == 'visiontransformer':
        # VisionTransformer uses in_channels and num_classes
        model = model_class(in_channels=3, num_classes=num_classes, dropout=0.1)
        # Call reset_parameters after initialization if available
        if hasattr(model, 'reset_parameters'):
            model.reset_parameters()
    elif model_type == 'inception':
        # GoogleNet uses in_channels and num_classes
        model = model_class(in_channels=3, num_classes=num_classes, use_auxiliary=False)
    elif model_type == 'lenet':
        # LeNet has no parameters (hardcoded 10 classes)
        # For ImageNet (1000 classes), we need to adapt it
        model = model_class()
        # Modify the output layer to support num_classes
        if num_classes != 10:
            model.fc2 = nn.Linear(in_features=84, out_features=num_classes)
    elif model_type in ['densenet', 'vgg', 'mobilenet', 'mobilenetv2']:
        # These models accept num_classes directly with defaults for channels
        model = model_class(num_classes=num_classes)
    elif model_type == 'efficientnet':
        # EfficientNet requires version and num_classes
        config = MODELS_CONFIG.get(model_type)
        version = config.get('version', 'b0')
        model = model_class(version=version, num_classes=num_classes)
    else:
        # Fallback: try with num_classes
        model = model_class(num_classes=num_classes)
    try:
        from torchinfo import summary
        print("\n" + "="*20 + " MODEL SUMMARY " + "="*20)
        summary(model, input_size=(1, 3, 224, 224))
        print("="*55 + "\n")
    except ImportError:
        print(model) # In kiểu mặc định của PyTorch nếu không có torchinfo
    return model


def main():
    parser = argparse.ArgumentParser(description='Train a model on ImageNet')
    parser.add_argument('--model', type=str, required=True, 
                       help='Model name (resnet, densenet, vgg, mobilenet, mobilenetv2, inception, lenet, visiontransformer)')
    parser.add_argument('--epochs', type=int, default=None, help='Number of epochs (default from config)')
    parser.add_argument('--batch_size', type=int, default=None, help='Batch size (default from config)')
    parser.add_argument('--learning_rate', type=float, default=None, help='Learning rate (default from config)')
    parser.add_argument('--device', type=str, default='cuda', help='Device to use (cuda or cpu)')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints', help='Directory to save checkpoints')
    parser.add_argument('--dataset_dir', type=str, default='Dataset', help='Directory containing ImageNet dataset')
    parser.add_argument('--wandb_project', type=str, default='imagenet-training', help='WandB project name')
    parser.add_argument('--use_wandb', action='store_true', default=False, help='Use WandB for logging')
    parser.add_argument('--use_tensorboard', action='store_true', default=True, help='Use TensorBoard for logging')
    parser.add_argument('--use_mixed_precision', action='store_true', default=False, help='Use mixed precision training')
    parser.add_argument('--use_cutmix', action='store_true', default=False, help='Use CutMix augmentation')
    parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume from')
    
    args = parser.parse_args()
    
    # Load environment variables
    load_dotenv()
    hf_token = os.getenv("HF_TOKEN")
    
    # Get model config
    config = MODELS_CONFIG.get(args.model.lower())
    if not config:
        print(f"Error: Model {args.model} not found")
        print(f"Available models: {', '.join(MODELS_CONFIG.keys())}")
        return
    
    # Override config with command line arguments
    epochs = args.epochs or config['epochs']
    batch_size = args.batch_size or config['batch_size']
    learning_rate = args.learning_rate or config['learning_rate']
    
    print(f"\n{'='*60}")
    print(f"Training {config['model_name']}")
    print(f"{'='*60}")
    print(f"Epochs: {epochs}")
    print(f"Batch size: {batch_size}")
    print(f"Learning rate: {learning_rate}")
    print(f"Device: {args.device}")
    print(f"{'='*60}\n")
    
    # Load model
    print("Loading model...")
    model = load_model(args.model)
    print(f"Model loaded: {config['model_name']}")
    
    # Load datasets
    print("Loading training dataset...")
    train_dataloader = get_imagenet_dataloader(
        split='train',
        batch_size=batch_size,
        cache_dir=args.dataset_dir,
        hf_token=hf_token
    )
    print(f"Training samples: {len(train_dataloader.dataset)}")
    
    print("Loading validation dataset...")
    val_dataloader = get_imagenet_dataloader(
        split='validation',
        batch_size=batch_size,
        cache_dir=args.dataset_dir,
        hf_token=hf_token
    )
    print(f"Validation samples: {len(val_dataloader.dataset)}")
    
    # Setup logging
    wandb_logger = None
    tb_writer = None
    
    if args.use_wandb:
        print("Setting up WandB...")
        wandb_logger = WandBLogger(
            project_name=args.wandb_project,
            experiment_name=f"{config['model_name']}_bs{batch_size}_lr{learning_rate}",
            config={
                'model': config['model_name'],
                'epochs': epochs,
                'batch_size': batch_size,
                'learning_rate': learning_rate,
                'weight_decay': config['weight_decay'],
            }
        )
    
    if args.use_tensorboard:
        print("Setting up TensorBoard...")
        tb_log_dir = os.path.join('tensorboard', config['model_name'])
        tb_writer = setup_tensorboard(log_dir=tb_log_dir)
        print(f"TensorBoard logs: {tb_log_dir}")
    
    # Setup optimizer and loss
    # Use Label Smoothing Cross Entropy for better generalization
    criterion = LabelSmoothingCrossEntropy(epsilon=0.1)
    
    # Setup optimizer
    optimizer_name = config.get('optimizer', 'sgd').lower()
    
    if optimizer_name == 'adamw':
        print(f"Using AdamW optimizer (lr={learning_rate}, weight_decay={config['weight_decay']})")
        optimizer = optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=config['weight_decay']
        )
    else:
        # Default to SGD with momentum
        print(f"Using SGD optimizer (lr={learning_rate}, momentum=0.9)")
        optimizer = optim.SGD(
            model.parameters(),
            lr=learning_rate,
            momentum=0.9,
            weight_decay=config['weight_decay'],
            nesterov=True
        )

    # Resume logic: load weights and optimizer states if available
    start_epoch = 0
    if args.resume:
        resume_path = args.resume
        if os.path.exists(resume_path):
            print(f"Resuming from checkpoint: {resume_path}")
            checkpoint = torch.load(resume_path, map_location=args.device)
            # Support both full checkpoint dict and legacy state_dict-only files
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
                if 'optimizer_state_dict' in checkpoint:
                    try:
                        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                        print("Loaded optimizer state from checkpoint")
                    except Exception:
                        print("Warning: could not load optimizer state (optimizer mismatch)")
                if 'epoch' in checkpoint:
                    start_epoch = int(checkpoint['epoch'])
            else:
                # Assume file is a raw state_dict
                try:
                    model.load_state_dict(checkpoint)
                except Exception as e:
                    print(f"Failed to load model state dict: {e}")
                # Try to parse epoch from filename like 'epoch_1.pth'
                import re
                m = re.search(r'epoch_(\d+)', os.path.basename(resume_path))
                if m:
                    start_epoch = int(m.group(1))
            print(f"Resuming training from epoch {start_epoch + 1}")
        else:
            print(f"Resume path {resume_path} not found. Starting from scratch.")
    
    # Setup trainer
    
    # Auto-enable CutMix for Vision Transformer if not explicitly disabled/enabled
    cutmix_fn = None
    if args.use_cutmix or 'visiontransformer' in config['model_name'].lower():
        print("Enabling CutMix augmentation")
        cutmix_fn = CutMix(alpha=1.0)
    
    trainer = Trainer(
        model=model,
        device=args.device,
        wandb_logger=wandb_logger,
        tb_writer=tb_writer,
        use_mixed_precision=args.use_mixed_precision,
        cutmix_fn=cutmix_fn
    )
    
    # Train
    checkpoint_dir = os.path.join(args.checkpoint_dir, config['model_name'])
    try:
        trainer.fit(
            train_dataloader=train_dataloader,
            val_dataloader=val_dataloader,
            optimizer=optimizer,
            criterion=criterion,
            epochs=epochs,
            checkpoint_dir=checkpoint_dir,
            start_epoch=start_epoch
        )
    finally:
        # Cleanup logging
        if wandb_logger:
            wandb_logger.finish()
        if tb_writer:
            tb_writer.close()
    
    print("\nTraining completed!")
    print(f"Checkpoints saved to: {checkpoint_dir}")


if __name__ == '__main__':
    main()
