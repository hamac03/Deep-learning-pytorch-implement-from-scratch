import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import PolynomialLR, CosineAnnealingLR, LinearLR, SequentialLR
import numpy as np
import os
import sys
from pathlib import Path
from tqdm import tqdm
import json
from datetime import datetime

from torch.utils.tensorboard import SummaryWriter

from utils.losses import CrossEntropyLoss, DiceLoss, FocalLoss, ComboLoss, OhemCELoss, CityscapesLoss
from utils.metrics import SegmentationMetrics, AverageMeter, compute_dice
from utils.dataset import get_cityscapes_loaders


class SemanticSegmentationTrainer:
    """Training pipeline for semantic segmentation models"""
    
    def __init__(self, model, device, num_classes=19, ignore_index=255):
        self.model = model
        self.device = device
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        
        self.best_miou = 0.0
        self.best_epoch = 0
        self.history = {
            'train_loss': [],
            'train_miou': [],
            'val_loss': [],
            'val_miou': [],
            'val_acc': [],
            'learning_rate': []
        }
        self.writer = None
        self.scaler = torch.cuda.amp.GradScaler()
    
    def create_optimizer(self, lr=1e-3, weight_decay=1e-4, optimizer_type='adam'):
        """Create optimizer"""
        if optimizer_type.lower() == 'adam':
            return optim.Adam(
                self.model.parameters(),
                lr=lr,
                weight_decay=weight_decay
            )
        elif optimizer_type.lower() == 'sgd':
            return optim.SGD(
                self.model.parameters(),
                lr=lr,
                momentum=0.9,
                weight_decay=weight_decay,
                nesterov=True
            )
        elif optimizer_type.lower() == 'adamw':
            return optim.AdamW(
                self.model.parameters(),
                lr=lr,
                weight_decay=weight_decay
            )
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_type}")
    
    def create_scheduler(self, optimizer, epochs, warmup_epochs=5, min_lr=1e-6, scheduler_type='cosine'):
        """
        Create learning rate scheduler with optional warmup.
        
        Args:
            optimizer: The optimizer
            epochs: Total number of training epochs
            warmup_epochs: Number of epochs for linear warmup
            min_lr: Minimum learning rate for scheduler
            scheduler_type: 'poly' or 'cosine'
        """
        if warmup_epochs > 0:
            # Linear warmup scheduler
            warmup_scheduler = LinearLR(
                optimizer, 
                start_factor=min_lr / optimizer.param_groups[0]['lr'], 
                total_iters=warmup_epochs
            )
            
            if scheduler_type.lower() == 'poly':
                main_scheduler = PolynomialLR(
                    optimizer,
                    total_iters=epochs - warmup_epochs,
                    power=0.9
                )
            else: # Default to cosine
                main_scheduler = CosineAnnealingLR(
                    optimizer,
                    T_max=epochs - warmup_epochs,
                    eta_min=min_lr
                )
            
            # Combine them
            scheduler = SequentialLR(
                optimizer,
                schedulers=[warmup_scheduler, main_scheduler],
                milestones=[warmup_epochs]
            )
        else:
            if scheduler_type.lower() == 'poly':
                scheduler = PolynomialLR(
                    optimizer,
                    total_iters=epochs,
                    power=0.9
                )
            else:
                scheduler = CosineAnnealingLR(
                    optimizer,
                    T_max=epochs,
                    eta_min=min_lr
                )
        
        return scheduler
    
    def create_loss(self, loss_type='ce', weight=None, **kwargs):
        """Create loss function with optional parameters"""
        loss_type = loss_type.lower()
        if loss_type == 'ce':
            return CrossEntropyLoss(self.num_classes, self.ignore_index, weight)
        elif loss_type == 'dice':
            return DiceLoss(self.num_classes, self.ignore_index, **kwargs)
        elif loss_type == 'focal':
            return FocalLoss(self.num_classes, self.ignore_index, **kwargs)
        elif loss_type == 'combo':
            return ComboLoss(self.num_classes, self.ignore_index, **kwargs)
        elif loss_type == 'ohem':
            return OhemCELoss(self.num_classes, self.ignore_index, **kwargs)
        elif loss_type == 'cityscapes':
            return CityscapesLoss(self.num_classes, self.ignore_index, **kwargs)
        else:
            raise ValueError(f"Unknown loss: {loss_type}")
    
    def train_epoch(self, train_loader, optimizer, criterion, use_amp=False):
        """Train for one epoch"""
        self.model.train()
        
        loss_meter = AverageMeter('Loss')
        # Training metrics are expensive due to CPU sync, removed from inner loop
        # metrics = SegmentationMetrics(self.num_classes, self.ignore_index) 
        
        pbar = tqdm(train_loader, desc='Training', leave=False)
        
        for images, masks in pbar:
            images = images.to(self.device)
            masks = masks.to(self.device)
            
            # Forward pass with AMP support
            optimizer.zero_grad()
            
            with torch.cuda.amp.autocast(enabled=use_amp):
                outputs = self.model(images)
                
                # Handle different output shapes (e.g., PSPNet with Auxiliary Loss)
                if isinstance(outputs, tuple):
                    main_out, aux_out = outputs
                    main_loss = criterion(main_out, masks)
                    aux_loss = criterion(aux_out, masks)
                    # Following PSPNet paper, common weight for auxiliary loss is 0.4
                    loss = main_loss + 0.4 * aux_loss
                    outputs = main_out # Use main output for any further processing
                else:
                    loss = criterion(outputs, masks)
            
            # Backward pass with AMP support
            if use_amp:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.scaler.step(optimizer)
                self.scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
            
            # Update metric meters
            loss_meter.update(loss.item(), images.size(0))
            # Removing iteration-level metrics to avoid bottleneck
            # metrics.update(outputs.detach(), masks.detach())
            
            pbar.set_postfix({'loss': f'{loss_meter.avg:.4f}'})
        
        # Return 0 for miou/acc during training to avoid sync
        return loss_meter.avg, 0.0, 0.0
    
    @torch.no_grad()
    def validate(self, val_loader, criterion):
        """Validation phase"""
        self.model.eval()
        
        loss_meter = AverageMeter('Loss')
        metrics = SegmentationMetrics(self.num_classes, self.ignore_index)
        
        pbar = tqdm(val_loader, desc='Validating', leave=False)
        
        for images, masks in pbar:
            images = images.to(self.device)
            masks = masks.to(self.device)
            
            # Forward pass
            outputs = self.model(images)
            
            if isinstance(outputs, tuple):
                outputs = outputs[0]
            
            loss = criterion(outputs, masks)
            
            # Update metrics
            loss_meter.update(loss.item(), images.size(0))
            metrics.update(outputs, masks)
            
            pbar.set_postfix({'loss': f'{loss_meter.avg:.4f}'})
        
        miou = metrics.compute_miou()
        acc = metrics.compute_accuracy()
        macc = metrics.compute_mclass_accuracy()
        
        return loss_meter.avg, miou, acc, macc
    
    def train(self, train_loader, val_loader, epochs=100, lr=1e-3, 
              loss_type='ce', optimizer_type='adam', 
              checkpoint_dir='./checkpoints', tensorboard_dir='./tensorboard',
              use_amp=False, warmup_epochs=5, scheduler_type='cosine', **loss_kwargs):
        """Complete training pipeline"""
        
        # Create directories
        os.makedirs(checkpoint_dir, exist_ok=True)
        os.makedirs(tensorboard_dir, exist_ok=True)
        log_file = os.path.join(checkpoint_dir, 'training_log.json')
        
        # Track periodic checkpoints for rolling window
        periodic_checkpoints = []
        
        # TensorBoard writer
        if self.writer is None:
            self.writer = SummaryWriter(log_dir=tensorboard_dir)
            print(f"TensorBoard logging enabled: {tensorboard_dir}")
        
        # Create optimizer, scheduler, and loss
        optimizer = self.create_optimizer(lr, optimizer_type=optimizer_type)
        scheduler = self.create_scheduler(optimizer, epochs, warmup_epochs, scheduler_type=scheduler_type)
        criterion = self.create_loss(loss_type, **loss_kwargs)
        criterion = criterion.to(self.device)
        
        print(f"\n{'='*60}")
        print(f"Training Configuration")
        print(f"{'='*60}")
        print(f"Model: {self.model.__class__.__name__}")
        print(f"Loss: {loss_type}")
        print(f"Optimizer: {optimizer_type}")
        print(f"Num Classes: {self.num_classes}")
        print(f"Scheduler: {scheduler_type} (Warmup: {warmup_epochs} epochs)")
        print(f"Initial LR: {lr}")
        print(f"Epochs: {epochs}")
        print(f"AMP Enabled: {use_amp}")
        print(f"Device: {self.device}")
        print(f"{'='*60}\n")
        
        for epoch in range(epochs):
            print(f"\nEpoch {epoch+1}/{epochs}")
            
            # Train
            train_loss, train_miou, train_acc = self.train_epoch(
                train_loader, optimizer, criterion, use_amp=use_amp
            )
            
            # Validate
            val_loss, val_miou, val_acc, val_macc = self.validate(
                val_loader, criterion
            )
            
            # Update learning rate
            scheduler.step()
            current_lr = optimizer.param_groups[0]['lr']
            
            # Save metrics
            self.history['train_loss'].append(train_loss)
            self.history['train_miou'].append(train_miou)
            self.history['val_loss'].append(val_loss)
            self.history['val_miou'].append(val_miou)
            self.history['val_acc'].append(val_acc)
            self.history['learning_rate'].append(current_lr)
            
            # Print progress
            print(f"Train Loss: {train_loss:.4f} | Train mIoU: {train_miou:.4f}")
            print(f"Val Loss: {val_loss:.4f} | Val mIoU: {val_miou:.4f} | Val Acc: {val_acc:.4f}")
            print(f"Learning Rate: {current_lr:.6f}")
            
            # Log to TensorBoard
            if self.writer:
                self.writer.add_scalar('Loss/train', train_loss, epoch + 1)
                self.writer.add_scalar('Loss/val', val_loss, epoch + 1)
                self.writer.add_scalar('mIoU/train', train_miou, epoch + 1)
                self.writer.add_scalar('mIoU/val', val_miou, epoch + 1)
                self.writer.add_scalar('Accuracy/val', val_acc, epoch + 1)
                self.writer.add_scalar('LR', current_lr, epoch + 1)
            
            # Save best model
            if val_miou > self.best_miou:
                self.best_miou = val_miou
                self.best_epoch = epoch + 1
                
                checkpoint_path = os.path.join(checkpoint_dir, 'best_model.pth')
                torch.save({
                    'epoch': epoch + 1,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'best_miou': self.best_miou,
                    'history': self.history
                }, checkpoint_path)
                print(f"Best model saved (mIoU: {val_miou:.4f})")
            
            # Save periodic checkpoint (keep last 5)
            # You can adjust the frequency here, e.g., every 1 epoch if you want "last 5"
            # If you want every 10 epochs, adjust (epoch + 1) % 10
            checkpoint_path = os.path.join(
                checkpoint_dir, f'checkpoint_epoch_{epoch+1}.pth'
            )
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_miou': self.best_miou,
                'history': self.history
            }, checkpoint_path)
            
            periodic_checkpoints.append(checkpoint_path)
            
            # Remove oldest if more than 5
            if len(periodic_checkpoints) > 5:
                oldest_checkpoint = periodic_checkpoints.pop(0)
                if os.path.exists(oldest_checkpoint):
                    os.remove(oldest_checkpoint)
                    # print(f"Removed old checkpoint: {oldest_checkpoint}")
            
            # Save log
            with open(log_file, 'w') as f:
                json.dump({
                    'best_miou': float(self.best_miou),
                    'best_epoch': int(self.best_epoch),
                    'history': self.history
                }, f, indent=2)
        
        print(f"\n{'='*60}")
        print(f"Training Complete!")
        print(f"Best mIoU: {self.best_miou:.4f} (Epoch {self.best_epoch})")
        print(f"{'='*60}\n")
        
        return self.history
    
    @torch.no_grad()
    def test(self, test_loader):
        """Test phase"""
        self.model.eval()
        
        metrics = SegmentationMetrics(self.num_classes, self.ignore_index)
        dice_scores = []
        
        pbar = tqdm(test_loader, desc='Testing', leave=False)
        
        for images, masks in pbar:
            images = images.to(self.device)
            masks = masks.to(self.device)
            
            # Forward pass
            outputs = self.model(images)
            
            if isinstance(outputs, tuple):
                outputs = outputs[0]
            
            # Update metrics
            metrics.update(outputs, masks)
            
            # Compute dice
            dice = compute_dice(outputs, masks, self.num_classes, self.ignore_index)
            dice_scores.append(dice)
        
        miou = metrics.compute_miou()
        acc = metrics.compute_accuracy()
        macc = metrics.compute_mclass_accuracy()
        mean_dice = np.mean(dice_scores)
        
        iou_per_class = metrics.compute_iou()
        
        print(f"\n{'='*60}")
        print(f"Test Results")
        print(f"{'='*60}")
        print(f"Overall Accuracy: {acc:.4f}")
        print(f"Mean Class Accuracy: {macc:.4f}")
        print(f"Mean IoU: {miou:.4f}")
        print(f"Mean Dice: {mean_dice:.4f}")
        print(f"\nPer-class IoU:")
        for i, iou in enumerate(iou_per_class[:19]):
            print(f"  Class {i:2d}: {iou:.4f}")
        print(f"{'='*60}\n")
        
        return {
            'miou': miou,
            'acc': acc,
            'macc': macc,
            'mean_dice': mean_dice,
            'iou_per_class': iou_per_class[:19]
        }
    
    def load_checkpoint(self, checkpoint_path):
        """Load model from checkpoint"""
        # Set weights_only=False to allow loading checkpoints with NumPy scalars/objects
        # especially for history and metric values saved in older versions or with NumPy
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Model loaded from {checkpoint_path}")
        print(f"Best mIoU: {checkpoint.get('best_miou', 'N/A')}")


if __name__ == '__main__':
    # Example usage
    print("Please use this trainer with your specific model and dataset")
    print("See usage examples in run_training.py")
