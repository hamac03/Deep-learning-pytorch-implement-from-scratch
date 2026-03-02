"""
Generic Trainer class for model training with mixed precision support
"""
import torch
import torch.nn as nn
from tqdm import tqdm
import os
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp import autocast, GradScaler
import math


class LabelSmoothingCrossEntropy(nn.Module):
    """Cross entropy loss with label smoothing"""
    def __init__(self, epsilon=0.1):
        super().__init__()
        self.epsilon = epsilon
    
    def forward(self, pred, target):
        n = pred.size(-1)
        log_preds = torch.nn.functional.log_softmax(pred, dim=-1)
        loss = -log_preds.sum(dim=-1).mean()
        loss += self.epsilon * (-log_preds.mean(dim=-1)).mean()
        loss = loss * (n / (n - 1))
        
        # Standard cross entropy part
        ce_loss = torch.nn.functional.cross_entropy(pred, target, reduction='mean')
        return ce_loss * (1 - self.epsilon) + loss * self.epsilon / n


class WarmupScheduler:
    """Learning rate scheduler with linear warmup followed by cosine annealing"""
    def __init__(self, optimizer, warmup_epochs, total_epochs, base_lr):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.base_lr = base_lr
    
    def step(self, epoch):
        if epoch < self.warmup_epochs:
            # Linear warmup
            lr = self.base_lr * (epoch + 1) / self.warmup_epochs
        else:
            # Cosine annealing
            progress = (epoch - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs)
            lr = self.base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))
        
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
        return lr


class Trainer:
    """Generic trainer class for model training with mixed precision support"""
    
    def __init__(self, model, device='cuda', wandb_logger=None, tb_writer=None, use_mixed_precision=True, cutmix_fn=None):
        """
        Initialize Trainer
        
        Args:
            model: PyTorch model
            device (str): Device to use ('cuda' or 'cpu')
            wandb_logger: WandB logger instance
            tb_writer: TensorBoard SummaryWriter instance
            tb_writer: TensorBoard SummaryWriter instance
            use_mixed_precision (bool): Enable mixed precision training
            cutmix_fn: CutMix function (optional)
        """
        self.model = model.to(device)
        self.device = device
        self.wandb_logger = wandb_logger
        self.tb_writer = tb_writer
        self.use_mixed_precision = use_mixed_precision and device == 'cuda'
        self.cutmix_fn = cutmix_fn
        self.scaler = GradScaler() if self.use_mixed_precision else None
        
        if self.use_mixed_precision:
            print("✓ Mixed precision training enabled (FP16 + FP32)")
        
    def train_epoch(self, dataloader, optimizer, criterion, epoch):
        """
        Train for one epoch
        
        Args:
            dataloader: DataLoader for training
            optimizer: PyTorch optimizer
            criterion: Loss function
            epoch (int): Current epoch number
            
        Returns:
            dict: Metrics for the epoch
        """
        self.model.train()
        
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        
        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch} [Train]")
        
        for batch_idx, (images, labels) in enumerate(progress_bar):
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            # Forward pass with mixed precision
            optimizer.zero_grad()

            # Apply CutMix
            lam = 1.0
            if self.cutmix_fn and self.model.training:
                # Apply CutMix with probability 0.5 or always? 
                # Standard implementation often applies it prob 0.5 or 1.0. 
                # Here we assume cutmix_fn handles it or we apply it always if provided.
                if torch.rand(1).item() < 0.5:
                    images, targets_a, targets_b, lam = self.cutmix_fn(images, labels)
            
            if self.use_mixed_precision:
                with autocast():
                    outputs = self.model(images)
                    if self.cutmix_fn and lam != 1.0:
                        loss = criterion(outputs, targets_a) * lam + criterion(outputs, targets_b) * (1. - lam)
                    else:
                        loss = criterion(outputs, labels)
                self.scaler.scale(loss).backward()
                
                # Gradient clipping before optimizer step
                if self.use_mixed_precision:
                    self.scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    self.scaler.step(optimizer)
                    self.scaler.update()
            else:
                outputs = self.model(images)
                if self.cutmix_fn and lam != 1.0:
                    loss = criterion(outputs, targets_a) * lam + criterion(outputs, targets_b) * (1. - lam)
                else:
                    loss = criterion(outputs, labels)
                loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
            
            # Metrics
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total_correct += predicted.eq(labels).sum().item()
            total_samples += labels.size(0)
            
            # Update progress bar
            avg_loss = total_loss / (batch_idx + 1)
            accuracy = 100.0 * total_correct / total_samples
            progress_bar.set_postfix({
                'loss': f'{avg_loss:.4f}',
                'acc': f'{accuracy:.2f}%'
            })
            
            # Log to wandb every 100 batches
            if batch_idx % 100 == 0 and self.wandb_logger:
                self.wandb_logger.log_metrics({
                    'train/batch_loss': loss.item(),
                    'train/batch_accuracy': 100.0 * predicted.eq(labels).sum().item() / labels.size(0)
                }, step=epoch * len(dataloader) + batch_idx)
            
            # Log to tensorboard every 100 batches
            if batch_idx % 100 == 0 and self.tb_writer:
                global_step = epoch * len(dataloader) + batch_idx
                self.tb_writer.add_scalar('train/batch_loss', loss.item(), global_step)
                self.tb_writer.add_scalar('train/batch_accuracy', 
                                         100.0 * predicted.eq(labels).sum().item() / labels.size(0),
                                         global_step)
        
        avg_loss = total_loss / len(dataloader)
        accuracy = 100.0 * total_correct / total_samples
        
        return {
            'loss': avg_loss,
            'accuracy': accuracy
        }
    
    def validate(self, dataloader, criterion, epoch):
        """
        Validate the model
        
        Args:
            dataloader: DataLoader for validation
            criterion: Loss function
            epoch (int): Current epoch number
            
        Returns:
            dict: Metrics for the epoch
        """
        self.model.eval()
        
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        
        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch} [Val]")
        
        with torch.no_grad():
            for images, labels in progress_bar:
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                # Forward pass with mixed precision
                if self.use_mixed_precision:
                    with autocast():
                        outputs = self.model(images)
                        loss = criterion(outputs, labels)
                else:
                    outputs = self.model(images)
                    loss = criterion(outputs, labels)
                
                # Metrics
                total_loss += loss.item()
                _, predicted = outputs.max(1)
                total_correct += predicted.eq(labels).sum().item()
                total_samples += labels.size(0)
                
                # Update progress bar
                avg_loss = total_loss / (total_samples // labels.size(0) + 1)
                accuracy = 100.0 * total_correct / total_samples
                progress_bar.set_postfix({
                    'loss': f'{avg_loss:.4f}',
                    'acc': f'{accuracy:.2f}%'
                })
        
        avg_loss = total_loss / len(dataloader)
        accuracy = 100.0 * total_correct / total_samples
        
        return {
            'loss': avg_loss,
            'accuracy': accuracy
        }
    
    def fit(self, train_dataloader, val_dataloader, optimizer, criterion, 
        epochs=10, checkpoint_dir="checkpoints", warmup_epochs=5, start_epoch=0):
        """
        Train the model for multiple epochs
        
        Args:
            train_dataloader: Training DataLoader
            val_dataloader: Validation DataLoader
            optimizer: PyTorch optimizer
            criterion: Loss function
            epochs (int): Number of epochs
            checkpoint_dir (str): Directory to save checkpoints
            warmup_epochs (int): Number of warmup epochs
        """
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        # Setup learning rate scheduler with warmup
        base_lr = optimizer.param_groups[0]['lr']
        scheduler = WarmupScheduler(optimizer, warmup_epochs, epochs, base_lr)
        
        best_val_acc = 0.0
        
        for epoch in range(start_epoch, epochs):
            print(f"\n{'='*60}")
            print(f"Epoch {epoch + 1}/{epochs}")
            print(f"{'='*60}")
            
            # Update learning rate
            current_lr = scheduler.step(epoch)
            print(f"Learning Rate: {current_lr:.6f}")
            
            # Train
            train_metrics = self.train_epoch(train_dataloader, optimizer, criterion, epoch + 1)
            
            # Validate
            val_metrics = self.validate(val_dataloader, criterion, epoch + 1)
            
            # Log to wandb
            if self.wandb_logger:
                self.wandb_logger.log_metrics({
                    'epoch': epoch + 1,
                    'train/loss': train_metrics['loss'],
                    'train/accuracy': train_metrics['accuracy'],
                    'val/loss': val_metrics['loss'],
                    'val/accuracy': val_metrics['accuracy'],
                    'learning_rate': current_lr
                }, step=epoch + 1)
            
            # Log to tensorboard
            if self.tb_writer:
                self.tb_writer.add_scalar('train/epoch_loss', train_metrics['loss'], epoch + 1)
                self.tb_writer.add_scalar('train/epoch_accuracy', train_metrics['accuracy'], epoch + 1)
                self.tb_writer.add_scalar('val/epoch_loss', val_metrics['loss'], epoch + 1)
                self.tb_writer.add_scalar('val/epoch_accuracy', val_metrics['accuracy'], epoch + 1)
                self.tb_writer.add_scalar('learning_rate', current_lr, epoch + 1)
            
            # Print metrics with better formatting
            print(f"\n[EPOCH {epoch + 1} RESULTS]")
            print(f"  Training   - Loss: {train_metrics['loss']:.4f} | Accuracy: {train_metrics['accuracy']:.2f}%")
            print(f"  Validation - Loss: {val_metrics['loss']:.4f} | Accuracy: {val_metrics['accuracy']:.2f}%")
            
            # Save checkpoint (keep legacy model state dict and a full checkpoint)
            checkpoint_path = os.path.join(checkpoint_dir, f"epoch_{epoch + 1}.pth")
            torch.save(self.model.state_dict(), checkpoint_path)

            # Also save a full checkpoint with optimizer/scaler/epoch for reliable resume
            full_checkpoint = {
                'epoch': epoch + 1,
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scaler_state_dict': self.scaler.state_dict() if self.scaler is not None else None,
            }
            full_path = os.path.join(checkpoint_dir, f"epoch_{epoch + 1}_full.pth")
            torch.save(full_checkpoint, full_path)
            
            # Save best model
            if val_metrics['accuracy'] > best_val_acc:
                best_val_acc = val_metrics['accuracy']
                best_model_path = os.path.join(checkpoint_dir, "best_model.pth")
                torch.save(self.model.state_dict(), best_model_path)
                print(f"\n  ⭐ Best model saved with validation accuracy: {best_val_acc:.2f}%")
            
            print(f"{'='*60}")
    
    def save_model(self, path):
        """Save model state dict"""
        torch.save(self.model.state_dict(), path)
    
    def load_model(self, path):
        """Load model state dict"""
        self.model.load_state_dict(torch.load(path))
