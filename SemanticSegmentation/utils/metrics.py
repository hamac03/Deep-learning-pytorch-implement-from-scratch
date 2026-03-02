import torch
import numpy as np


class SegmentationMetrics:
    """Compute segmentation metrics: mIoU, Accuracy, Precision, Recall, F1"""
    
    def __init__(self, num_classes, ignore_index=255):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.reset()
    
    def reset(self):
        self.confusion_matrix = np.zeros((self.num_classes, self.num_classes))
    
    def update(self, pred, target):
        """
        Args:
            pred: (B, C, H, W) - logits or (B, H, W) - class indices
            target: (B, H, W)
        """
        if len(pred.shape) == 4:
            pred = torch.argmax(pred, dim=1)
        
        pred = pred.cpu().numpy().astype(np.int32)
        target = target.cpu().numpy().astype(np.int32)
        
        # Flatten
        pred = pred.flatten()
        target = target.flatten()
        
        # Create mask for valid pixels
        valid_mask = target != self.ignore_index
        pred = pred[valid_mask]
        target = target[valid_mask]
        
        # Update confusion matrix using vectorized operation
        # mask = (target >= 0) & (target < self.num_classes)
        # category = target[mask] * self.num_classes + pred[mask]
        # bincount = np.bincount(category, minlength=self.num_classes**2)
        # self.confusion_matrix += bincount.reshape((self.num_classes, self.num_classes))
        
        # More concise vectorized version:
        mask = (target >= 0) & (target < self.num_classes)
        self.confusion_matrix += np.bincount(
            self.num_classes * target[mask].astype(int) + pred[mask],
            minlength=self.num_classes**2
        ).reshape(self.num_classes, self.num_classes)
    
    def compute_iou(self):
        """Compute IoU for each class"""
        intersection = np.diag(self.confusion_matrix)
        union = (self.confusion_matrix.sum(axis=1) + 
                self.confusion_matrix.sum(axis=0) - intersection)
        
        iou = intersection / (union + 1e-10)
        return iou
    
    def compute_miou(self):
        """Compute mean IoU"""
        iou = self.compute_iou()
        return np.nanmean(iou)
    
    def compute_accuracy(self):
        """Compute overall accuracy"""
        correct = np.diag(self.confusion_matrix)
        total = self.confusion_matrix.sum()
        
        if total == 0:
            return 0.0
        return correct.sum() / total
    
    def compute_class_accuracy(self):
        """Compute per-class accuracy"""
        correct = np.diag(self.confusion_matrix)
        total_per_class = self.confusion_matrix.sum(axis=1)
        
        class_acc = correct / (total_per_class + 1e-10)
        return class_acc
    
    def compute_mclass_accuracy(self):
        """Compute mean class accuracy"""
        class_acc = self.compute_class_accuracy()
        return np.nanmean(class_acc)
    
    def summary(self):
        """Print a summary of metrics"""
        miou = self.compute_miou()
        acc = self.compute_accuracy()
        macc = self.compute_mclass_accuracy()
        
        print(f"Overall Accuracy: {acc:.4f}")
        print(f"Mean Class Accuracy: {macc:.4f}")
        print(f"Mean IoU: {miou:.4f}")
        
        return {
            'miou': miou,
            'acc': acc,
            'macc': macc
        }


class AverageMeter:
    """Track average and current values"""
    
    def __init__(self, name='', fmt=':f'):
        self.name = name
        self.fmt = fmt
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count
    
    def __str__(self):
        fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(**self.__dict__)


def compute_dice(pred, target, num_classes, ignore_index=255):
    """Compute Dice coefficient"""
    if len(pred.shape) == 4:
        pred = torch.argmax(pred, dim=1)
    
    pred = pred.cpu().numpy().astype(np.int32)
    target = target.cpu().numpy().astype(np.int32)
    
    dice_per_class = []
    
    for class_id in range(num_classes):
        if class_id == ignore_index:
            continue
        
        pred_mask = (pred == class_id).astype(np.float32)
        target_mask = (target == class_id).astype(np.float32)
        
        intersection = np.sum(pred_mask * target_mask)
        dice = 2.0 * intersection / (np.sum(pred_mask) + np.sum(target_mask) + 1e-10)
        dice_per_class.append(dice)
    
    return np.mean(dice_per_class)
