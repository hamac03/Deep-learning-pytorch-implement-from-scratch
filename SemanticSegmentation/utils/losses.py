import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossEntropyLoss(nn.Module):
    """Standard Cross Entropy Loss"""
    def __init__(self, num_classes, ignore_index=255, weight=None):
        super(CrossEntropyLoss, self).__init__()
        self.ignore_index = ignore_index
        self.ce_loss = nn.CrossEntropyLoss(
            ignore_index=ignore_index,
            weight=weight
        )

    def forward(self, logits, targets):
        """
        Args:
            logits: (B, C, H, W)
            targets: (B, H, W)
        """
        return self.ce_loss(logits, targets)


class DiceLoss(nn.Module):
    """Dice Loss for semantic segmentation"""
    def __init__(self, num_classes, ignore_index=255, smooth=1.0):
        super(DiceLoss, self).__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.smooth = smooth

    def forward(self, logits, targets):
        """
        Args:
            logits: (B, C, H, W)
            targets: (B, H, W)
        """
        # Create mask for valid pixels (exclude ignore_index)
        valid_mask = targets != self.ignore_index
        
        # Replace ignore_index with 0 for one_hot encoding (we'll mask it out anyway)
        targets_valid = targets.clone()
        targets_valid[~valid_mask] = 0
        
        logits = F.softmax(logits, dim=1)
        targets_one_hot = F.one_hot(targets_valid.long(), num_classes=self.num_classes).permute(0, 3, 1, 2).float()
        
        # Apply valid mask (B, 1, H, W) to targets_one_hot (B, C, H, W)
        valid_mask_expanded = valid_mask.unsqueeze(1).float()  # (B, 1, H, W)
        targets_one_hot = targets_one_hot * valid_mask_expanded
        logits = logits * valid_mask_expanded
        
        dice_loss = 0.0
        for c in range(self.num_classes):
            if c == self.ignore_index:
                continue
            
            pred = logits[:, c, :, :]
            target = targets_one_hot[:, c, :, :]
            
            intersection = (pred * target).sum()
            union = pred.sum() + target.sum()
            
            dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
            dice_loss += 1.0 - dice
        
        return dice_loss / (self.num_classes - 1)


class FocalLoss(nn.Module):
    """Focal Loss for handling class imbalance"""
    def __init__(self, num_classes, ignore_index=255, alpha=None, gamma=2.0):
        super(FocalLoss, self).__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits, targets):
        """
        Args:
            logits: (B, C, H, W)
            targets: (B, H, W)
        """
        logits = logits.permute(0, 2, 3, 1).contiguous().view(-1, self.num_classes)
        targets = targets.view(-1)
        
        # Create mask for valid pixels
        valid_mask = targets != self.ignore_index
        logits = logits[valid_mask]
        targets = targets[valid_mask]
        
        log_probs = F.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)
        
        ce_loss = F.nll_loss(log_probs, targets.long(), reduction='none')
        
        # Get the probability of the correct class
        class_probs = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        
        # Focal term
        focal_weight = (1 - class_probs) ** self.gamma
        focal_loss = focal_weight * ce_loss
        
        if self.alpha is not None:
            if isinstance(self.alpha, (float, int)):
                alpha_t = self.alpha
            else:
                alpha_t = self.alpha.gather(0, targets)
            focal_loss = alpha_t * focal_loss
        
        return focal_loss.mean()


class ComboLoss(nn.Module):
    """Combination of Cross Entropy and Dice Loss"""
    def __init__(self, num_classes, ignore_index=255, ce_weight=0.5, dice_weight=0.5):
        super(ComboLoss, self).__init__()
        self.ce_loss = CrossEntropyLoss(num_classes, ignore_index)
        self.dice_loss = DiceLoss(num_classes, ignore_index)
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight

    def forward(self, logits, targets):
        ce = self.ce_loss(logits, targets)
        dice = self.dice_loss(logits, targets)
        return self.ce_weight * ce + self.dice_weight * dice


class OhemCELoss(nn.Module):
    """Online Hard Example Mining Cross Entropy Loss"""
    def __init__(self, num_classes, ignore_index=255, thresh=0.6, keep_ratio=0.7):
        super(OhemCELoss, self).__init__()
        self.ignore_index = ignore_index
        self.thresh = thresh
        self.keep_ratio = keep_ratio
        self.ce_loss = nn.CrossEntropyLoss(
            ignore_index=ignore_index,
            reduction='none'
        )

    def forward(self, logits, targets):
        """
        Args:
            logits: (B, C, H, W)
            targets: (B, H, W)
        """
        loss = self.ce_loss(logits, targets)
        
        # Create mask for valid pixels
        valid_mask = targets != self.ignore_index
        loss_valid = loss[valid_mask]
        
        if len(loss_valid) == 0:
            return loss.mean()
        
        # Sort and keep hard examples
        sorted_loss, _ = torch.sort(loss_valid, descending=True)
        keep_idx = int(sorted_loss.size(0) * self.keep_ratio)
        keep_idx = max(1, keep_idx)
        
        threshold = sorted_loss[keep_idx - 1]
        keep_mask = loss_valid >= threshold
        
        return loss_valid[keep_mask].mean()


class CityscapesLoss(nn.Module):
    """
    Optimized loss for Cityscapes: OHEM CE + Dice Loss
    OHEM helps with hard small objects, Dice helps with global structure.
    """
    def __init__(self, num_classes, ignore_index=255, 
                 ohem_thresh=0.7, ohem_keep=0.7, 
                 dice_smooth=1.0, ohem_weight=0.7, dice_weight=0.3):
        super(CityscapesLoss, self).__init__()
        self.ohem_ce = OhemCELoss(num_classes, ignore_index, ohem_thresh, ohem_keep)
        self.dice = DiceLoss(num_classes, ignore_index, dice_smooth)
        self.ohem_weight = ohem_weight
        self.dice_weight = dice_weight

    def forward(self, logits, targets):
        ohem_loss = self.ohem_ce(logits, targets)
        dice_loss = self.dice(logits, targets)
        return self.ohem_weight * ohem_loss + self.dice_weight * dice_loss
