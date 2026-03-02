"""
Utility functions for visualization and analysis
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
import cv2
from PIL import Image
import random


# Cityscapes color palette
CITYSCAPES_PALETTE = np.array([
    [128, 64, 128],    # road
    [244, 35, 232],    # sidewalk
    [70, 70, 70],      # building
    [102, 102, 156],   # wall
    [190, 153, 153],   # fence
    [153, 153, 153],   # pole
    [250, 170, 30],    # traffic light
    [220, 220, 0],     # traffic sign
    [107, 142, 35],    # vegetation
    [152, 251, 152],   # terrain
    [70, 130, 180],    # sky
    [220, 20, 60],     # person
    [255, 0, 0],       # rider
    [0, 0, 142],       # car
    [0, 0, 70],        # truck
    [0, 60, 100],      # bus
    [0, 80, 100],      # train
    [0, 0, 230],       # motorcycle
    [119, 11, 32],     # bicycle
])

CLASS_NAMES = [
    'road', 'sidewalk', 'building', 'wall', 'fence',
    'pole', 'traffic light', 'traffic sign', 'vegetation', 'terrain',
    'sky', 'person', 'rider', 'car', 'truck',
    'bus', 'train', 'motorcycle', 'bicycle'
]


def colorize_mask(mask, palette=CITYSCAPES_PALETTE):
    """
    Convert grayscale mask to colored image
    
    Args:
        mask: (H, W) array with class indices
        palette: (num_classes, 3) color palette
    
    Returns:
        (H, W, 3) colored image
    """
    colored = np.zeros((*mask.shape, 3), dtype=np.uint8)
    
    for class_id in range(len(palette)):
        colored[mask == class_id] = palette[class_id]
    
    # Mark void class as black
    colored[mask == 255] = [0, 0, 0]
    
    return colored


def visualize_predictions(image, mask, prediction, save_path=None):
    """
    Visualize input, ground truth, and prediction side by side
    
    Args:
        image: (H, W, 3) input image [0, 1] or [0, 255]
        mask: (H, W) ground truth
        prediction: (H, W) prediction
        save_path: path to save visualization
    """
    # Normalize image if needed
    if image.max() <= 1.0:
        image = (image * 255).astype(np.uint8)
    else:
        image = image.astype(np.uint8)
    
    # Colorize masks
    mask_colored = colorize_mask(mask)
    pred_colored = colorize_mask(prediction)
    
    # Create figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    axes[0].imshow(image)
    axes[0].set_title('Input Image')
    axes[0].axis('off')
    
    axes[1].imshow(mask_colored)
    axes[1].set_title('Ground Truth')
    axes[1].axis('off')
    
    axes[2].imshow(pred_colored)
    axes[2].set_title('Prediction')
    axes[2].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    plt.show()


def visualize_batch(images, masks, predictions=None, save_path=None, n_samples=4):
    """
    Visualize a batch of images with masks and optional predictions
    
    Args:
        images: (B, 3, H, W) tensor or (B, H, W, 3) array
        masks: (B, H, W) ground truth masks
        predictions: (B, H, W) predicted masks
        save_path: path to save visualization
        n_samples: number of samples to visualize
    """
    # Convert tensors to numpy
    if isinstance(images, torch.Tensor):
        images = images.cpu().numpy()
    if isinstance(masks, torch.Tensor):
        masks = masks.cpu().numpy()
    if predictions is not None and isinstance(predictions, torch.Tensor):
        predictions = predictions.cpu().numpy()
    
    # Reorder dimensions if needed
    if images.shape[1] == 3:  # (B, 3, H, W)
        images = images.transpose(0, 2, 3, 1)
    
    batch_size = min(n_samples, len(images))
    cols = 2 if predictions is None else 3
    
    fig, axes = plt.subplots(batch_size, cols, figsize=(5*cols, 5*batch_size))
    
    for i in range(batch_size):
        # Image
        img = images[i]
        if img.max() <= 1.0:
            img = (img * 255).astype(np.uint8)
        else:
            img = img.astype(np.uint8)
        
        axes[i, 0].imshow(img)
        axes[i, 0].set_title(f'Image {i}')
        axes[i, 0].axis('off')
        
        # Ground truth
        mask_colored = colorize_mask(masks[i])
        axes[i, 1].imshow(mask_colored)
        axes[i, 1].set_title(f'GT {i}')
        axes[i, 1].axis('off')
        
        # Predictions
        if predictions is not None:
            pred_colored = colorize_mask(predictions[i])
            axes[i, 2].imshow(pred_colored)
            axes[i, 2].set_title(f'Pred {i}')
            axes[i, 2].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    plt.show()


def plot_training_history(history, save_path=None):
    """
    Plot training and validation metrics
    
    Args:
        history: dict with training history
        save_path: path to save plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Loss
    axes[0, 0].plot(history['train_loss'], label='Train Loss')
    axes[0, 0].plot(history['val_loss'], label='Val Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Training & Validation Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # mIoU
    axes[0, 1].plot(history['train_miou'], label='Train mIoU')
    axes[0, 1].plot(history['val_miou'], label='Val mIoU')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('mIoU')
    axes[0, 1].set_title('Mean IoU')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # Accuracy
    axes[1, 0].plot(history['val_acc'], label='Val Accuracy')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Accuracy')
    axes[1, 0].set_title('Overall Accuracy')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # Learning rate
    axes[1, 1].plot(history['learning_rate'], label='Learning Rate')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('LR')
    axes[1, 1].set_title('Learning Rate Schedule')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    axes[1, 1].set_yscale('log')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    plt.show()


def plot_confusion_matrix(confusion_matrix, class_names=CLASS_NAMES, save_path=None):
    """
    Plot confusion matrix
    
    Args:
        confusion_matrix: (num_classes, num_classes) array
        class_names: list of class names
        save_path: path to save plot
    """
    # Normalize
    normalized_cm = confusion_matrix.astype('float') / (confusion_matrix.sum(axis=1, keepdims=True) + 1e-10)
    
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(normalized_cm, interpolation='nearest', cmap='Blues')
    
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(confusion_matrix.shape[1]),
           yticks=np.arange(confusion_matrix.shape[0]),
           yticklabels=class_names,
           ylabel='True label',
           xlabel='Predicted label')
    
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    
    # Add text
    thresh = normalized_cm.max() / 2.
    for i in range(confusion_matrix.shape[0]):
        for j in range(confusion_matrix.shape[1]):
            ax.text(j, i, f'{normalized_cm[i, j]:.2f}',
                   ha="center", va="center",
                   color="white" if normalized_cm[i, j] > thresh else "black",
                   fontsize=8)
    
    fig.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    plt.show()


def plot_per_class_iou(iou_per_class, class_names=CLASS_NAMES, save_path=None):
    """
    Plot IoU for each class as bar chart
    
    Args:
        iou_per_class: array of IoU values
        class_names: list of class names
        save_path: path to save plot
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(class_names))
    bars = ax.bar(x, iou_per_class[:len(class_names)])
    
    # Color bars
    colors = plt.cm.viridis(iou_per_class / iou_per_class.max())
    for bar, color in zip(bars, colors):
        bar.set_color(color)
    
    ax.set_xlabel('Class')
    ax.set_ylabel('IoU')
    ax.set_title('Per-Class IoU')
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=45, ha='right')
    ax.set_ylim([0, 1])
    ax.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for i, (bar, iou) in enumerate(zip(bars, iou_per_class[:len(class_names)])):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{iou:.3f}',
               ha='center', va='bottom', fontsize=8)
    
    fig.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    plt.show()


def create_class_legend(class_names=CLASS_NAMES, palette=CITYSCAPES_PALETTE, save_path=None):
    """
    Create a legend showing class colors
    
    Args:
        class_names: list of class names
        palette: color palette
        save_path: path to save legend
    """
    fig, ax = plt.subplots(figsize=(8, 10))
    
    patches = []
    for i, (name, color) in enumerate(zip(class_names, palette)):
        # Normalize color if needed
        if color.max() > 1:
            color = color / 255.0
        patches.append(mpatches.Patch(color=color, label=name))
    
    ax.legend(handles=patches, loc='center', frameon=False, fontsize=12)
    ax.axis('off')
    
    fig.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    plt.show()


def overlay_prediction(image, prediction, alpha=0.5, save_path=None):
    """
    Overlay prediction on original image
    
    Args:
        image: (H, W, 3) input image
        prediction: (H, W) predicted mask
        alpha: transparency of overlay
        save_path: path to save result
    """
    # Normalize image
    if image.max() <= 1.0:
        image = (image * 255).astype(np.uint8)
    else:
        image = image.astype(np.uint8)
    
    # Colorize prediction
    pred_colored = colorize_mask(prediction).astype(np.uint8)
    
    # Overlay
    overlay = cv2.addWeighted(image, 1 - alpha, pred_colored, alpha, 0)
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    axes[0].imshow(image)
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    
    axes[1].imshow(overlay)
    axes[1].set_title(f'Prediction (α={alpha})')
    axes[1].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    plt.show()


def visualize_random_samples(model, dataset, device, n=3, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):
    """
    Randomly select n samples from dataset and visualize them with model predictions.
    Each sample is shown as: Original Image | Ground Truth | Prediction.
    
    Args:
        model: Trained segmentation model
        dataset: Dataset object (e.g., CityscapesDataset)
        device: torch.device
        n: Number of samples to visualize
        mean: Mean used for normalization (for un-normalization)
        std: Std used for normalization (for un-normalization)
    """
    model.eval()
    indices = random.sample(range(len(dataset)), min(n, len(dataset)))
    
    fig, axes = plt.subplots(n, 3, figsize=(18, 5 * n))
    
    # Handle single sample case (axes becomes 1D)
    if n == 1:
        axes = np.expand_dims(axes, axis=0)
        
    for i, idx in enumerate(indices):
        image, mask = dataset[idx]
        
        # Prepare for model inference
        input_tensor = image.unsqueeze(0).to(device)
        
        with torch.no_grad():
            output = model(input_tensor)
            if isinstance(output, tuple):
                output = output[0]
            prediction = torch.argmax(output, dim=1).squeeze(0).cpu().numpy()
            
        # Un-normalize image for visualization
        img_np = image.permute(1, 2, 0).numpy()
        img_np = (img_np * np.array(std) + np.array(mean)) * 255.0
        img_np = np.clip(img_np, 0, 255).astype(np.uint8)
        
        mask_np = mask.numpy()
        
        # Colorize masks
        mask_colored = colorize_mask(mask_np)
        pred_colored = colorize_mask(prediction)
        
        # Plotting
        axes[i, 0].imshow(img_np)
        axes[i, 0].set_title(f'Original Image (idx={idx})')
        axes[i, 0].axis('off')
        
        axes[i, 1].imshow(mask_colored)
        axes[i, 1].set_title('Ground Truth')
        axes[i, 1].axis('off')
        
        axes[i, 2].imshow(pred_colored)
        axes[i, 2].set_title('Prediction')
        axes[i, 2].axis('off')
        
    plt.tight_layout()
    plt.show()


def show_colors():
    """Helper to show class names and colors"""
    from utils.visualization import CLASS_NAMES, CITYSCAPES_PALETTE
    create_class_legend(CLASS_NAMES, CITYSCAPES_PALETTE)


if __name__ == '__main__':
    print("Visualization utilities loaded")
    print("\nAvailable functions:")
    print("- colorize_mask(): Convert mask to colored image")
    print("- visualize_predictions(): Show image, GT, and prediction")
    print("- visualize_batch(): Show batch of predictions")
    print("- plot_training_history(): Plot training curves")
    print("- plot_confusion_matrix(): Plot confusion matrix")
    print("- plot_per_class_iou(): Bar chart of per-class IoU")
    print("- create_class_legend(): Create class legend")
    print("- overlay_prediction(): Overlay prediction on image")
