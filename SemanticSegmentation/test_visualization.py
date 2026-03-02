import torch
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
from pathlib import Path

# Add project root to sys.path
root_dir = Path(__file__).resolve().parent
sys.path.append(str(root_dir))

from models.unet.model import UNET
from utils.dataset import get_cityscapes_loaders
from utils.visualization import visualize_predictions, overlay_prediction

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Configuration
    dataset_dir = '/home/system/wwwroot/moving/cvuser_training/trash/self/implement_from_scratch/SemanticSegmentation/cityscapes/Cityspaces'
    checkpoint_path = os.path.join(root_dir, 'checkpoints/unet/best_model.pth')
    
    if not os.path.exists(checkpoint_path):
        print(f"Error: Checkpoint not found at {checkpoint_path}")
        return

    # 1. Load Model
    print("Loading model...")
    model = UNET(in_channels=3, out_channels=19, features=[64, 128, 256, 512])
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    print("Model loaded successfully.")

    # 2. Load Dataset
    print("Loading dataset...")
    _, _, test_loader = get_cityscapes_loaders(
        dataset_dir, 
        batch_size=1, 
        num_workers=0, 
        img_size=(512, 1024), # Standard Cityscapes size or what you used in training
        augment=False
    )
    print("Dataset loaded.")

    # 3. Inference and Visualization
    print("Running inference on a sample...")
    images, masks = next(iter(test_loader))
    images = images.to(device)
    
    with torch.no_grad():
        outputs = model(images)
        if isinstance(outputs, tuple):
            outputs = outputs[0]
        preds = torch.argmax(outputs, dim=1).cpu().numpy()[0]
    
    # Preprocess image for visualization
    img_vis = images[0].cpu().permute(1, 2, 0).numpy()
    # Un-normalize if needed (if your loader uses Normalize)
    # Based on utils/dataset.py: A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img_vis = img_vis * std + mean
    img_vis = np.clip(img_vis, 0, 1)
    
    mask_vis = masks[0].numpy()
    
    print("Displaying side-by-side visualization...")
    visualize_predictions(img_vis, mask_vis, preds, save_path='test_side_by_side.png')
    
    print("Displaying overlay visualization...")
    overlay_prediction(img_vis, preds, alpha=0.5, save_path='test_overlay.png')
    
    print("Visualization completed. Results saved to 'test_side_by_side.png' and 'test_overlay.png'.")

if __name__ == '__main__':
    main()
