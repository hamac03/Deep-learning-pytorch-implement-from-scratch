import os
import sys
import argparse
import torch
import torch.nn as nn
import json
import numpy as np
from tqdm import tqdm
from datetime import datetime
from pathlib import Path

# Add project root to path
root_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(root_dir))

try:
    from models.model_utils import get_model, MODELS_CONFIG
    from utils.dataset import get_cityscapes_loaders
    from utils.metrics import SegmentationMetrics, compute_dice
except ImportError as e:
    print(f"Import Error: {e}")
    sys.exit(1)

def evaluate_accuracy(model, dataloader, args, model_name):
    """Evaluate Segmentation metrics on the validation/test set"""
    metrics = SegmentationMetrics(num_classes=19, ignore_index=255)
    dice_scores = []
    
    num_samples = 0
    max_samples = args.limit if args.limit > 0 else float('inf')
    
    progress_bar = tqdm(dataloader, desc=f"Evaluating Accuracy [{model_name}]")
    
    with torch.no_grad():
        for i, (images, masks) in enumerate(progress_bar):
            if num_samples >= max_samples:
                break
                
            batch_size = images.size(0)
            if num_samples + batch_size > max_samples:
                images = images[:int(max_samples - num_samples)]
                masks = masks[:int(max_samples - num_samples)]
                batch_size = images.size(0)

            images = images.to(args.device)
            masks = masks.to(args.device)
            
            outputs = model(images)
            
            if isinstance(outputs, tuple):
                outputs = outputs[0]
            
            # Update metrics
            metrics.update(outputs, masks)
            
            # Compute dice
            dice = compute_dice(outputs, masks, num_classes=19, ignore_index=255)
            dice_scores.append(dice)
            
            num_samples += batch_size
            
            progress_bar.set_postfix({
                'mIoU': f'{metrics.compute_miou():.4f}',
                'Acc': f'{metrics.compute_accuracy():.4f}'
            })
            
    return {
        'miou': float(metrics.compute_miou()),
        'acc': float(metrics.compute_accuracy()),
        'macc': float(metrics.compute_mclass_accuracy()),
        'mean_dice': float(np.mean(dice_scores)),
        'num_samples': num_samples
    }

def evaluate_model(model_name, args):
    print(f"\n{'='*60}")
    print(f"Evaluating model: {model_name}")
    print(f"{'='*60}")
    
    # Load model
    try:
        model = get_model(model_name, num_classes=19)
    except Exception as e:
        print(f"Error creating model {model_name}: {e}")
        return None

    # Load checkpoint
    if args.checkpoint:
        checkpoint_path = args.checkpoint
    else:
        # Try to find default checkpoint
        checkpoint_path = os.path.join(args.checkpoint_dir, model_name, "best_model.pth")
    
    if not os.path.exists(checkpoint_path):
        print(f"No checkpoint found at {checkpoint_path}. Skipping.")
        return None
        
    print(f"Loading weights from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=args.device, weights_only=False)
    state_dict = checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint
    model.load_state_dict(state_dict)
    model = model.to(args.device)
    model.eval()

    # Load Dataset
    _, _, test_loader = get_cityscapes_loaders(
        args.dataset_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        img_size=(args.img_size_h, args.img_size_w),
        augment=False
    )
    
    results = evaluate_accuracy(model, test_loader, args, model_name)
    results['model'] = model_name
    
    return results

def main():
    parser = argparse.ArgumentParser(description='Evaluate segmentation model accuracy')
    parser.add_argument('--model', type=str, default='all', help='Model name or "all"')
    parser.add_argument('--checkpoint', type=str, help='Path to specific checkpoint (optional)')
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--limit', type=int, default=0, help='Max number of images to test (0 for all)')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints')
    parser.add_argument('--dataset_dir', type=str, default='cityscapes/Cityspaces')
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--img_size_h', type=int, default=512)
    parser.add_argument('--img_size_w', type=int, default=512)
    
    args = parser.parse_args()
    
    models_to_test = []
    if args.model.lower() == 'all':
        models_to_test = list(MODELS_CONFIG.keys())
    else:
        if args.model.lower() in MODELS_CONFIG:
            models_to_test = [args.model.lower()]
        else:
            print(f"Model {args.model} not found in config. Available: {list(MODELS_CONFIG.keys())}")
            return

    all_results = []
    for model_name in models_to_test:
        res = evaluate_model(model_name, args)
        if res:
            all_results.append(res)
            
    # Save results
    if all_results:
        os.makedirs('results', exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        summary_path = f"results/accuracy_summary_{timestamp}.json"
        with open(summary_path, 'w') as f:
            json.dump(all_results, f, indent=4)
        print(f"\nAccuracy summary saved to {summary_path}")
        
        # Print comparison table
        print(f"\n{'='*80}")
        print(f"{'Model':<20} | {'mIoU':<10} | {'Accuracy':<10} | {'Dice':<10}")
        print(f"{'-'*80}")
        for res in all_results:
            print(f"{res['model']:<20} | {res['miou']:<10.4f} | {res['acc']:<10.4f} | {res['mean_dice']:<10.4f}")
        print(f"{'='*80}")

if __name__ == '__main__':
    main()
