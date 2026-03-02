import os
import sys
import argparse
import torch
import torch.nn as nn
import json
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
from datetime import datetime

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from Classification.train import load_model
    from Classification.utils_train.data_loader import get_imagenet_dataloader
    from Classification.configs_train.model_config import MODELS_CONFIG
except ImportError as e:
    print(f"Import Error: {e}")
    sys.exit(1)

def load_labels(label_path):
    """Load ImageNet class labels from file"""
    with open(label_path, 'r') as f:
        content = f.read()
        labels = eval(content)
    return labels

def accuracy(output, target, topk=(1,)):
    """Computes the accuracy over the k top predictions"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res

def visualize_predictions(images, labels, predictions, class_names, save_path, model_name):
    """Visualize a grid of images with predictions"""
    num_images = min(len(images), 16)
    if num_images == 0:
        return
        
    cols = 4
    rows = (num_images + cols - 1) // cols
    
    plt.figure(figsize=(20, 5 * rows))
    for i in range(num_images):
        plt.subplot(rows, cols, i + 1)
        img = images[i].cpu().numpy().transpose((1, 2, 0))
        # Denormalize
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img = std * img + mean
        img = np.clip(img, 0, 1)
        
        plt.imshow(img)
        
        true_label = labels[i].item()
        pred_label = predictions[i][0].item() # Top-1
        
        color = 'green' if true_label == pred_label else 'red'
        
        true_name = class_names[true_label].split(',')[0]
        pred_name = class_names[pred_label].split(',')[0]
        
        title = f"Model: {model_name}\nGT: {true_name}\nPred: {pred_name}"
        plt.title(title, color=color, fontsize=10)
        plt.axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Visualization saved to {save_path}")

def evaluate_accuracy(model, dataloader, args, class_names, model_name):
    """Evaluate Top-1 and Top-5 accuracy on the validation set"""
    top1_accs = []
    top5_accs = []
    
    all_images = []
    all_labels = []
    all_preds = []
    
    num_samples = 0
    max_samples = args.limit if args.limit > 0 else float('inf')
    
    progress_bar = tqdm(dataloader, desc=f"Evaluating Accuracy [{model_name}]")
    
    with torch.no_grad():
        for i, (images, labels) in enumerate(progress_bar):
            if num_samples >= max_samples:
                break
                
            batch_size = images.size(0)
            if num_samples + batch_size > max_samples:
                images = images[:int(max_samples - num_samples)]
                labels = labels[:int(max_samples - num_samples)]
                batch_size = images.size(0)

            images = images.to(args.device)
            labels = labels.to(args.device)
            
            outputs = model(images)
            
            # Accuracy
            acc1, acc5 = accuracy(outputs, labels, topk=(1, 5))
            top1_accs.append(acc1.item())
            top5_accs.append(acc5.item())
            
            # Store some predictions for visualization
            if len(all_images) < 16:
                _, pred = outputs.topk(5, 1, True, True)
                num_to_add = min(batch_size, 16 - len(all_images))
                all_images.extend([img for img in images[:num_to_add]])
                all_labels.extend([lbl for lbl in labels[:num_to_add]])
                all_preds.extend([p for p in pred[:num_to_add]])
            
            num_samples += batch_size
            
            progress_bar.set_postfix({
                'top1': f'{np.mean(top1_accs):.2f}%',
                'samples': num_samples
            })
            
    # Visualization logic
    if args.visualize:
        os.makedirs('results', exist_ok=True)
        vis_path = f"results/vis_{model_name}.png"
        visualize_predictions(all_images, all_labels, all_preds, class_names, vis_path, model_name)
    
    return np.mean(top1_accs), np.mean(top5_accs), num_samples

def evaluate_model(model_name, args, class_names):
    print(f"\n{'='*60}")
    print(f"Evaluating model: {model_name}")
    print(f"{'='*60}")
    
    # Load model
    try:
        model = load_model(model_name)
    except Exception as e:
        print(f"Error loading model {model_name}: {e}")
        return None

    # Load checkpoint
    checkpoint_dir = os.path.join(args.checkpoint_dir, MODELS_CONFIG[model_name]['model_name'])
    best_model_path = os.path.join(checkpoint_dir, "best_model.pth")
    
    if not os.path.exists(best_model_path):
        print(f"No checkpoint found at {best_model_path}. Skipping.")
        return None
        
    print(f"Loading weights from {best_model_path}")
    model.load_state_dict(torch.load(best_model_path, map_location=args.device))
    model = model.to(args.device)
    model.eval()

    # Evaluate Accuracy
    dataloader = get_imagenet_dataloader(
        split='validation',
        batch_size=args.batch_size,
        cache_dir=args.dataset_dir,
        num_workers=args.num_workers
    )
    
    top1, top5, num_samples = evaluate_accuracy(model, dataloader, args, class_names, model_name)

    return {
        'model': model_name,
        'top1_acc': top1,
        'top5_acc': top5,
        'num_samples': num_samples
    }

def main():
    parser = argparse.ArgumentParser(description='Evaluate model accuracy on ImageNet validation set')
    parser.add_argument('--model', type=str, default='all', help='Model name or "all"')
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--limit', type=int, default=0, help='Max number of images to test (0 for all)')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints')
    parser.add_argument('--dataset_dir', type=str, default='Dataset')
    parser.add_argument('--num_workers', type=int, default=16)
    parser.add_argument('--labels_path', type=str, default='imagenet1000_clsidx_to_labels.txt')
    parser.add_argument('--visualize', action='store_true', help='Generate prediction visualization')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.labels_path):
        print(f"Error: Labels file not found at {args.labels_path}")
        return
        
    class_names = load_labels(args.labels_path)
    
    models_to_test = []
    if args.model.lower() == 'all':
        models_to_test = list(MODELS_CONFIG.keys())
    else:
        if args.model.lower() in MODELS_CONFIG:
            models_to_test = [args.model.lower()]
        else:
            print(f"Model {args.model} not found in config")
            return

    all_results = []
    for model_name in models_to_test:
        res = evaluate_model(model_name, args, class_names)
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
        print(f"\n{'='*60}")
        print(f"{'Model':<20} | {'Top-1 Acc':<15} | {'Top-5 Acc':<15}")
        print(f"{'-'*60}")
        for res in all_results:
            print(f"{res['model']:<20} | {res['top1_acc']:<15.2f}% | {res['top5_acc']:<15.2f}%")
        print(f"{'='*60}")

if __name__ == '__main__':
    main()
