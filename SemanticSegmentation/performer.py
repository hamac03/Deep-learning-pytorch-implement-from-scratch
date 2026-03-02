import os
import sys
import argparse
import torch
import time
import json
import numpy as np
from datetime import datetime
from pathlib import Path
from tqdm import tqdm

# Add project root to path
root_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(root_dir))

try:
    from models.model_utils import get_model, MODELS_CONFIG
    from utils.dataset import get_cityscapes_loaders
    from utils.metrics import SegmentationMetrics
except ImportError as e:
    print(f"Import Error: {e}")
    sys.exit(1)

def benchmark_latency(model, args, model_name, input_tensor, warmup=10, iterations=100):
    """Benchmark inference latency with batch size 1"""
    print(f"Benchmarking latency for {model_name} (BS=1, warmup={warmup}, iterations={iterations})...")
    
    # Ensure input tensor is on correct device
    input_tensor = input_tensor.to(args.device)
    
    # Warmup
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(input_tensor)
        if args.device == 'cuda':
            torch.cuda.synchronize()
            
    # Benchmark
    latencies = []
    with torch.no_grad():
        for _ in range(iterations):
            if args.device == 'cuda':
                torch.cuda.synchronize()
            start_time = time.perf_counter()
            _ = model(input_tensor)
            if args.device == 'cuda':
                torch.cuda.synchronize()
            end_time = time.perf_counter()
            latencies.append((end_time - start_time) * 1000) # ms
            
    avg_latency = np.mean(latencies)
    p50 = np.percentile(latencies, 50)
    p95 = np.percentile(latencies, 95)
    
    print(f"Latency Results - Avg: {avg_latency:.2f}ms | P50: {p50:.2f}ms | P95: {p95:.2f}ms")
    return avg_latency, p50, p95

def evaluate_performance(model_name, args, input_tensor):
    print(f"\n{'='*60}")
    print(f"Benchmarking performance: {model_name}")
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

    # Evaluate Latency (Batch Size 1)
    avg, p50, p95 = benchmark_latency(model, args, model_name, input_tensor, warmup=args.warmup, iterations=args.iterations)

    return {
        'model': model_name,
        'latency_avg_ms': float(avg),
        'latency_p50_ms': float(p50),
        'latency_p95_ms': float(p95)
    }

def main():
    parser = argparse.ArgumentParser(description='Benchmark segmentation model latency')
    parser.add_argument('--model', type=str, default='all', help='Model name or "all"')
    parser.add_argument('--checkpoint', type=str, help='Path to specific checkpoint (optional)')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints')
    parser.add_argument('--dataset_dir', type=str, default='/home/system/wwwroot/moving/cvuser_training/trash/self/implement_from_scratch/SemanticSegmentation/cityscapes/Cityspaces')
    parser.add_argument('--img_size_h', type=int, default=512)
    parser.add_argument('--img_size_w', type=int, default=1024)
    parser.add_argument('--warmup', type=int, default=100, help='Number of warmup iterations')
    parser.add_argument('--iterations', type=int, default=1000, help='Number of benchmark iterations')
    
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

    # Use a dummy input or a real image from dataset
    print(f"Creating input tensor of shape (1, 3, {args.img_size_h}, {args.img_size_w})")
    input_tensor = torch.randn(1, 3, args.img_size_h, args.img_size_w)

    all_results = []
    for model_name in models_to_test:
        res = evaluate_performance(model_name, args, input_tensor)
        if res:
            all_results.append(res)
            
    # Save all results
    if all_results:
        os.makedirs('results', exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        summary_path = f"results/performance_summary_{timestamp}.json"
        with open(summary_path, 'w') as f:
            json.dump(all_results, f, indent=4)
        print(f"\nPerformance summary saved to {summary_path}")
        
        # Print comparison table
        print(f"\n{'='*80}")
        print(f"{'Model':<20} | {'Avg Latency':<15} | {'P50':<12} | {'P95':<12}")
        print(f"{'-'*80}")
        for res in all_results:
            print(f"{res['model']:<20} | {res['latency_avg_ms']:<15.2f}ms | {res['latency_p50_ms']:<12.2f}ms | {res['latency_p95_ms']:<12.2f}ms")
        print(f"{'='*80}")

if __name__ == '__main__':
    main()
