import os
import sys
import argparse
import torch
import time
import json
import numpy as np
from datetime import datetime
from dotenv import load_dotenv

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from Classification.train import load_model
    from Classification.configs_train.model_config import MODELS_CONFIG
    from Classification.utils_train.data_loader import get_imagenet_dataloader
except ImportError as e:
    print(f"Import Error: {e}")
    sys.exit(1)

def benchmark_latency(model, args, model_name, input_tensor, warmup=20, iterations=100):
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
            start_time = time.time()
            _ = model(input_tensor)
            if args.device == 'cuda':
                torch.cuda.synchronize()
            end_time = time.time()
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

    # Evaluate Latency (Batch Size 1)
    avg, p50, p95 = benchmark_latency(model, args, model_name, input_tensor, warmup=args.warmup, iterations=args.iterations)

    return {
        'model': model_name,
        'latency_avg_ms': avg,
        'latency_p50_ms': p50,
        'latency_p95_ms': p95
    }

def main():
    parser = argparse.ArgumentParser(description='Benchmark model latency on single image inference')
    parser.add_argument('--model', type=str, default='all', help='Model name or "all"')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints')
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
            print(f"Model {args.model} not found in config")
            return

    # Load environment variables
    load_dotenv()
    hf_token = os.getenv("HF_TOKEN")

    # Load a single image from ImageNet validation set
    print("Loading ImageNet validation data for benchmarking...")
    try:
        dataloader = get_imagenet_dataloader(
            split='validation',
            batch_size=1,
            cache_dir='Dataset',
            num_workers=4,
            hf_token=hf_token
        )
        # Get one image
        images, _ = next(iter(dataloader))
        input_tensor = images[0:1] # Keep it as (1, 3, 224, 224)
        print(f"Loaded image of shape: {input_tensor.shape}")
    except Exception as e:
        print(f"Error loading ImageNet data: {e}")
        print("Falling back to random tensor.")
        input_tensor = torch.randn(1, 3, 224, 224)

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
