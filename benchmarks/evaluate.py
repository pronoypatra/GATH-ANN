#!/usr/bin/env python3
"""
Evaluation script for GATH-ANN
"""

import numpy as np
import time
import sys
import argparse
from pathlib import Path

# Add paths for imports
project_root = Path(__file__).parent.parent
build_dir = project_root / "build"
python_dir = project_root / "python"

sys.path.insert(0, str(build_dir))
sys.path.insert(0, str(python_dir))

try:
    # Try to import the compiled module
    try:
        import importlib.util
        so_file = list(build_dir.glob("gath_ann*.so"))[0]
        spec = importlib.util.spec_from_file_location("gath_ann", so_file)
        gath_ann = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gath_ann)
    except (IndexError, AttributeError):
        # Fallback to regular import
        import gath_ann
    
    # Try to import benchmark functions
    try:
        from gath_ann.benchmark import evaluate_recall, benchmark_throughput, run_benchmark
    except ImportError:
        # Define locally if not available
        def evaluate_recall(results, ground_truth, k):
            num_queries = results.shape[0]
            recalls = []
            for i in range(num_queries):
                result_set = set(results[i, :k])
                truth_set = set(ground_truth[i, :k])
                intersection = len(result_set & truth_set)
                recall = intersection / len(truth_set) if len(truth_set) > 0 else 0.0
                recalls.append(recall)
            return np.mean(recalls)
        
        def benchmark_throughput(index, queries, k, ef_search, num_runs=10):
            num_queries = queries.shape[0]
            times = []
            for _ in range(num_runs):
                start = time.time()
                _ = index.search(queries, num_queries, k, ef_search)
                end = time.time()
                times.append(end - start)
            avg_time = np.mean(times)
            return {'qps': num_queries / avg_time, 'avg_time_ms': avg_time * 1000}
        
        def run_benchmark(*args, **kwargs):
            return {}
            
except ImportError as e:
    print(f"Error: gath_ann module not found: {e}")
    print("Please build the Python bindings first:")
    print("  cd build && make gath_ann_py")
    print("  cd ../python && pip install -e .")
    sys.exit(1)

def read_fvecs(filename: str):
    """Read .fvecs file format"""
    vectors = []
    with open(filename, 'rb') as f:
        while True:
            dim_bytes = f.read(4)
            if not dim_bytes:
                break
            dim = int.from_bytes(dim_bytes, 'little')
            vec = np.frombuffer(f.read(dim * 4), dtype=np.float32)
            vectors.append(vec)
    return np.array(vectors)

def read_ivecs(filename: str):
    """Read .ivecs file format"""
    vectors = []
    with open(filename, 'rb') as f:
        while True:
            dim_bytes = f.read(4)
            if not dim_bytes:
                break
            dim = int.from_bytes(dim_bytes, 'little')
            vec = np.frombuffer(f.read(dim * 4), dtype=np.int32)
            vectors.append(vec)
    return np.array(vectors)

def evaluate_dataset(
    dataset_name: str,
    k: int = 10,
    ef_search: int = 200,
    batch_sizes: list = [1, 10, 100, 1000, 10000]
):
    """Evaluate GATH-ANN on a dataset"""
    
    datasets_dir = Path(__file__).parent / "datasets" / dataset_name
    
    # Load dataset
    print(f"Loading {dataset_name} dataset...")
    base_file = datasets_dir / f"{dataset_name.split('1')[0]}_base.fvecs"
    query_file = datasets_dir / f"{dataset_name.split('1')[0]}_query.fvecs"
    gt_file = datasets_dir / f"{dataset_name.split('1')[0]}_groundtruth.ivecs"
    
    if not all(f.exists() for f in [base_file, query_file, gt_file]):
        print(f"Error: Dataset files not found in {datasets_dir}")
        print("Please run download_datasets.py first")
        return
    
    base_vectors = read_fvecs(str(base_file))
    query_vectors = read_fvecs(str(query_file))
    ground_truth = read_ivecs(str(gt_file))
    
    print(f"Loaded {len(base_vectors)} base vectors, {len(query_vectors)} queries")
    print(f"Dimension: {base_vectors.shape[1]}")
    
    # Create index
    print("\nBuilding index...")
    params = gath_ann.IndexParams()
    params.tree_params.branching_factor = 32
    params.tree_params.max_depth = 4
    params.graph_params.M = 16
    params.graph_params.ef_construction = 200
    
    index = gath_ann.Index(base_vectors.shape[1], params)
    
    build_start = time.time()
    index.build(base_vectors, len(base_vectors), base_vectors.shape[1])
    build_time = time.time() - build_start
    
    print(f"Index built in {build_time:.2f} seconds")
    print(f"Number of leaves: {index.get_num_leaves()}")
    
    # Evaluate at different batch sizes
    print("\n" + "=" * 60)
    print("Evaluation Results")
    print("=" * 60)
    print(f"{'Batch Size':<12} {'QPS':<15} {'Recall@' + str(k):<15} {'Avg Latency (ms)':<15}")
    print("-" * 60)
    
    results = []
    
    for batch_size in batch_sizes:
        if batch_size > len(query_vectors):
            continue
        
        batch_queries = query_vectors[:batch_size]
        batch_gt = ground_truth[:batch_size]
        
        # Search
        search_start = time.time()
        batch_results, batch_distances = index.search(
            batch_queries, batch_size, k, ef_search
        )
        search_time = time.time() - search_start
        
        # Compute recall
        recall = evaluate_recall(batch_results, batch_gt, k)
        
        # Compute metrics
        qps = batch_size / search_time
        avg_latency = (search_time / batch_size) * 1000
        
        results.append({
            'batch_size': batch_size,
            'qps': qps,
            'recall': recall,
            'latency_ms': avg_latency
        })
        
        print(f"{batch_size:<12} {qps:<15.2f} {recall:<15.4f} {avg_latency:<15.2f}")
    
    print("=" * 60)
    
    return results

def main():
    parser = argparse.ArgumentParser(description="Evaluate GATH-ANN")
    parser.add_argument("--dataset", type=str, default="sift1m",
                       choices=["sift1m", "gist1m"],
                       help="Dataset to evaluate")
    parser.add_argument("--k", type=int, default=10,
                       help="Number of nearest neighbors")
    parser.add_argument("--ef-search", type=int, default=200,
                       help="Search width (ef_search)")
    parser.add_argument("--batch-sizes", type=int, nargs="+",
                       default=[1, 10, 100, 1000, 10000],
                       help="Batch sizes to evaluate")
    
    args = parser.parse_args()
    
    print("GATH-ANN Evaluation")
    print("=" * 60)
    print(f"Dataset: {args.dataset}")
    print(f"K: {args.k}")
    print(f"ef_search: {args.ef_search}")
    print("=" * 60)
    
    results = evaluate_dataset(
        args.dataset,
        k=args.k,
        ef_search=args.ef_search,
        batch_sizes=args.batch_sizes
    )
    
    print("\nEvaluation complete!")

if __name__ == "__main__":
    main()

