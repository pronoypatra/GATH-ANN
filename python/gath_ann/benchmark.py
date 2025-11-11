"""
Benchmark utilities for GATH-ANN
"""

import numpy as np
import time
from typing import Tuple, List, Dict

def evaluate_recall(
    results: np.ndarray,
    ground_truth: np.ndarray,
    k: int
) -> float:
    """
    Compute recall@k
    
    Args:
        results: [num_queries, k] array of result indices
        ground_truth: [num_queries, k] array of ground truth indices
        k: number of neighbors
    
    Returns:
        Average recall@k
    """
    num_queries = results.shape[0]
    recalls = []
    
    for i in range(num_queries):
        result_set = set(results[i, :k])
        truth_set = set(ground_truth[i, :k])
        intersection = len(result_set & truth_set)
        recall = intersection / len(truth_set) if len(truth_set) > 0 else 0.0
        recalls.append(recall)
    
    return np.mean(recalls)

def benchmark_throughput(
    index,
    queries: np.ndarray,
    k: int,
    ef_search: int,
    num_runs: int = 10
) -> Dict[str, float]:
    """
    Benchmark query throughput
    
    Args:
        index: GATH-ANN Index instance
        queries: [num_queries, dimension] query vectors
        k: number of neighbors
        ef_search: search width
        num_runs: number of benchmark runs
    
    Returns:
        Dictionary with throughput metrics
    """
    num_queries = queries.shape[0]
    
    # Warmup
    _ = index.search(queries, num_queries, k, ef_search)
    
    # Benchmark
    times = []
    for _ in range(num_runs):
        start = time.time()
        _ = index.search(queries, num_queries, k, ef_search)
        end = time.time()
        times.append(end - start)
    
    avg_time = np.mean(times)
    std_time = np.std(times)
    qps = num_queries / avg_time
    
    return {
        'avg_time_ms': avg_time * 1000,
        'std_time_ms': std_time * 1000,
        'qps': qps,
        'throughput': qps * num_queries
    }

def run_benchmark(
    index,
    queries: np.ndarray,
    ground_truth: np.ndarray,
    k: int = 10,
    ef_search: int = 200
) -> Dict:
    """
    Run comprehensive benchmark
    
    Args:
        index: GATH-ANN Index instance
        queries: [num_queries, dimension] query vectors
        ground_truth: [num_queries, k] ground truth indices
        k: number of neighbors
        ef_search: search width
    
    Returns:
        Dictionary with benchmark results
    """
    num_queries = queries.shape[0]
    
    # Search
    results, distances = index.search(queries, num_queries, k, ef_search)
    
    # Compute recall
    recall = evaluate_recall(results, ground_truth, k)
    
    # Compute throughput
    throughput_stats = benchmark_throughput(index, queries, k, ef_search)
    
    return {
        'recall@{}'.format(k): recall,
        **throughput_stats,
        'num_queries': num_queries,
        'k': k,
        'ef_search': ef_search
    }

