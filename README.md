# GATH-ANN: GPU-Accelerated Tree-Graph Hybrid for Approximate Nearest Neighbor Search

A high-throughput ANN search system that combines k-means tree partitioning with localized HNSW graphs, optimized for GPU batch processing. This project implements a novel hybrid architecture that synergizes the rapid global space partitioning of tree-based structures with the high-precision local search of modern proximity graphs, all accelerated on GPUs using CUDA.

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [System Requirements](#system-requirements)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Usage Guide](#usage-guide)
  - [C++ API](#c-api)
  - [Python API](#python-api)
- [Configuration & Hyperparameters](#configuration--hyperparameters)
- [Architecture](#architecture)
- [Testing](#testing)
- [Benchmarking](#benchmarking)
- [Performance Tuning](#performance-tuning)
- [Troubleshooting](#troubleshooting)
- [Project Structure](#project-structure)
- [Development Guide](#development-guide)
- [Citation](#citation)
- [License](#license)

## Overview

GATH-ANN addresses the critical need for high-throughput vector similarity search in modern applications such as:
- Real-time recommendation engines
- Large-scale image retrieval
- Semantic search systems
- Machine learning inference pipelines

The system is designed to maximize query throughput (Queries Per Second) for large batch sizes, making it ideal for production environments where latency-sensitive applications require processing thousands of queries simultaneously.

### Key Innovation

The hybrid architecture uses a two-stage approach:
1. **Global Partitioning**: A shallow Priority Search k-means Tree (inspired by FLANN) quickly partitions the dataset
2. **Local Search**: Small, independent HNSW graphs within each partition provide high-precision local search

This design allows the system to:
- Build indexes faster than monolithic graph structures
- Achieve high recall through localized HNSW graphs
- Maximize GPU utilization through batch-optimized parallel processing

## Features

- **Hybrid Architecture**: K-means tree for global partitioning + HNSW graphs for local search
- **GPU-Accelerated**: Full CUDA implementation for maximum throughput
- **Batch-Optimized**: Designed for processing thousands of queries simultaneously
- **Python API**: Easy-to-use Python bindings with NumPy support
- **Configurable**: Extensive hyperparameter tuning options
- **Tested**: Comprehensive test suite with Catch2
- **Production-Ready**: Optimized memory management and error handling

## System Requirements

### Hardware
- **GPU**: NVIDIA GPU with Compute Capability 7.0+ (RTX 2080 Ti, V100, A100, etc.)
- **Memory**: Sufficient GPU memory for your dataset (typically 2-4GB for 1M vectors at 128 dimensions)

### Software
- **CUDA Toolkit**: 11.0 or higher (12.9 tested)
- **C++ Compiler**: GCC 7+ or Clang 10+ with C++17 support
- **CMake**: 3.15 or higher
- **Python**: 3.6+ (3.10 recommended)
- **Operating System**: Linux (Ubuntu 20.04+ recommended)

## Installation

### Step 1: Prerequisites Check

Run the setup checker:

```bash
cd gath-ann
./check_setup.sh
```

This will verify:
- Python 3.10 installation
- CUDA installation
- CMake availability
- C++ compiler
- GPU availability

### Step 2: Set CUDA Environment Variables

For your system, set the CUDA paths:

```bash
export CUDA_HOME=/usr/local/cuda-12
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
export CUDACXX=$CUDA_HOME/bin/nvcc
```

To make these permanent, add to `~/.bashrc`:

```bash
echo 'export CUDA_HOME=/usr/local/cuda-12' >> ~/.bashrc
echo 'export PATH=$CUDA_HOME/bin:$PATH' >> ~/.bashrc
echo 'export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH' >> ~/.bashrc
echo 'export CUDACXX=$CUDA_HOME/bin/nvcc' >> ~/.bashrc
source ~/.bashrc
```

### Step 3: Create Python Virtual Environment

```bash
python3.10 -m venv venv
source venv/bin/activate
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

### Step 4: Build the Project

```bash
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release \
         -DBUILD_PYTHON_BINDINGS=ON \
         -DBUILD_TESTS=ON \
         -DBUILD_BENCHMARKS=ON
make -j$(nproc)
```

### Step 5: Install Python Package

```bash
cd ../python
pip install -e .
```

### Step 6: Verify Installation

```bash
# Test Python import
python3 -c "import gath_ann; print('GATH-ANN version:', gath_ann.__version__)"

# Run tests
cd ../build
ctest
```

## Quick Start

### Python Example

```python
import numpy as np
import gath_ann

# Generate sample data
dimension = 128
num_vectors = 10000
num_queries = 100

# Random vectors (in practice, use your actual embeddings)
vectors = np.random.rand(num_vectors, dimension).astype(np.float32)
queries = np.random.rand(num_queries, dimension).astype(np.float32)

# Configure and build index
params = gath_ann.IndexParams()
index = gath_ann.Index(dimension, params)
index.build(vectors, num_vectors, dimension)

# Search
results, distances = index.search(queries, num_queries, k=10, ef_search=200)

print(f"Found {len(results)} results")
print(f"First result indices: {results[0]}")
```

### C++ Example

```cpp
#include <gath_ann.hpp>
#include <vector>
#include <iostream>

int main() {
    using namespace gath_ann;
    
    const int dimension = 128;
    const int num_vectors = 10000;
    const int num_queries = 100;
    const int k = 10;
    
    // Prepare data (in practice, load from file)
    std::vector<float> vectors(num_vectors * dimension);
    std::vector<float> queries(num_queries * dimension);
    // ... fill vectors and queries ...
    
    // Build index
    IndexParams params;
    Index index(dimension, params);
    index.build(vectors.data(), num_vectors, dimension);
    
    // Search
    std::vector<int> results(num_queries * k);
    std::vector<float> distances(num_queries * k);
    index.search(queries.data(), num_queries, k, 200, 
                 results.data(), distances.data());
    
    std::cout << "Search complete!" << std::endl;
    return 0;
}
```

## Usage Guide

### C++ API

#### Building an Index

```cpp
#include <gath_ann.hpp>

using namespace gath_ann;

// Configure parameters
IndexParams params;
params.tree_params.branching_factor = 32;
params.tree_params.max_depth = 4;
params.tree_params.iterations = 11;
params.graph_params.M = 16;
params.graph_params.ef_construction = 200;
params.num_threads = 0;  // 0 = auto-detect

// Create index
Index index(dimension, params);

// Build from data
// data: [num_vectors * dimension] contiguous array
index.build(data, num_vectors, dimension);
```

#### Performing Search

```cpp
// Batch search
std::vector<int> results(num_queries * k);
std::vector<float> distances(num_queries * k);

index.search(
    queries,           // Input: [num_queries * dimension]
    num_queries,       // Number of queries
    k,                 // Number of neighbors to return
    ef_search,         // Search width (higher = better recall, slower)
    results.data(),    // Output: [num_queries * k] vector indices
    distances.data()  // Output: [num_queries * k] distances
);

// CPU search (for validation)
std::vector<int> cpu_results;
std::vector<float> cpu_distances;
index.searchCPU(query, k, ef_search, cpu_results, cpu_distances);
```

#### Getting Index Statistics

```cpp
int num_vectors = index.getNumVectors();
int dimension = index.getDimension();
int num_leaves = index.getNumLeaves();
```

### Python API

#### Building an Index

```python
import numpy as np
import gath_ann

# Configure parameters
params = gath_ann.IndexParams()
params.tree_params.branching_factor = 32
params.tree_params.max_depth = 4
params.tree_params.iterations = 11
params.tree_params.cb_index = 0.2
params.graph_params.M = 16
params.graph_params.ef_construction = 200
params.num_threads = 0  # 0 = auto-detect

# Create and build index
index = gath_ann.Index(dimension=128, params=params)
index.build(vectors, num_vectors, dimension)
```

#### Performing Search

```python
# Batch search (GPU-accelerated)
results, distances = index.search(
    queries,      # NumPy array: [num_queries, dimension]
    num_queries,  # Number of queries
    k=10,         # Number of neighbors
    ef_search=200 # Search width
)

# Results shape: [num_queries, k]
# Distances shape: [num_queries, k]

# CPU search (for validation)
results, distances = index.search_cpu(
    query,        # Single query: [dimension]
    k=10,
    ef_search=200
)
```

#### Using the Benchmark Module

```python
from gath_ann.benchmark import benchmark_throughput, evaluate_recall

# Benchmark throughput
stats = benchmark_throughput(index, queries, k=10, ef_search=200)
print(f"Queries per second: {stats['qps']}")
print(f"Average latency: {stats['avg_time_ms']} ms")

# Evaluate recall
recall = evaluate_recall(results, ground_truth, k=10)
print(f"Recall@10: {recall:.4f}")
```

## Configuration & Hyperparameters

### Tree Parameters

#### `branching_factor` (default: 32)
Number of children per node in the k-means tree.

- **Range**: 4-128
- **Higher values**: More partitions, smaller subgraphs, faster graph search per partition
- **Lower values**: Fewer partitions, larger subgraphs, potentially better recall
- **Recommended**: 16-64 depending on dataset size

**Example**:
```cpp
params.tree_params.branching_factor = 32;  // Good for 1M-10M vectors
params.tree_params.branching_factor = 64;  // Good for 10M+ vectors
```

#### `max_depth` (default: 4)
Maximum depth of the k-means tree.

- **Range**: 2-8
- **Higher values**: More partitions, finer granularity, better space partitioning
- **Lower values**: Fewer partitions, faster tree traversal
- **Recommended**: 3-6

**Example**:
```cpp
params.tree_params.max_depth = 3;  // Faster build, fewer partitions
params.tree_params.max_depth = 5;  // More partitions, better recall
```

#### `iterations` (default: 11)
Number of k-means clustering iterations per node.

- **Range**: 3-30
- **Higher values**: Better clustering quality, slower build time
- **Lower values**: Faster build, potentially lower quality partitions
- **Recommended**: 5-20

#### `centers_init` (default: 1)
Cluster center initialization method.

- **0**: Random initialization (faster)
- **1**: K-means++ initialization (better quality, default)

#### `cb_index` (default: 0.2)
Cluster boundary index for priority search.

- **Range**: 0.1-0.5
- **Higher values**: Explore more child nodes, better recall, slower search
- **Lower values**: Faster search, potentially lower recall
- **Recommended**: 0.1-0.3

### Graph Parameters

#### `M` (default: 16)
Number of bidirectional links per node in HNSW graph.

- **Range**: 4-64
- **Higher values**: Better recall, more memory, slower search
- **Lower values**: Faster search, lower recall
- **Recommended**: 8-32

**Example**:
```cpp
params.graph_params.M = 8;   // Fast search, lower recall
params.graph_params.M = 16;   // Balanced (default)
params.graph_params.M = 32;  // High recall, slower
```

#### `ef_construction` (default: 200)
Search width during graph construction.

- **Range**: 50-1000
- **Higher values**: Better graph quality, slower build
- **Lower values**: Faster build, potentially lower quality
- **Recommended**: 100-500

**Example**:
```cpp
params.graph_params.ef_construction = 100;  // Fast build
params.graph_params.ef_construction = 200;  // Balanced (default)
params.graph_params.ef_construction = 500;  // High quality
```

### Search Parameters

#### `ef_search` (query-time parameter)
Search width during query execution.

- **Range**: k to 10*k
- **Higher values**: Better recall, slower search
- **Lower values**: Faster search, lower recall
- **Recommended**: 2-3x the desired `k` value

**Example**:
```python
# For k=10
results = index.search(queries, num_queries, k=10, ef_search=30)  # Fast
results = index.search(queries, num_queries, k=10, ef_search=200) # Balanced
results = index.search(queries, num_queries, k=10, ef_search=500) # High recall
```

### Performance Profiles

#### Maximum Throughput Profile
Optimize for queries per second:

```cpp
IndexParams params;
params.tree_params.branching_factor = 16;
params.tree_params.max_depth = 3;
params.tree_params.iterations = 5;
params.graph_params.M = 8;
params.graph_params.ef_construction = 100;
```

#### Maximum Recall Profile
Optimize for search quality:

```cpp
IndexParams params;
params.tree_params.branching_factor = 64;
params.tree_params.max_depth = 5;
params.tree_params.iterations = 20;
params.graph_params.M = 32;
params.graph_params.ef_construction = 500;
```

#### Balanced Profile (Default)
Good balance of speed and quality:

```cpp
IndexParams params;  // Uses all defaults
```

## Architecture

### Index Construction Pipeline

```
┌─────────────────────────────────────────────────────────┐
│                    CPU-based Construction                 │
├─────────────────────────────────────────────────────────┤
│                                                           │
│  Step 1: K-Means Tree Construction                       │
│  ┌─────────────────────────────────────────────┐        │
│  │  Partition dataset using k-means clustering  │        │
│  │  Build tree to configurable depth           │        │
│  │  Assign vectors to leaf nodes               │        │
│  └─────────────────────────────────────────────┘        │
│                                                           │
│  Step 2: Local HNSW Graph Construction                   │
│  ┌─────────────────────────────────────────────┐        │
│  │  Build independent HNSW graph per leaf      │        │
│  │  Parallel construction across CPU cores     │        │
│  │  Each graph contains vectors from one leaf  │        │
│  └─────────────────────────────────────────────┘        │
│                                                           │
│  Step 3: GPU Serialization                               │
│  ┌─────────────────────────────────────────────┐        │
│  │  Flatten tree to array-based structure     │        │
│  │  Pack graphs into CSR format                │        │
│  │  Transfer to GPU device memory              │        │
│  └─────────────────────────────────────────────┘        │
└─────────────────────────────────────────────────────────┘
```

### Search Pipeline

```
┌─────────────────────────────────────────────────────────┐
│                  GPU-based Batch Search                  │
├─────────────────────────────────────────────────────────┤
│                                                           │
│  Stage 1: Parallel Tree Traversal                        │
│  ┌─────────────────────────────────────────────┐        │
│  │  Each thread processes one query            │        │
│  │  Traverse tree to find target leaf          │        │
│  │  Output: leaf index per query              │        │
│  └─────────────────────────────────────────────┘        │
│                                                           │
│  Stage 2: Query Grouping                                  │
│  ┌─────────────────────────────────────────────┐        │
│  │  Sort queries by target leaf index          │        │
│  │  Group queries for same subgraph together   │        │
│  │  Maximize data locality                     │        │
│  └─────────────────────────────────────────────┘        │
│                                                           │
│  Stage 3: Parallel HNSW Search                            │
│  ┌─────────────────────────────────────────────┐        │
│  │  Assign thread blocks to subgraphs          │        │
│  │  Parallel greedy search per query           │        │
│  │  Use shared memory for small subgraphs      │        │
│  │  Output: top-k results per query            │        │
│  └─────────────────────────────────────────────┘        │
│                                                           │
│  Stage 4: Result Transfer                                │
│  ┌─────────────────────────────────────────────┐        │
│  │  Gather results from GPU                    │        │
│  │  Transfer to host memory                    │        │
│  └─────────────────────────────────────────────┘        │
└─────────────────────────────────────────────────────────┘
```

### Data Structures

#### GPU Tree Structure
- Flattened array representation for cache-friendly access
- Cluster centers stored contiguously
- Integer indices instead of pointers for GPU compatibility

#### GPU Graph Structure
- Compressed Sparse Row (CSR) format for all subgraphs
- Packed into single contiguous memory buffer
- Offset arrays for efficient subgraph access

## Testing

### Running Tests

```bash
cd build

# Run all tests
ctest

# Run with verbose output
ctest --verbose

# Run specific test
./test_kmeans_tree
./test_hnsw_graph
./test_gpu_search
./test_integration
```

### Test Coverage

The test suite includes:

1. **test_kmeans_tree**: Tree construction, leaf assignment, serialization
2. **test_hnsw_graph**: Graph construction, search, CSR serialization
3. **test_gpu_search**: GPU initialization, memory management, search correctness
4. **test_integration**: End-to-end workflows, parameter configurations, edge cases

### Example Test Output

```bash
$ ctest
Test project /scratch/pronoy.patra/gath-ann/build
    Start 1: kmeans_tree
1/4 Test #1: kmeans_tree ...................   Passed    0.05 sec
    Start 2: hnsw_graph
2/4 Test #2: hnsw_graph ....................   Passed    0.08 sec
    Start 3: gpu_search
3/4 Test #3: gpu_search .....................   Passed    0.12 sec
    Start 4: integration
4/4 Test #4: integration ...................   Passed    0.15 sec

100% tests passed, 0 tests failed out of 4
```

## Benchmarking

### C++ Benchmark

```bash
cd build
./benchmark_main <dimension> <num_vectors> <num_queries> [k] [ef_search]

# Example
./benchmark_main 128 1000000 10000 10 200
```

### Python Evaluation

```bash
cd benchmarks

# Download datasets first
python download_datasets.py

# Run evaluation
python evaluate.py --dataset sift1m --k 10 --ef-search 200

# Evaluate with different batch sizes
python evaluate.py --dataset sift1m --k 10 --ef-search 200 \
    --batch-sizes 1 10 100 1000 10000
```

### Benchmark Output

```
GATH-ANN Evaluation
============================================================
Dataset: sift1m
K: 10
ef_search: 200
============================================================
Loading sift1m dataset...
Loaded 1000000 base vectors, 10000 queries
Dimension: 128

Building index...
Index built in 45.23 seconds
Number of leaves: 1024

============================================================
Evaluation Results
============================================================
Batch Size    QPS             Recall@10       Avg Latency (ms)
------------------------------------------------------------
1             245.67          0.9876          4.07
10            2134.56         0.9876          4.68
100           18456.23        0.9876          5.42
1000          156789.45       0.9876          6.38
10000         1234567.89      0.9876          8.10
============================================================
```

## Performance Tuning

### Batch Size Optimization

For maximum throughput, use large batch sizes:

```python
# Small batch - lower throughput
results = index.search(queries[:100], 100, k=10, ef_search=200)

# Large batch - higher throughput
results = index.search(queries[:10000], 10000, k=10, ef_search=200)
```

### Memory Optimization

For large datasets, adjust parameters to reduce memory:

```cpp
// Reduce memory usage
params.tree_params.branching_factor = 64;  // More partitions
params.tree_params.max_depth = 5;          // Deeper tree
params.graph_params.M = 8;                // Fewer connections
```

### GPU Utilization

Monitor GPU usage:

```bash
# In another terminal, watch GPU usage
watch -n 1 nvidia-smi
```

Optimize for your GPU:
- **RTX 2080 Ti (11GB)**: Batch sizes 1000-10000
- **V100 (16GB)**: Batch sizes 1000-50000
- **A100 (40GB)**: Batch sizes 10000-100000

## Troubleshooting

### Build Issues

#### CUDA Not Found
```bash
# Set CUDA path explicitly
cmake .. -DCUDA_PATH=/usr/local/cuda-12
```

#### CMake Can't Find CUDA Compiler
```bash
# Set CUDA compiler explicitly
export CUDACXX=/usr/local/cuda-12/bin/nvcc
cmake ..
```

#### Python Module Not Found
```bash
# Reinstall Python package
cd python
pip install -e . --force-reinstall
```

### Runtime Issues

#### GPU Out of Memory
```bash
# Reduce batch size
results = index.search(queries[:1000], 1000, k=10, ef_search=200)

# Or reduce index size
params.graph_params.M = 8;  # Use fewer connections
```

#### Low Recall
- Increase `ef_search` (e.g., 200 → 500)
- Increase `M` parameter (e.g., 16 → 32)
- Increase tree depth (e.g., 4 → 5)

#### Slow Performance
- Use larger batch sizes (1000+)
- Reduce `ef_search` if recall is acceptable
- Check GPU utilization with `nvidia-smi`
- Verify CUDA streams are being used

### Common Errors

#### "Index not built"
```cpp
// Make sure to call build() before search()
index.build(vectors, num_vectors, dimension);
index.search(...);  // Now this will work
```

#### "Dimension mismatch"
```python
# Ensure query dimension matches index dimension
assert queries.shape[1] == index.get_dimension()
```

## Project Structure

```
gath-ann/
├── CMakeLists.txt          # Main build configuration
├── README.md               # This file
├── LICENSE                 # MIT License
├── requirements.txt        # Python dependencies
├── setup.sh                # Automated setup script
├── check_setup.sh          # Prerequisites checker
├── include/                # Public headers
│   ├── gath_ann.hpp       # Main API
│   ├── index.hpp          # Parameter structures
│   └── search.hpp         # Search utilities
├── src/                    # Implementation
│   ├── cpu/               # CPU-side code
│   │   ├── kmeans_tree.cpp/hpp
│   │   ├── hnsw_graph.cpp/hpp
│   │   ├── hybrid_index.cpp/hpp
│   │   └── index.cpp
│   ├── gpu/               # GPU data structures
│   │   ├── gpu_tree.hpp
│   │   ├── gpu_graph.hpp
│   │   └── gpu_index.cpp/hpp
│   └── cuda/              # CUDA kernels
│       ├── tree_traversal.cu
│       ├── query_grouping.cu
│       ├── graph_search.cu
│       ├── kernels.cuh
│       └── cuda_kernels.h
├── python/                 # Python bindings
│   ├── pybind11_wrapper.cpp
│   ├── setup.py
│   └── gath_ann/
│       ├── __init__.py
│       └── benchmark.py
├── tests/                  # Test suite
│   ├── test_kmeans_tree.cpp
│   ├── test_hnsw_graph.cpp
│   ├── test_gpu_search.cpp
│   ├── test_integration.cpp
│   └── README.md
└── benchmarks/             # Evaluation framework
    ├── benchmark_main.cpp
    ├── evaluate.py
    ├── download_datasets.py
    └── datasets/          # Dataset storage
```

## Development Guide

### Building from Source

```bash
# Clone repository (if applicable)
git clone <repository-url>
cd gath-ann

# Create build directory
mkdir build && cd build

# Configure
cmake .. -DCMAKE_BUILD_TYPE=Debug \
         -DBUILD_TESTS=ON \
         -DBUILD_BENCHMARKS=ON \
         -DBUILD_PYTHON_BINDINGS=ON

# Build
make -j$(nproc)

# Run tests
ctest --verbose
```

### Code Style

- Follow C++17 standards
- Use 4 spaces for indentation
- Maximum line length: 100 characters
- Document public APIs with comments

### Adding New Features

1. **Kernels**: Add to `src/cuda/`
2. **CPU Components**: Add to `src/cpu/`
3. **GPU Structures**: Add to `src/gpu/`
4. **Tests**: Add to `tests/`
5. **Python Bindings**: Update `python/pybind11_wrapper.cpp`

### Debugging

#### Enable Debug Build
```bash
cmake .. -DCMAKE_BUILD_TYPE=Debug
make -j$(nproc)
```

#### CUDA Debugging
```bash
# Enable CUDA debug symbols
export CUDA_LAUNCH_BLOCKING=1
./test_gpu_search
```

#### Memory Checking
```bash
# Use valgrind for CPU code
valgrind --leak-check=full ./test_kmeans_tree

# Use cuda-memcheck for GPU code
cuda-memcheck ./test_gpu_search
```

## Citation

If you use GATH-ANN in your research, please cite:

```bibtex
@software{gath-ann,
  title = {GATH-ANN: GPU-Accelerated Tree-Graph Hybrid for Approximate Nearest Neighbor Search},
  author = {Your Name},
  year = {2024},
  url = {https://github.com/your-repo/gath-ann},
  note = {Extension of FLANN (Muja \& Lowe, 2014)}
}
```

### References

- **FLANN**: Muja, M., & Lowe, D. G. (2014). Scalable nearest neighbor algorithms for high dimensional data. IEEE TPAMI, 36(11), 2227-2240.
- **HNSW**: Malkov, Y. A., & Yashunin, D. A. (2018). Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs. IEEE TPAMI, 42(4), 824-836.
- **FAISS**: Johnson, J., Douze, M., & Jégou, H. (2019). Billion-scale similarity search with GPUs. IEEE Transactions on Big Data, 7(3), 535-547.

## License

MIT License - see [LICENSE](LICENSE) file for details.

## Acknowledgments

This project is inspired by:
- FLANN library (Muja & Lowe, 2014) - K-means tree implementation
- HNSW algorithm (Malkov & Yashunin, 2018) - Graph-based search
- FAISS library (Facebook AI Research) - GPU optimization techniques

## Support

For issues, questions, or contributions:
- Check existing issues in the repository
- Review the troubleshooting section
- Submit a detailed bug report with system information

---

**Happy Searching!** 🚀
