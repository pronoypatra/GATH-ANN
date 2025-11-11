# GATH-ANN Test Suite

This directory contains unit tests and integration tests for GATH-ANN.

## Test Files

- **test_kmeans_tree.cpp**: Tests for k-means tree construction, leaf assignment, and serialization
- **test_hnsw_graph.cpp**: Tests for HNSW graph construction, search, and serialization
- **test_gpu_search.cpp**: Tests for GPU functionality, memory management, and GPU search
- **test_integration.cpp**: End-to-end integration tests, correctness checks, and edge cases

## Building Tests

Tests are automatically built when `BUILD_TESTS=ON` (default):

```bash
cd build
cmake .. -DBUILD_TESTS=ON
make -j$(nproc)
```

## Running Tests

### Run all tests with CTest:

```bash
cd build
ctest
```

### Run specific test:

```bash
cd build
./test_kmeans_tree
./test_hnsw_graph
./test_gpu_search
./test_integration
```

### Run with verbose output:

```bash
cd build
ctest --verbose
```

### Run specific test with tags:

```bash
cd build
./test_integration "[integration]"
```

## Test Coverage

### K-Means Tree Tests
- Tree construction with different parameters
- Leaf assignment correctness
- Vector distribution across leaves
- GPU serialization

### HNSW Graph Tests
- Graph construction
- Search functionality
- Result validity
- CSR serialization
- Edge cases (empty input)

### GPU Search Tests
- GPU initialization
- Memory allocation and transfer
- Index build and GPU transfer
- Batch search execution
- CPU vs GPU comparison

### Integration Tests
- End-to-end build and search
- Search correctness
- Different parameter configurations
- Batch search performance
- Edge cases (small datasets, large k, etc.)

## Test Requirements

- CUDA-enabled GPU (for GPU tests)
- Catch2 testing framework (automatically downloaded by CMake)

## Notes

- GPU tests will be skipped if no CUDA device is available
- Some tests use fixed random seeds for reproducibility
- Test timeouts are set to 60-120 seconds depending on complexity

