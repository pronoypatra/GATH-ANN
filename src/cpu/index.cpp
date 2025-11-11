#include "../../include/gath_ann.hpp"
#include "hybrid_index.hpp"
#include "../gpu/gpu_index.hpp"
#include "../cuda/cuda_kernels.h"
#include <cuda_runtime.h>
#include <cstring>
#include <stdexcept>
#include <iostream>

namespace gath_ann {

Index::Index(int dimension, const IndexParams& params)
    : dimension_(dimension),
      params_(params),
      num_vectors_(0),
      d_queries_(nullptr),
      d_leaf_indices_(nullptr),
      d_query_indices_(nullptr),
      d_leaf_starts_(nullptr),
      d_leaf_counts_(nullptr),
      d_results_(nullptr),
      d_distances_(nullptr),
      stream_(nullptr),
      gpu_initialized_(false) {
    
    cpu_index_ = std::make_unique<HybridIndex>(dimension_, params_);
}

Index::~Index() {
    cleanupGPU();
}

void Index::build(const float* data, int num_vectors, int dimension) {
    if (dimension != dimension_) {
        throw std::runtime_error("Dimension mismatch in Index::build");
    }
    
    num_vectors_ = num_vectors;
    
    // Build CPU index
    cpu_index_->build(data, num_vectors, dimension);
    
    // Serialize to GPU
    GPUTreeStructure gpu_tree;
    GPUPackedGraphs gpu_graphs;
    cpu_index_->serializeToGPU(gpu_tree, gpu_graphs);
    
    // Transfer to GPU
    gpu_index_ = std::make_unique<GPUIndex>();
    gpu_index_->transferFromCPU(gpu_tree, gpu_graphs);
    
    // Initialize GPU buffers
    initializeGPU();
}

void Index::search(
    const float* queries,
    int num_queries,
    int k,
    int ef_search,
    int* results,
    float* distances
) const {
    if (!gpu_index_ || !gpu_index_->isInitialized()) {
        throw std::runtime_error("Index not built or GPU not initialized");
    }
    
    if (!gpu_initialized_) {
        initializeGPU();
    }
    
    // Allocate temporary GPU buffers if needed
    size_t query_size = num_queries * dimension_ * sizeof(float);
    size_t result_size = num_queries * k * sizeof(int);
    size_t dist_size = num_queries * k * sizeof(float);
    
    float* d_queries_temp = nullptr;
    int* d_results_temp = nullptr;
    float* d_distances_temp = nullptr;
    int* d_leaf_indices_temp = nullptr;
    int* d_query_indices_temp = nullptr;
    int* d_leaf_starts_temp = nullptr;
    int* d_leaf_counts_temp = nullptr;
    
    cudaError_t err;
    
    // Allocate query buffer
    err = cudaMalloc(&d_queries_temp, query_size);
    if (err != cudaSuccess) {
        throw std::runtime_error("Failed to allocate GPU memory for queries");
    }
    
    // Copy queries to GPU
    err = cudaMemcpyAsync(d_queries_temp, queries, query_size, cudaMemcpyHostToDevice, stream_);
    if (err != cudaSuccess) {
        cudaFree(d_queries_temp);
        throw std::runtime_error("Failed to copy queries to GPU");
    }
    
    // Allocate result buffers
    err = cudaMalloc(&d_results_temp, result_size);
    if (err != cudaSuccess) {
        cudaFree(d_queries_temp);
        throw std::runtime_error("Failed to allocate GPU memory for results");
    }
    
    err = cudaMalloc(&d_distances_temp, dist_size);
    if (err != cudaSuccess) {
        cudaFree(d_queries_temp);
        cudaFree(d_results_temp);
        throw std::runtime_error("Failed to allocate GPU memory for distances");
    }
    
    // Allocate leaf index buffer
    err = cudaMalloc(&d_leaf_indices_temp, num_queries * sizeof(int));
    if (err != cudaSuccess) {
        cudaFree(d_queries_temp);
        cudaFree(d_results_temp);
        cudaFree(d_distances_temp);
        throw std::runtime_error("Failed to allocate GPU memory for leaf indices");
    }
    
    err = cudaMalloc(&d_query_indices_temp, num_queries * sizeof(int));
    if (err != cudaSuccess) {
        cudaFree(d_queries_temp);
        cudaFree(d_results_temp);
        cudaFree(d_distances_temp);
        cudaFree(d_leaf_indices_temp);
        throw std::runtime_error("Failed to allocate GPU memory for query indices");
    }
    
    int num_leaves = gpu_index_->getNumLeaves();
    err = cudaMalloc(&d_leaf_starts_temp, num_leaves * sizeof(int));
    if (err != cudaSuccess) {
        cudaFree(d_queries_temp);
        cudaFree(d_results_temp);
        cudaFree(d_distances_temp);
        cudaFree(d_leaf_indices_temp);
        cudaFree(d_query_indices_temp);
        throw std::runtime_error("Failed to allocate GPU memory for leaf starts");
    }
    
    err = cudaMalloc(&d_leaf_counts_temp, num_leaves * sizeof(int));
    if (err != cudaSuccess) {
        cudaFree(d_queries_temp);
        cudaFree(d_results_temp);
        cudaFree(d_distances_temp);
        cudaFree(d_leaf_indices_temp);
        cudaFree(d_query_indices_temp);
        cudaFree(d_leaf_starts_temp);
        throw std::runtime_error("Failed to allocate GPU memory for leaf counts");
    }
    
    // Stage 1: Tree traversal
    launchTreeTraversal(
        d_queries_temp,
        num_queries,
        dimension_,
        *gpu_index_,
        d_leaf_indices_temp,
        stream_
    );
    
    // Stage 2: Query grouping
    groupQueriesByLeaf(
        d_leaf_indices_temp,
        num_queries,
        d_query_indices_temp,
        d_leaf_starts_temp,
        d_leaf_counts_temp,
        num_leaves,
        stream_
    );
    
    // Stage 3: Graph search for each leaf
    // For simplicity, we'll process leaves sequentially
    // In production, this could be parallelized
    for (int leaf_id = 0; leaf_id < num_leaves; ++leaf_id) {
        // Get count and start for this leaf
        int leaf_count;
        int leaf_start;
        
        cudaMemcpyAsync(&leaf_count, &d_leaf_counts_temp[leaf_id], sizeof(int), 
                       cudaMemcpyDeviceToHost, stream_);
        cudaMemcpyAsync(&leaf_start, &d_leaf_starts_temp[leaf_id], sizeof(int), 
                       cudaMemcpyDeviceToHost, stream_);
        cudaStreamSynchronize(stream_);
        
        if (leaf_count > 0) {
            // Get query indices for this leaf
            int* leaf_query_indices = d_query_indices_temp + leaf_start;
            
            // Launch graph search (entry point 0 for now - would need proper entry points)
            launchGraphSearch(
                d_queries_temp,
                leaf_query_indices,
                leaf_count,
                dimension_,
                leaf_id,
                *gpu_index_,
                0,  // entry point
                ef_search,
                k,
                d_results_temp,
                d_distances_temp,
                stream_
            );
        }
    }
    
    // Synchronize stream
    cudaStreamSynchronize(stream_);
    
    // Copy results back
    err = cudaMemcpy(results, d_results_temp, result_size, cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        // Cleanup
        cudaFree(d_queries_temp);
        cudaFree(d_results_temp);
        cudaFree(d_distances_temp);
        cudaFree(d_leaf_indices_temp);
        cudaFree(d_query_indices_temp);
        cudaFree(d_leaf_starts_temp);
        cudaFree(d_leaf_counts_temp);
        throw std::runtime_error("Failed to copy results from GPU");
    }
    
    err = cudaMemcpy(distances, d_distances_temp, dist_size, cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        // Cleanup
        cudaFree(d_queries_temp);
        cudaFree(d_results_temp);
        cudaFree(d_distances_temp);
        cudaFree(d_leaf_indices_temp);
        cudaFree(d_query_indices_temp);
        cudaFree(d_leaf_starts_temp);
        cudaFree(d_leaf_counts_temp);
        throw std::runtime_error("Failed to copy distances from GPU");
    }
    
    // Free temporary buffers
    cudaFree(d_queries_temp);
    cudaFree(d_results_temp);
    cudaFree(d_distances_temp);
    cudaFree(d_leaf_indices_temp);
    cudaFree(d_query_indices_temp);
    cudaFree(d_leaf_starts_temp);
    cudaFree(d_leaf_counts_temp);
}

void Index::searchCPU(
    const float* query,
    int k,
    int ef_search,
    std::vector<int>& results,
    std::vector<float>& distances
) const {
    if (!cpu_index_) {
        throw std::runtime_error("Index not built");
    }
    cpu_index_->searchCPU(query, k, ef_search, results, distances);
}

void Index::save(const std::string& path) const {
    // TODO: Implement index serialization
    throw std::runtime_error("Index::save not yet implemented");
}

void Index::load(const std::string& path) {
    // TODO: Implement index deserialization
    throw std::runtime_error("Index::load not yet implemented");
}

int Index::getNumLeaves() const {
    if (!cpu_index_) {
        return 0;
    }
    return cpu_index_->getNumLeaves();
}

void Index::initializeGPU() const {
    if (gpu_initialized_) {
        return;
    }
    
    cudaError_t err = cudaStreamCreate(&stream_);
    if (err != cudaSuccess) {
        throw std::runtime_error("Failed to create CUDA stream");
    }
    
    gpu_initialized_ = true;
}

void Index::cleanupGPU() {
    if (stream_) {
        cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }
    gpu_initialized_ = false;
}

} // namespace gath_ann

