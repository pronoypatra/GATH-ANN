#pragma once

#include "index.hpp"
#include <vector>
#include <memory>
#include <string>

// Forward declaration for CUDA stream (only include cuda_runtime.h in .cu files)
struct CUstream_st;
typedef CUstream_st* cudaStream_t;

namespace gath_ann {

class Index {
public:
    Index(int dimension, const IndexParams& params = IndexParams());
    ~Index();
    
    // Build index from vectors
    // data: [num_vectors * dimension] contiguous array
    void build(const float* data, int num_vectors, int dimension);
    
    // GPU batch search
    // queries: [num_queries * dimension] contiguous array
    // k: number of nearest neighbors to return
    // ef_search: search width (higher = better recall, slower)
    // results: [num_queries * k] output array of vector indices
    // distances: [num_queries * k] output array of distances
    void search(
        const float* queries,
        int num_queries,
        int k,
        int ef_search,
        int* results,
        float* distances
    ) const;
    
    // CPU search (for validation)
    void searchCPU(
        const float* query,
        int k,
        int ef_search,
        std::vector<int>& results,
        std::vector<float>& distances
    ) const;
    
    // Save/load index
    void save(const std::string& path) const;
    void load(const std::string& path);
    
    // Get statistics
    int getNumVectors() const { return num_vectors_; }
    int getDimension() const { return dimension_; }
    int getNumLeaves() const;

private:
    int dimension_;
    IndexParams params_;
    int num_vectors_;
    
    std::unique_ptr<class HybridIndex> cpu_index_;
    std::unique_ptr<class GPUIndex> gpu_index_;
    
    // GPU buffers
    mutable float* d_queries_;
    mutable int* d_leaf_indices_;
    mutable int* d_query_indices_;
    mutable int* d_leaf_starts_;
    mutable int* d_leaf_counts_;
    mutable int* d_results_;
    mutable float* d_distances_;
    
    mutable cudaStream_t stream_;
    mutable bool gpu_initialized_;
    
    void initializeGPU() const;
    void cleanupGPU();
};

} // namespace gath_ann

