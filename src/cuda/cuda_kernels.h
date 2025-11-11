#pragma once

#include <cuda_runtime.h>

namespace gath_ann {

class GPUIndex;

// Tree traversal kernel launch
void launchTreeTraversal(
    const float* d_queries,
    int num_queries,
    int dimension,
    const GPUIndex& gpu_index,
    int* d_leaf_indices,
    cudaStream_t stream
);

// Query grouping
void groupQueriesByLeaf(
    int* d_leaf_indices,
    int num_queries,
    int* d_query_indices,
    int* d_leaf_starts,
    int* d_leaf_counts,
    int num_leaves,
    cudaStream_t stream
);

// Graph search kernel launch
void launchGraphSearch(
    const float* d_queries,
    const int* d_query_indices,
    int num_queries_for_leaf,
    int dimension,
    int leaf_id,
    const GPUIndex& gpu_index,
    int entry_point,
    int ef_search,
    int k,
    int* d_results,
    float* d_distances,
    cudaStream_t stream
);

} // namespace gath_ann

