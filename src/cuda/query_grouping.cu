#include "cuda_kernels.h"
#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/sort.h>
#include <thrust/transform.h>
#include <thrust/functional.h>
#include <vector>

namespace gath_ann {

// Pair structure for sorting
struct QueryLeafPair {
    int query_idx;
    int leaf_idx;
    
    __host__ __device__
    bool operator<(const QueryLeafPair& other) const {
        if (leaf_idx != other.leaf_idx) {
            return leaf_idx < other.leaf_idx;
        }
        return query_idx < other.query_idx;
    }
};

// Kernel to create pairs
__global__ void create_pairs_kernel(
    int num_queries,
    const int* leaf_indices,
    QueryLeafPair* pairs
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_queries) {
        pairs[idx].query_idx = idx;
        pairs[idx].leaf_idx = leaf_indices[idx];
    }
}

// Group queries by leaf index
void groupQueriesByLeaf(
    int* d_leaf_indices,
    int num_queries,
    int* d_query_indices,
    int* d_leaf_starts,
    int* d_leaf_counts,
    int num_leaves,
    cudaStream_t stream
) {
    // Create pairs for sorting
    thrust::device_vector<QueryLeafPair> pairs(num_queries);
    
    // Initialize pairs using kernel
    const int threads_per_block = 256;
    const int blocks = (num_queries + threads_per_block - 1) / threads_per_block;
    create_pairs_kernel<<<blocks, threads_per_block, 0, stream>>>(
        num_queries,
        d_leaf_indices,
        thrust::raw_pointer_cast(pairs.data())
    );
    
    // Sort by leaf index
    thrust::sort(thrust::cuda::par.on(stream), pairs.begin(), pairs.end());
    
    // Extract reordered query indices and leaf indices
    thrust::device_vector<int> sorted_leaf_indices(num_queries);
    
    // Extract query indices and leaf indices using kernels
    // Simple kernel to extract query indices
    auto extract_query_idx = [] __device__ (const QueryLeafPair& pair) -> int {
        return pair.query_idx;
    };
    
    auto extract_leaf_idx = [] __device__ (const QueryLeafPair& pair) -> int {
        return pair.leaf_idx;
    };
    
    thrust::transform(
        thrust::cuda::par.on(stream),
        pairs.begin(),
        pairs.end(),
        thrust::device_pointer_cast(d_query_indices),
        extract_query_idx
    );
    
    thrust::transform(
        thrust::cuda::par.on(stream),
        pairs.begin(),
        pairs.end(),
        sorted_leaf_indices.begin(),
        extract_leaf_idx
    );
    
    // Update leaf_indices with sorted order
    cudaMemcpyAsync(d_leaf_indices, sorted_leaf_indices.data().get(), 
                   num_queries * sizeof(int), cudaMemcpyDeviceToDevice, stream);
    
    // Count queries per leaf (CPU implementation for simplicity)
    thrust::host_vector<int> h_leaf_indices = sorted_leaf_indices;
    
    std::vector<int> cpu_leaf_counts(num_leaves, 0);
    std::vector<int> cpu_leaf_starts(num_leaves, -1);
    
    int current_leaf = -1;
    for (int i = 0; i < num_queries; ++i) {
        int leaf = h_leaf_indices[i];
        if (leaf >= 0 && leaf < num_leaves) {
            if (leaf != current_leaf) {
                if (current_leaf >= 0) {
                    cpu_leaf_counts[current_leaf] = i - cpu_leaf_starts[current_leaf];
                }
                current_leaf = leaf;
                cpu_leaf_starts[leaf] = i;
            }
        }
    }
    if (current_leaf >= 0) {
        cpu_leaf_counts[current_leaf] = num_queries - cpu_leaf_starts[current_leaf];
    }
    
    // Copy back to device
    cudaMemcpyAsync(d_leaf_counts, cpu_leaf_counts.data(), 
                   num_leaves * sizeof(int), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(d_leaf_starts, cpu_leaf_starts.data(), 
                   num_leaves * sizeof(int), cudaMemcpyHostToDevice, stream);
}

} // namespace gath_ann
