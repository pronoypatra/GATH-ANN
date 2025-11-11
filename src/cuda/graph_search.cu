#include "kernels.cuh"
#include "cuda_kernels.h"
#include "../gpu/gpu_index.hpp"
#include "../gpu/gpu_graph.hpp"
#include <cuda_runtime.h>

namespace gath_ann {

// Simple priority queue for top-k results (using shared memory when possible)
template<int MAX_K>
struct TopKQueue {
    int count;
    float distances[MAX_K];
    int indices[MAX_K];
    
    __device__ void init() {
        count = 0;
    }
    
    __device__ void insert(float dist, int idx) {
        if (count < MAX_K) {
            // Insert in sorted order
            int pos = count;
            while (pos > 0 && distances[pos - 1] > dist) {
                distances[pos] = distances[pos - 1];
                indices[pos] = indices[pos - 1];
                pos--;
            }
            distances[pos] = dist;
            indices[pos] = idx;
            count++;
        } else if (dist < distances[count - 1]) {
            // Replace worst element
            int pos = count - 1;
            while (pos > 0 && distances[pos - 1] > dist) {
                distances[pos] = distances[pos - 1];
                indices[pos] = indices[pos - 1];
                pos--;
            }
            distances[pos] = dist;
            indices[pos] = idx;
        }
    }
    
    __device__ float getWorstDistance() const {
        return (count < MAX_K) ? 1e10f : distances[count - 1];
    }
};

// HNSW search kernel for a single subgraph
// Each thread processes one query
template<int MAX_K>
__global__ void hnsw_search_kernel(
    const float* queries,              // [num_queries * dimension]
    const int* query_indices,           // Reordered query indices
    int num_queries_for_leaf,           // Number of queries for this leaf
    int dimension,
    int leaf_id,
    const int* row_ptrs,                // CSR row pointers for this subgraph
    const int* col_idxs,                // CSR column indices
    const float* vectors,                // All vectors in subgraph
    size_t vector_offset,                // Offset for this subgraph's vectors
    int entry_point,                    // Entry point for this subgraph
    int ef_search,
    int k,
    int* results,                       // Output: [num_queries * k]
    float* distances                    // Output: [num_queries * k]
) {
    int query_local_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (query_local_idx >= num_queries_for_leaf) {
        return;
    }
    
    int query_global_idx = query_indices[query_local_idx];
    const float* query = &queries[query_global_idx * dimension];
    
    // Initialize priority queue
    TopKQueue<MAX_K> candidates;
    TopKQueue<MAX_K> results_queue;
    candidates.init();
    results_queue.init();
    
    // Start from entry point
    if (entry_point >= 0) {
        const float* entry_vector = &vectors[vector_offset + entry_point * dimension];
        float dist = computeDistance(query, entry_vector, dimension);
        candidates.insert(dist, entry_point);
        results_queue.insert(dist, entry_point);
    }
    
    // Greedy search
    __shared__ bool visited_shared[1024];  // Shared memory for visited flags
    bool* visited = visited_shared;
    
    // Initialize visited array (shared memory)
    if (threadIdx.x < 1024) {
        visited[threadIdx.x] = false;
    }
    __syncthreads();
    
    // Use global visited array for larger graphs (simplified - would use dynamic allocation in production)
    // For now, assume we use a simple approach
    
    int visited_size = row_ptrs[1] - row_ptrs[0];  // Approximate size
    if (entry_point >= 0) {
        visited[entry_point % 1024] = true;
    }
    
    // Expand candidates
    for (int iter = 0; iter < ef_search && candidates.count > 0; ++iter) {
        // Get closest candidate
        int candidate = candidates.indices[0];
        float candidate_dist = candidates.distances[0];
        
        // Remove from candidates (simple removal)
        for (int i = 0; i < candidates.count - 1; ++i) {
            candidates.distances[i] = candidates.distances[i + 1];
            candidates.indices[i] = candidates.indices[i + 1];
        }
        candidates.count--;
        
        // Add to results if better
        results_queue.insert(candidate_dist, candidate);
        
        // Expand neighbors
        int row_start = row_ptrs[candidate];
        int row_end = row_ptrs[candidate + 1];
        
        for (int i = row_start; i < row_end; ++i) {
            int neighbor = col_idxs[i];
            int visited_idx = neighbor % 1024;
            
            if (!visited[visited_idx]) {
                visited[visited_idx] = true;
                
                const float* neighbor_vector = &vectors[vector_offset + neighbor * dimension];
                float neighbor_dist = computeDistance(query, neighbor_vector, dimension);
                
                // Add to candidates if promising
                float worst_candidate = candidates.getWorstDistance();
                if (candidates.count < ef_search || neighbor_dist < worst_candidate) {
                    candidates.insert(neighbor_dist, neighbor);
                }
                
                // Add to results if in top-k
                float worst_result = results_queue.getWorstDistance();
                if (results_queue.count < k || neighbor_dist < worst_result) {
                    results_queue.insert(neighbor_dist, neighbor);
                }
            }
        }
    }
    
    // Write results
    int result_offset = query_global_idx * k;
    for (int i = 0; i < k && i < results_queue.count; ++i) {
        results[result_offset + i] = results_queue.indices[i];
        distances[result_offset + i] = results_queue.distances[i];
    }
    // Fill remaining with -1
    for (int i = results_queue.count; i < k; ++i) {
        results[result_offset + i] = -1;
        distances[result_offset + i] = 1e10f;
    }
}

// Launch function for graph search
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
) {
    const int threads_per_block = 256;
    const int blocks = (num_queries_for_leaf + threads_per_block - 1) / threads_per_block;
    
    // Get offsets for this leaf
    size_t vector_offset = 0;
    size_t row_ptr_offset = 0;
    size_t col_idx_offset = 0;
    
    // TODO: Get actual offsets from GPU index
    // For now, simplified
    
    // Launch appropriate kernel based on k
    if (k <= 10) {
        hnsw_search_kernel<10><<<blocks, threads_per_block, 0, stream>>>(
            d_queries,
            d_query_indices,
            num_queries_for_leaf,
            dimension,
            leaf_id,
            gpu_index.getGraphRowPtrs() + row_ptr_offset,
            gpu_index.getGraphColIdxs() + col_idx_offset,
            gpu_index.getGraphVectors() + vector_offset,
            vector_offset,
            entry_point,
            ef_search,
            k,
            d_results,
            d_distances
        );
    } else if (k <= 100) {
        hnsw_search_kernel<100><<<blocks, threads_per_block, 0, stream>>>(
            d_queries,
            d_query_indices,
            num_queries_for_leaf,
            dimension,
            leaf_id,
            gpu_index.getGraphRowPtrs() + row_ptr_offset,
            gpu_index.getGraphColIdxs() + col_idx_offset,
            gpu_index.getGraphVectors() + vector_offset,
            vector_offset,
            entry_point,
            ef_search,
            k,
            d_results,
            d_distances
        );
    } else {
        // Fallback for larger k (would need dynamic allocation)
        // For now, use k=100 template
        hnsw_search_kernel<100><<<blocks, threads_per_block, 0, stream>>>(
            d_queries,
            d_query_indices,
            num_queries_for_leaf,
            dimension,
            leaf_id,
            gpu_index.getGraphRowPtrs() + row_ptr_offset,
            gpu_index.getGraphColIdxs() + col_idx_offset,
            gpu_index.getGraphVectors() + vector_offset,
            vector_offset,
            entry_point,
            ef_search,
            k,
            d_results,
            d_distances
        );
    }
}

} // namespace gath_ann

