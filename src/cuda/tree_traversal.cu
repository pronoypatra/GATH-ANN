#include "kernels.cuh"
#include "cuda_kernels.h"
#include "../gpu/gpu_tree.hpp"
#include "../gpu/gpu_index.hpp"
#include <cuda_runtime.h>

namespace gath_ann {

// CUDA kernel for parallel tree traversal
// Each thread handles one query
__global__ void tree_traversal_kernel(
    const float* queries,           // [num_queries * dimension]
    int num_queries,
    int dimension,
    const GPUTreeNode* tree_nodes,
    const float* tree_centers,
    const int* tree_children,
    const uint8_t* tree_is_leaf,
    int branching_factor,
    int* leaf_indices               // Output: [num_queries]
) {
    int query_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (query_idx >= num_queries) {
        return;
    }
    
    const float* query = &queries[query_idx * dimension];
    int node_idx = 0;  // Start at root
    
    // Traverse tree until leaf
    while (true) {
        // Check if current node is leaf
        if (tree_is_leaf[node_idx]) {
            break;
        }
        
        const GPUTreeNode& node = tree_nodes[node_idx];
        
        // Get center for this node
        const float* center = &tree_centers[node.center_offset];
        
        // Find closest child
        int closest_child = 0;
        float min_dist = computeDistance(query, center, dimension);
        
        // Check all children (coalesced access)
        int children_start = node.children_offset;
        for (int i = 0; i < branching_factor; ++i) {
            int child_idx = tree_children[children_start + i];
            if (child_idx < 0) {
                break;  // No more valid children
            }
            
            const GPUTreeNode& child = tree_nodes[child_idx];
            const float* child_center = &tree_centers[child.center_offset];
            float dist = computeDistance(query, child_center, dimension);
            
            if (dist < min_dist) {
                min_dist = dist;
                closest_child = i;
            }
        }
        
        // Move to closest child
        int child_idx = tree_children[children_start + closest_child];
        if (child_idx < 0) {
            // Invalid child, this shouldn't happen, but break to be safe
            break;
        }
        node_idx = child_idx;
    }
    
    // Store leaf index (for now, just store node index - will need mapping)
    leaf_indices[query_idx] = node_idx;
}

// Launch function
void launchTreeTraversal(
    const float* d_queries,
    int num_queries,
    int dimension,
    const GPUIndex& gpu_index,
    int* d_leaf_indices,
    cudaStream_t stream
) {
    const int threads_per_block = 256;
    const int blocks = (num_queries + threads_per_block - 1) / threads_per_block;
    
    tree_traversal_kernel<<<blocks, threads_per_block, 0, stream>>>(
        d_queries,
        num_queries,
        dimension,
        gpu_index.getTreeNodes(),
        gpu_index.getTreeCenters(),
        gpu_index.getTreeChildren(),
        gpu_index.getTreeIsLeaf(),
        gpu_index.getBranchingFactor(),
        d_leaf_indices
    );
}

} // namespace gath_ann

