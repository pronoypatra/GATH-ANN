#pragma once

#include "gpu_tree.hpp"
#include "gpu_graph.hpp"
#include <cuda_runtime.h>
#include <memory>

namespace gath_ann {

class GPUIndex {
public:
    GPUIndex();
    ~GPUIndex();
    
    // Transfer index from CPU to GPU
    void transferFromCPU(const GPUTreeStructure& tree, const GPUPackedGraphs& graphs);
    
    // Get device pointers
    const GPUTreeNode* getTreeNodes() const { return d_tree_nodes_; }
    const float* getTreeCenters() const { return d_tree_centers_; }
    const int* getTreeChildren() const { return d_tree_children_; }
    const uint8_t* getTreeIsLeaf() const { return d_tree_is_leaf_; }
    
    const int* getGraphRowPtrs() const { return d_graph_row_ptrs_; }
    const int* getGraphColIdxs() const { return d_graph_col_idxs_; }
    const float* getGraphVectors() const { return d_graph_vectors_; }
    const size_t* getSubgraphOffsets() const { return d_subgraph_offsets_; }
    const size_t* getRowPtrOffsets() const { return d_row_ptr_offsets_; }
    const size_t* getVectorOffsets() const { return d_vector_offsets_; }
    
    // Get metadata
    int getNumTreeNodes() const { return num_tree_nodes_; }
    int getNumLeaves() const { return num_leaves_; }
    int getDimension() const { return dimension_; }
    int getBranchingFactor() const { return branching_factor_; }
    int getNumSubgraphs() const { return num_subgraphs_; }
    
    // Check if initialized
    bool isInitialized() const { return initialized_; }

private:
    // Tree data on GPU
    GPUTreeNode* d_tree_nodes_;
    float* d_tree_centers_;
    int* d_tree_children_;
    uint8_t* d_tree_is_leaf_;
    
    // Graph data on GPU
    int* d_graph_row_ptrs_;
    int* d_graph_col_idxs_;
    float* d_graph_vectors_;
    size_t* d_subgraph_offsets_;
    size_t* d_row_ptr_offsets_;
    size_t* d_vector_offsets_;
    
    // Metadata
    int num_tree_nodes_;
    int num_leaves_;
    int dimension_;
    int branching_factor_;
    int num_subgraphs_;
    
    bool initialized_;
    
    // Helper to free GPU memory
    void freeGPU();
};

} // namespace gath_ann

