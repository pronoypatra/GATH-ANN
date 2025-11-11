#include "gpu_index.hpp"
#include <cstring>
#include <stdexcept>

namespace gath_ann {

GPUIndex::GPUIndex()
    : d_tree_nodes_(nullptr),
      d_tree_centers_(nullptr),
      d_tree_children_(nullptr),
      d_tree_is_leaf_(nullptr),
      d_graph_row_ptrs_(nullptr),
      d_graph_col_idxs_(nullptr),
      d_graph_vectors_(nullptr),
      d_subgraph_offsets_(nullptr),
      d_row_ptr_offsets_(nullptr),
      d_vector_offsets_(nullptr),
      num_tree_nodes_(0),
      num_leaves_(0),
      dimension_(0),
      branching_factor_(0),
      num_subgraphs_(0),
      initialized_(false) {
}

GPUIndex::~GPUIndex() {
    freeGPU();
}

void GPUIndex::freeGPU() {
    if (d_tree_nodes_) {
        cudaFree(d_tree_nodes_);
        d_tree_nodes_ = nullptr;
    }
    if (d_tree_centers_) {
        cudaFree(d_tree_centers_);
        d_tree_centers_ = nullptr;
    }
    if (d_tree_children_) {
        cudaFree(d_tree_children_);
        d_tree_children_ = nullptr;
    }
    if (d_tree_is_leaf_) {
        cudaFree(d_tree_is_leaf_);
        d_tree_is_leaf_ = nullptr;
    }
    if (d_graph_row_ptrs_) {
        cudaFree(d_graph_row_ptrs_);
        d_graph_row_ptrs_ = nullptr;
    }
    if (d_graph_col_idxs_) {
        cudaFree(d_graph_col_idxs_);
        d_graph_col_idxs_ = nullptr;
    }
    if (d_graph_vectors_) {
        cudaFree(d_graph_vectors_);
        d_graph_vectors_ = nullptr;
    }
    if (d_subgraph_offsets_) {
        cudaFree(d_subgraph_offsets_);
        d_subgraph_offsets_ = nullptr;
    }
    if (d_row_ptr_offsets_) {
        cudaFree(d_row_ptr_offsets_);
        d_row_ptr_offsets_ = nullptr;
    }
    if (d_vector_offsets_) {
        cudaFree(d_vector_offsets_);
        d_vector_offsets_ = nullptr;
    }
    
    initialized_ = false;
}

void GPUIndex::transferFromCPU(const GPUTreeStructure& tree, const GPUPackedGraphs& graphs) {
    // Free existing GPU memory
    freeGPU();
    
    // Store metadata
    num_tree_nodes_ = tree.num_nodes;
    num_leaves_ = tree.num_leaves;
    dimension_ = tree.dimension;
    branching_factor_ = tree.branching_factor;
    num_subgraphs_ = graphs.num_subgraphs;
    
    // Allocate and transfer tree data
    cudaError_t err;
    
    // Tree nodes
    err = cudaMalloc(&d_tree_nodes_, tree.nodes.size() * sizeof(GPUTreeNode));
    if (err != cudaSuccess) {
        throw std::runtime_error("Failed to allocate GPU memory for tree nodes");
    }
    err = cudaMemcpy(d_tree_nodes_, tree.nodes.data(), tree.nodes.size() * sizeof(GPUTreeNode), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        cudaFree(d_tree_nodes_);
        throw std::runtime_error("Failed to copy tree nodes to GPU");
    }
    
    // Tree centers
    err = cudaMalloc(&d_tree_centers_, tree.centers.size() * sizeof(float));
    if (err != cudaSuccess) {
        freeGPU();
        throw std::runtime_error("Failed to allocate GPU memory for tree centers");
    }
    err = cudaMemcpy(d_tree_centers_, tree.centers.data(), tree.centers.size() * sizeof(float), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        freeGPU();
        throw std::runtime_error("Failed to copy tree centers to GPU");
    }
    
    // Tree children
    err = cudaMalloc(&d_tree_children_, tree.children.size() * sizeof(int));
    if (err != cudaSuccess) {
        freeGPU();
        throw std::runtime_error("Failed to allocate GPU memory for tree children");
    }
    err = cudaMemcpy(d_tree_children_, tree.children.data(), tree.children.size() * sizeof(int), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        freeGPU();
        throw std::runtime_error("Failed to copy tree children to GPU");
    }
    
    // Tree is_leaf flags
    err = cudaMalloc(&d_tree_is_leaf_, tree.is_leaf.size() * sizeof(uint8_t));
    if (err != cudaSuccess) {
        freeGPU();
        throw std::runtime_error("Failed to allocate GPU memory for tree is_leaf flags");
    }
    err = cudaMemcpy(d_tree_is_leaf_, tree.is_leaf.data(), tree.is_leaf.size() * sizeof(uint8_t), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        freeGPU();
        throw std::runtime_error("Failed to copy tree is_leaf flags to GPU");
    }
    
    // Allocate and transfer graph data
    // Graph row pointers
    err = cudaMalloc(&d_graph_row_ptrs_, graphs.row_ptrs.size() * sizeof(int));
    if (err != cudaSuccess) {
        freeGPU();
        throw std::runtime_error("Failed to allocate GPU memory for graph row pointers");
    }
    err = cudaMemcpy(d_graph_row_ptrs_, graphs.row_ptrs.data(), graphs.row_ptrs.size() * sizeof(int), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        freeGPU();
        throw std::runtime_error("Failed to copy graph row pointers to GPU");
    }
    
    // Graph column indices
    err = cudaMalloc(&d_graph_col_idxs_, graphs.col_idxs.size() * sizeof(int));
    if (err != cudaSuccess) {
        freeGPU();
        throw std::runtime_error("Failed to allocate GPU memory for graph column indices");
    }
    err = cudaMemcpy(d_graph_col_idxs_, graphs.col_idxs.data(), graphs.col_idxs.size() * sizeof(int), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        freeGPU();
        throw std::runtime_error("Failed to copy graph column indices to GPU");
    }
    
    // Graph vectors
    err = cudaMalloc(&d_graph_vectors_, graphs.vectors.size() * sizeof(float));
    if (err != cudaSuccess) {
        freeGPU();
        throw std::runtime_error("Failed to allocate GPU memory for graph vectors");
    }
    err = cudaMemcpy(d_graph_vectors_, graphs.vectors.data(), graphs.vectors.size() * sizeof(float), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        freeGPU();
        throw std::runtime_error("Failed to copy graph vectors to GPU");
    }
    
    // Subgraph offsets
    err = cudaMalloc(&d_subgraph_offsets_, graphs.subgraph_offsets.size() * sizeof(size_t));
    if (err != cudaSuccess) {
        freeGPU();
        throw std::runtime_error("Failed to allocate GPU memory for subgraph offsets");
    }
    err = cudaMemcpy(d_subgraph_offsets_, graphs.subgraph_offsets.data(), graphs.subgraph_offsets.size() * sizeof(size_t), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        freeGPU();
        throw std::runtime_error("Failed to copy subgraph offsets to GPU");
    }
    
    // Row pointer offsets
    err = cudaMalloc(&d_row_ptr_offsets_, graphs.row_ptr_offsets.size() * sizeof(size_t));
    if (err != cudaSuccess) {
        freeGPU();
        throw std::runtime_error("Failed to allocate GPU memory for row pointer offsets");
    }
    err = cudaMemcpy(d_row_ptr_offsets_, graphs.row_ptr_offsets.data(), graphs.row_ptr_offsets.size() * sizeof(size_t), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        freeGPU();
        throw std::runtime_error("Failed to copy row pointer offsets to GPU");
    }
    
    // Vector offsets
    err = cudaMalloc(&d_vector_offsets_, graphs.vector_offsets.size() * sizeof(size_t));
    if (err != cudaSuccess) {
        freeGPU();
        throw std::runtime_error("Failed to allocate GPU memory for vector offsets");
    }
    err = cudaMemcpy(d_vector_offsets_, graphs.vector_offsets.data(), graphs.vector_offsets.size() * sizeof(size_t), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        freeGPU();
        throw std::runtime_error("Failed to copy vector offsets to GPU");
    }
    
    initialized_ = true;
}

} // namespace gath_ann

