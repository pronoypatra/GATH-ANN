#pragma once

#include <vector>
#include <cstdint>
#include <cstddef>

namespace gath_ann {

// Compressed Sparse Row (CSR) format for GPU graph representation
struct GPUGraphStructure {
    int leaf_id;                      // Leaf node ID this graph belongs to
    int num_nodes;                    // Number of nodes in this subgraph
    int dimension;                    // Vector dimension
    int num_edges;                    // Number of edges (undirected, so count both directions)
    
    // CSR format
    std::vector<int> row_ptr;         // Row pointers (num_nodes + 1)
    std::vector<int> col_idx;         // Column indices (num_edges)
    
    // Node data
    std::vector<float> vectors;       // All vectors (num_nodes * dimension)
    
    // Offset in packed buffer (set during GPU transfer)
    size_t buffer_offset;
};

// Packed graph structure for all subgraphs
struct GPUPackedGraphs {
    int num_subgraphs;
    int dimension;
    
    // Packed arrays (all subgraphs concatenated)
    std::vector<int> row_ptrs;        // All row pointers concatenated
    std::vector<int> col_idxs;        // All column indices concatenated
    std::vector<float> vectors;       // All vectors concatenated
    
    // Offsets for each subgraph
    std::vector<size_t> subgraph_offsets;      // Starting offset for each subgraph
    std::vector<size_t> row_ptr_offsets;       // Row pointer offset for each subgraph
    std::vector<size_t> vector_offsets;        // Vector offset for each subgraph
};

} // namespace gath_ann

