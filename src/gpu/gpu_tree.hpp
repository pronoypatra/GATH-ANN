#pragma once

#include <vector>
#include <cstdint>

namespace gath_ann {

struct GPUTreeNode {
    int center_offset;      // Offset into centers array
    int num_children;       // Number of valid children
    int children_offset;    // Offset into children array
};

struct GPUTreeStructure {
    int num_nodes;
    int num_leaves;
    int dimension;
    int branching_factor;
    int max_depth;
    
    std::vector<GPUTreeNode> nodes;      // Node metadata
    std::vector<float> centers;          // All cluster centers (num_nodes * dimension)
    std::vector<int> children;           // Children indices (num_nodes * branching_factor)
    std::vector<uint8_t> is_leaf;        // Leaf flags (1 byte per node)
};

} // namespace gath_ann

