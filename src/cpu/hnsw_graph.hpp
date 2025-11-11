#pragma once

#include <vector>
#include <memory>
#include <cstdint>
#include <unordered_map>
#include <random>
#include "../../include/index.hpp"
#include "../gpu/gpu_graph.hpp"

namespace gath_ann {

struct HNSWNode {
    std::vector<float> vector;                    // Vector data
    std::vector<std::vector<int>> neighbors;     // Neighbors at each level (level 0 is base)
    int id;                                       // Node ID within subgraph
};

class HNSWGraph {
public:
    HNSWGraph(int dimension, const HNSWGraphParams& params);
    ~HNSWGraph() = default;
    
    // Build graph from vectors assigned to this partition
    void build(const float* data, const std::vector<int>& vector_indices, int dimension);
    
    // Search for k nearest neighbors (CPU search for validation)
    void search(const float* query, int k, int ef_search, std::vector<int>& results, std::vector<float>& distances) const;
    
    // Get graph statistics
    int getNumNodes() const { return nodes_.size(); }
    int getMaxLevel() const { return max_level_; }
    
    // Serialize to GPU CSR format
    void serializeToGPU(GPUGraphStructure& gpu_graph, int leaf_id, const float* full_data) const;
    
    // Get node by index
    const HNSWNode& getNode(int idx) const { return nodes_[idx]; }

private:
    int dimension_;
    HNSWGraphParams params_;
    std::vector<HNSWNode> nodes_;
    int entry_point_;          // Entry point (highest level node)
    int max_level_;            // Maximum level in graph
    
    // Random number generator
    mutable std::mt19937 rng_;
    
    // Generate random level for new node (geometric distribution)
    int getRandomLevel();
    
    // Compute distance between two vectors
    float computeDistance(const float* a, const float* b) const;
    
    // Search for closest node at given level
    int searchClosest(const float* query, int level, int ef_search) const;
    
    // Select neighbors using HNSW algorithm (selecting M closest from candidates)
    std::vector<int> selectNeighbors(
        const float* query,
        const std::vector<int>& candidates,
        int M
    ) const;
    
    // Insert node into graph
    void insertNode(int node_id, const float* vector);
    
    // Update connections for existing node
    void updateConnections(int node_id, int level);
};

} // namespace gath_ann

