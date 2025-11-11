#pragma once

#include <vector>
#include <memory>
#include <cstdint>
#include "../../include/index.hpp"
#include "../gpu/gpu_tree.hpp"

namespace gath_ann {

struct KMeansTreeNode {
    std::vector<float> center;           // Cluster center
    std::vector<int> vector_indices;     // Vector indices in this node (for leaves)
    std::vector<std::unique_ptr<KMeansTreeNode>> children;  // Child nodes
    int node_id;                         // Unique node identifier
    int level;                           // Depth level in tree
    bool is_leaf;                        // Whether this is a leaf node
    
    KMeansTreeNode(int id, int lvl) : node_id(id), level(lvl), is_leaf(false) {}
};

class KMeansTree {
public:
    KMeansTree(int dimension, const KMeansTreeParams& params);
    ~KMeansTree() = default;
    
    // Build tree from data
    void build(const float* data, int num_vectors, int dimension);
    
    // Get tree statistics
    int getNumLeaves() const { return num_leaves_; }
    int getNumNodes() const { return num_nodes_; }
    const KMeansTreeNode* getRoot() const { return root_.get(); }
    
    // Serialize for GPU transfer
    void serializeToGPU(GPUTreeStructure& gpu_tree) const;
    
    // Assign a query vector to a leaf node (for CPU search)
    int findLeaf(const float* query) const;
    
    // Get all vectors in a leaf
    const std::vector<int>& getLeafVectors(int leaf_id) const;
    
    // Get leaf node by ID
    const KMeansTreeNode* getLeafNode(int leaf_id) const;

private:
    int dimension_;
    KMeansTreeParams params_;
    std::unique_ptr<KMeansTreeNode> root_;
    int num_leaves_;
    int num_nodes_;
    std::vector<KMeansTreeNode*> leaf_nodes_;  // For fast leaf access
    
    // K-means clustering
    void kmeansClustering(
        const std::vector<int>& indices,
        const float* data,
        std::vector<std::vector<float>>& centers,
        std::vector<std::vector<int>>& clusters
    ) const;
    
    // K-means++ initialization
    void kmeansPlusPlusInit(
        const std::vector<int>& indices,
        const float* data,
        int k,
        std::vector<std::vector<float>>& centers
    ) const;
    
    // Build tree recursively
    void buildRecursive(
        KMeansTreeNode* node,
        const std::vector<int>& indices,
        const float* data,
        int level
    );
    
    // Compute distance
    float computeDistance(const float* a, const float* b, int dim) const;
    
    // Find closest center
    int findClosestCenter(const float* vector, const std::vector<std::vector<float>>& centers) const;
    
    // Serialize node recursively
    void serializeNodeRecursive(const KMeansTreeNode* node, GPUTreeStructure& gpu_tree, int& node_idx) const;
};

} // namespace gath_ann

