#pragma once

#include "kmeans_tree.hpp"
#include "hnsw_graph.hpp"
#include "../gpu/gpu_tree.hpp"
#include "../gpu/gpu_graph.hpp"
#include "../../include/index.hpp"
#include <vector>
#include <memory>
#include <thread>
#include <mutex>

namespace gath_ann {

class HybridIndex {
public:
    HybridIndex(int dimension, const IndexParams& params);
    ~HybridIndex() = default;
    
    // Build hybrid index from data
    void build(const float* data, int num_vectors, int dimension);
    
    // CPU search (for validation)
    void searchCPU(const float* query, int k, int ef_search, std::vector<int>& results, std::vector<float>& distances) const;
    
    // Serialize for GPU transfer
    void serializeToGPU(GPUTreeStructure& gpu_tree, GPUPackedGraphs& gpu_graphs) const;
    
    // Get statistics
    int getNumLeaves() const { return tree_->getNumLeaves(); }
    int getNumVectors() const { return num_vectors_; }
    int getDimension() const { return dimension_; }
    
    // Get tree and graphs
    const KMeansTree* getTree() const { return tree_.get(); }
    const std::vector<std::unique_ptr<HNSWGraph>>& getGraphs() const { return graphs_; }

private:
    int dimension_;
    IndexParams params_;
    int num_vectors_;
    const float* data_ptr_;  // Pointer to original data (for serialization)
    
    std::unique_ptr<KMeansTree> tree_;
    std::vector<std::unique_ptr<HNSWGraph>> graphs_;  // One graph per leaf
    
    // Build graphs in parallel
    void buildGraphsParallel(const float* data, int num_vectors);
};

} // namespace gath_ann

