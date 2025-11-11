#include "hnsw_graph.hpp"
#include <algorithm>
#include <random>
#include <cmath>
#include <limits>
#include <queue>
#include <unordered_set>
#include <cstring>
#include <stdexcept>

namespace gath_ann {

HNSWGraph::HNSWGraph(int dimension, const HNSWGraphParams& params)
    : dimension_(dimension), params_(params), entry_point_(-1), max_level_(0) {
    rng_.seed(std::random_device{}());
}

int HNSWGraph::getRandomLevel() {
    // Geometric distribution: P(level = l) = (1 - ml) * ml^l
    // where ml = 1 / log(2.0) ≈ 0.693
    const float ml = 1.0f / std::log(2.0f);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    
    float r = dist(rng_);
    int level = 0;
    while (r < ml && level < 15) {  // Cap at level 15
        level++;
        r = dist(rng_);
    }
    return level;
}

float HNSWGraph::computeDistance(const float* a, const float* b) const {
    float dist = 0.0f;
    for (int i = 0; i < dimension_; ++i) {
        float diff = a[i] - b[i];
        dist += diff * diff;
    }
    return dist;
}

std::vector<int> HNSWGraph::selectNeighbors(
    const float* query,
    const std::vector<int>& candidates,
    int M
) const {
    if (candidates.size() <= static_cast<size_t>(M)) {
        return candidates;
    }
    
    // Compute distances and sort
    std::vector<std::pair<float, int>> dist_pairs;
    for (int candidate : candidates) {
        float dist = computeDistance(query, nodes_[candidate].vector.data());
        dist_pairs.push_back({dist, candidate});
    }
    
    std::sort(dist_pairs.begin(), dist_pairs.end());
    
    // Select M closest
    std::vector<int> selected;
    for (size_t i = 0; i < static_cast<size_t>(M) && i < dist_pairs.size(); ++i) {
        selected.push_back(dist_pairs[i].second);
    }
    
    return selected;
}

int HNSWGraph::searchClosest(const float* query, int level, int ef_search) const {
    if (entry_point_ < 0 || nodes_.empty()) {
        return -1;
    }
    
    // Start from entry point
    int current = entry_point_;
    float current_dist = computeDistance(query, nodes_[current].vector.data());
    
    bool changed = true;
    while (changed) {
        changed = false;
        
        // Check neighbors at current level
        if (level < static_cast<int>(nodes_[current].neighbors.size())) {
            const auto& neighbors = nodes_[current].neighbors[level];
            
            for (int neighbor : neighbors) {
                float dist = computeDistance(query, nodes_[neighbor].vector.data());
                if (dist < current_dist) {
                    current = neighbor;
                    current_dist = dist;
                    changed = true;
                }
            }
        }
    }
    
    return current;
}

void HNSWGraph::build(const float* data, const std::vector<int>& vector_indices, int dimension) {
    if (dimension != dimension_) {
        throw std::runtime_error("Dimension mismatch in HNSW graph");
    }
    
    if (vector_indices.empty()) {
        return;
    }
    
    nodes_.clear();
    entry_point_ = -1;
    max_level_ = 0;
    
    int num_vectors = vector_indices.size();
    int max_elements = params_.max_elements > 0 ? params_.max_elements : num_vectors;
    
    // Reserve space
    nodes_.reserve(max_elements);
    
    // Insert first node
    HNSWNode first_node;
    first_node.id = 0;
    first_node.vector.resize(dimension_);
    int first_vec_idx = vector_indices[0];
    
    // Bounds check before memcpy
    if (first_vec_idx < 0) {
        throw std::runtime_error("Invalid vector index in HNSW graph build");
    }
    
    std::memcpy(first_node.vector.data(), &data[first_vec_idx * dimension_], dimension_ * sizeof(float));
    
    int first_level = getRandomLevel();
    first_node.neighbors.resize(first_level + 1);
    nodes_.push_back(first_node);
    entry_point_ = 0;
    max_level_ = first_level;
    
    // Insert remaining nodes
    for (int i = 1; i < num_vectors && i < max_elements; ++i) {
        int vec_idx = vector_indices[i];
        // Bounds check
        if (vec_idx < 0) {
            continue;  // Skip invalid indices
        }
        insertNode(i, &data[vec_idx * dimension_]);
    }
}

void HNSWGraph::insertNode(int node_id, const float* vector) {
    HNSWNode node;
    node.id = node_id;
    node.vector.resize(dimension_);
    std::memcpy(node.vector.data(), vector, dimension_ * sizeof(float));
    
    int node_level = getRandomLevel();
    node.neighbors.resize(node_level + 1);
    
        // Update max level
        if (node_level > max_level_) {
            max_level_ = node_level;
            // Update entry point if this is the highest level node
            if (entry_point_ >= 0 && entry_point_ < static_cast<int>(nodes_.size()) &&
                node_level > static_cast<int>(nodes_[entry_point_].neighbors.size()) - 1) {
                entry_point_ = node_id;
            }
        }
    
    // Search for insertion point starting from top level
    int current = entry_point_;
    int ef = params_.ef_construction;
    
    // Traverse from top to level of new node
    for (int level = max_level_; level > node_level; --level) {
        if (current >= 0 && current < static_cast<int>(nodes_.size())) {
            current = searchClosest(&node.vector[0], level, ef);
        } else {
            break;  // Safety check failed
        }
    }
    
    // Insert at each level from node_level down to 0
    for (int level = std::min(node_level, max_level_); level >= 0; --level) {
        // Search for candidates
        std::priority_queue<std::pair<float, int>> candidates;
        std::unordered_set<int> visited;
        
        // Start from current closest
        if (current >= 0 && current < static_cast<int>(nodes_.size())) {
            float dist = computeDistance(vector, nodes_[current].vector.data());
            candidates.push({-dist, current});  // Negative for max-heap
            visited.insert(current);
        }
        
        // Expand candidates
        while (!candidates.empty() && candidates.size() < static_cast<size_t>(ef)) {
            int candidate = candidates.top().second;
            candidates.pop();
            
            // Bounds check
            if (candidate < 0 || candidate >= static_cast<int>(nodes_.size())) {
                continue;
            }
            
            if (level < static_cast<int>(nodes_[candidate].neighbors.size())) {
                for (int neighbor : nodes_[candidate].neighbors[level]) {
                    // Bounds check for neighbor
                    if (neighbor < 0 || neighbor >= static_cast<int>(nodes_.size())) {
                        continue;
                    }
                    if (visited.find(neighbor) == visited.end()) {
                        visited.insert(neighbor);
                        float dist = computeDistance(vector, nodes_[neighbor].vector.data());
                        candidates.push({-dist, neighbor});
                    }
                }
            }
        }
        
        // Select M neighbors
        std::vector<int> candidate_list;
        while (!candidates.empty()) {
            candidate_list.push_back(candidates.top().second);
            candidates.pop();
        }
        std::reverse(candidate_list.begin(), candidate_list.end());
        
        std::vector<int> selected = selectNeighbors(vector, candidate_list, params_.M);
        node.neighbors[level] = selected;
        
        // Add bidirectional links
        for (int neighbor : selected) {
            // Bounds check
            if (neighbor < 0 || neighbor >= static_cast<int>(nodes_.size())) {
                continue;
            }
            if (level < static_cast<int>(nodes_[neighbor].neighbors.size())) {
                nodes_[neighbor].neighbors[level].push_back(node_id);
                
                // Limit connections to M
                if (nodes_[neighbor].neighbors[level].size() > static_cast<size_t>(params_.M)) {
                    // Select best M neighbors for this node
                    std::vector<int> updated = selectNeighbors(
                        nodes_[neighbor].vector.data(),
                        nodes_[neighbor].neighbors[level],
                        params_.M
                    );
                    nodes_[neighbor].neighbors[level] = updated;
                }
            }
        }
        
        // Update current for next level
        if (!selected.empty()) {
            current = selected[0];
        }
    }
    
    nodes_.push_back(node);
}

void HNSWGraph::search(const float* query, int k, int ef_search, std::vector<int>& results, std::vector<float>& distances) const {
    results.clear();
    distances.clear();
    
    if (nodes_.empty() || entry_point_ < 0) {
        return;
    }
    
    // Search from top level down
    int current = entry_point_;
    
    // Traverse top levels
    for (int level = max_level_; level > 0; --level) {
        current = searchClosest(query, level, ef_search);
    }
    
    // Search at level 0 with ef_search
    std::priority_queue<std::pair<float, int>> candidates;
    std::unordered_set<int> visited;
    
    float dist = computeDistance(query, nodes_[current].vector.data());
    candidates.push({-dist, current});
    visited.insert(current);
    
    // Expand candidates
    while (!candidates.empty()) {
        int candidate = candidates.top().second;
        float candidate_dist = -candidates.top().first;
        candidates.pop();
        
        // Check if we can add this to results
        if (results.size() < static_cast<size_t>(k) || candidate_dist < distances[0]) {
            // Add to results maintaining sorted order
            auto it = std::lower_bound(distances.begin(), distances.end(), candidate_dist);
            int pos = it - distances.begin();
            distances.insert(it, candidate_dist);
            results.insert(results.begin() + pos, candidate);
            
            // Keep only top k
            if (results.size() > static_cast<size_t>(k)) {
                results.pop_back();
                distances.pop_back();
            }
        }
        
        // Expand neighbors
        if (!nodes_[candidate].neighbors.empty()) {
            for (int neighbor : nodes_[candidate].neighbors[0]) {
                if (visited.find(neighbor) == visited.end()) {
                    visited.insert(neighbor);
                    float neighbor_dist = computeDistance(query, nodes_[neighbor].vector.data());
                    
                    if (results.size() < static_cast<size_t>(k) || neighbor_dist < distances[0]) {
                        candidates.push({-neighbor_dist, neighbor});
                    }
                }
            }
        }
        
        // Limit candidates to ef_search
        while (candidates.size() > static_cast<size_t>(ef_search)) {
            candidates.pop();
        }
    }
    
    // Return top k
    if (results.size() > static_cast<size_t>(k)) {
        results.resize(k);
        distances.resize(k);
    }
}

void HNSWGraph::serializeToGPU(GPUGraphStructure& gpu_graph, int leaf_id, const float* full_data) const {
    // Convert to CSR format
    int num_nodes = nodes_.size();
    
    // Count total edges
    int total_edges = 0;
    for (const auto& node : nodes_) {
        if (!node.neighbors.empty()) {
            total_edges += node.neighbors[0].size();  // Only level 0 for now
        }
    }
    
    // Allocate GPU structure
    gpu_graph.leaf_id = leaf_id;
    gpu_graph.num_nodes = num_nodes;
    gpu_graph.dimension = dimension_;
    gpu_graph.num_edges = total_edges;
    
    // Resize arrays
    gpu_graph.row_ptr.resize(num_nodes + 1);
    gpu_graph.col_idx.resize(total_edges);
    gpu_graph.vectors.resize(num_nodes * dimension_);
    
    // Build CSR
    int edge_idx = 0;
    gpu_graph.row_ptr[0] = 0;
    
    for (int i = 0; i < num_nodes; ++i) {
        // Copy vector
        std::memcpy(
            &gpu_graph.vectors[i * dimension_],
            nodes_[i].vector.data(),
            dimension_ * sizeof(float)
        );
        
        // Copy neighbors (level 0 only)
        if (!nodes_[i].neighbors.empty()) {
            for (int neighbor : nodes_[i].neighbors[0]) {
                gpu_graph.col_idx[edge_idx++] = neighbor;
            }
        }
        
        gpu_graph.row_ptr[i + 1] = edge_idx;
    }
}

} // namespace gath_ann

