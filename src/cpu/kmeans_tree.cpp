#include "kmeans_tree.hpp"
#include <algorithm>
#include <random>
#include <cmath>
#include <limits>
#include <cstring>
#include <thread>
#include <mutex>
#include <functional>

namespace gath_ann {

KMeansTree::KMeansTree(int dimension, const KMeansTreeParams& params)
    : dimension_(dimension), params_(params), num_leaves_(0), num_nodes_(0) {
}

void KMeansTree::build(const float* data, int num_vectors, int dimension) {
    if (dimension != dimension_) {
        throw std::runtime_error("Dimension mismatch");
    }
    
    num_leaves_ = 0;
    num_nodes_ = 0;
    leaf_nodes_.clear();
    
    // Initialize root with all vectors
    std::vector<int> all_indices(num_vectors);
    for (int i = 0; i < num_vectors; ++i) {
        all_indices[i] = i;
    }
    
    root_ = std::make_unique<KMeansTreeNode>(num_nodes_++, 0);
    buildRecursive(root_.get(), all_indices, data, 0);
}

void KMeansTree::buildRecursive(
    KMeansTreeNode* node,
    const std::vector<int>& indices,
    const float* data,
    int level
) {
    // Base case: if we've reached max depth or have fewer vectors than branching factor
    if (level >= params_.max_depth || indices.size() <= params_.branching_factor) {
        node->is_leaf = true;
        node->vector_indices = indices;
        node->center.resize(dimension_);
        
        // Compute centroid as center
        std::fill(node->center.begin(), node->center.end(), 0.0f);
        for (int idx : indices) {
            for (int d = 0; d < dimension_; ++d) {
                node->center[d] += data[idx * dimension_ + d];
            }
        }
        for (int d = 0; d < dimension_; ++d) {
            node->center[d] /= indices.size();
        }
        
        leaf_nodes_.push_back(node);
        num_leaves_++;
        return;
    }
    
    // Perform k-means clustering
    std::vector<std::vector<float>> centers;
    std::vector<std::vector<int>> clusters;
    kmeansClustering(indices, data, centers, clusters);
    
    // Store cluster centers
    node->center.resize(dimension_);
    for (int i = 0; i < params_.branching_factor; ++i) {
        node->children.push_back(std::make_unique<KMeansTreeNode>(num_nodes_++, level + 1));
        node->children[i]->center = centers[i];
        
        // Recursively build children
        if (!clusters[i].empty()) {
            buildRecursive(node->children[i].get(), clusters[i], data, level + 1);
        } else {
            // Empty cluster - make it a leaf
            node->children[i]->is_leaf = true;
            leaf_nodes_.push_back(node->children[i].get());
            num_leaves_++;
        }
    }
}

void KMeansTree::kmeansClustering(
    const std::vector<int>& indices,
    const float* data,
    std::vector<std::vector<float>>& centers,
    std::vector<std::vector<int>>& clusters
) const {
    int k = params_.branching_factor;
    int n = indices.size();
    
    centers.clear();
    centers.resize(k);
    for (int i = 0; i < k; ++i) {
        centers[i].resize(dimension_);
    }
    
    clusters.clear();
    clusters.resize(k);
    
    // Initialize centers
    if (params_.centers_init == 1) {
        kmeansPlusPlusInit(indices, data, k, centers);
    } else {
        // Random initialization
        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_int_distribution<> dis(0, n - 1);
        
        std::vector<bool> used(n, false);
        for (int i = 0; i < k; ++i) {
            int idx;
            do {
                idx = dis(gen);
            } while (used[idx] && i > 0);
            used[idx] = true;
            
            int vec_idx = indices[idx];
            for (int d = 0; d < dimension_; ++d) {
                centers[i][d] = data[vec_idx * dimension_ + d];
            }
        }
    }
    
    // K-means iterations
    for (int iter = 0; iter < params_.iterations; ++iter) {
        // Clear clusters
        for (int i = 0; i < k; ++i) {
            clusters[i].clear();
        }
        
        // Assign vectors to nearest center
        for (int idx : indices) {
            int closest = findClosestCenter(&data[idx * dimension_], centers);
            clusters[closest].push_back(idx);
        }
        
        // Update centers
        bool converged = true;
        for (int i = 0; i < k; ++i) {
            if (clusters[i].empty()) {
                // Reinitialize empty cluster
                std::random_device rd;
                std::mt19937 gen(rd());
                std::uniform_int_distribution<> dis(0, n - 1);
                int vec_idx = indices[dis(gen)];
                for (int d = 0; d < dimension_; ++d) {
                    centers[i][d] = data[vec_idx * dimension_ + d];
                }
                continue;
            }
            
            // Compute new center
            std::vector<float> new_center(dimension_, 0.0f);
            for (int vec_idx : clusters[i]) {
                for (int d = 0; d < dimension_; ++d) {
                    new_center[d] += data[vec_idx * dimension_ + d];
                }
            }
            
            for (int d = 0; d < dimension_; ++d) {
                new_center[d] /= clusters[i].size();
                if (std::abs(new_center[d] - centers[i][d]) > 1e-6f) {
                    converged = false;
                }
                centers[i][d] = new_center[d];
            }
        }
        
        if (converged && iter > 0) {
            break;
        }
    }
}

void KMeansTree::kmeansPlusPlusInit(
    const std::vector<int>& indices,
    const float* data,
    int k,
    std::vector<std::vector<float>>& centers
) const {
    int n = indices.size();
    
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<> first_dis(0, n - 1);
    
    // First center: random
    int first_idx = indices[first_dis(gen)];
    for (int d = 0; d < dimension_; ++d) {
        centers[0][d] = data[first_idx * dimension_ + d];
    }
    
    // Subsequent centers: probability proportional to distance^2
    std::vector<float> min_distances(n, std::numeric_limits<float>::max());
    
    for (int i = 1; i < k; ++i) {
        // Update minimum distances
        for (int j = 0; j < n; ++j) {
            float dist = computeDistance(
                &data[indices[j] * dimension_],
                centers[i - 1].data(),
                dimension_
            );
            min_distances[j] = std::min(min_distances[j], dist);
        }
        
        // Compute cumulative distribution
        std::vector<float> cumulative(n);
        cumulative[0] = min_distances[0] * min_distances[0];
        for (int j = 1; j < n; ++j) {
            cumulative[j] = cumulative[j - 1] + min_distances[j] * min_distances[j];
        }
        
        // Sample from distribution
        std::uniform_real_distribution<float> sample_dis(0.0f, cumulative[n - 1]);
        float sample = sample_dis(gen);
        
        int selected = 0;
        for (int j = 0; j < n; ++j) {
            if (cumulative[j] >= sample) {
                selected = j;
                break;
            }
        }
        
        int vec_idx = indices[selected];
        for (int d = 0; d < dimension_; ++d) {
            centers[i][d] = data[vec_idx * dimension_ + d];
        }
    }
}

int KMeansTree::findClosestCenter(const float* vector, const std::vector<std::vector<float>>& centers) const {
    int closest = 0;
    float min_dist = computeDistance(vector, centers[0].data(), dimension_);
    
    for (size_t i = 1; i < centers.size(); ++i) {
        float dist = computeDistance(vector, centers[i].data(), dimension_);
        if (dist < min_dist) {
            min_dist = dist;
            closest = i;
        }
    }
    
    return closest;
}

float KMeansTree::computeDistance(const float* a, const float* b, int dim) const {
    float dist = 0.0f;
    for (int i = 0; i < dim; ++i) {
        float diff = a[i] - b[i];
        dist += diff * diff;
    }
    return dist;
}

int KMeansTree::findLeaf(const float* query) const {
    const KMeansTreeNode* node = root_.get();
    
    while (!node->is_leaf) {
        int closest_child = 0;
        float min_dist = computeDistance(query, node->children[0]->center.data(), dimension_);
        
        for (size_t i = 1; i < node->children.size(); ++i) {
            float dist = computeDistance(query, node->children[i]->center.data(), dimension_);
            if (dist < min_dist) {
                min_dist = dist;
                closest_child = i;
            }
        }
        
        // Priority search: check other children if within cb_index threshold
        std::vector<std::pair<float, int>> candidates;
        for (size_t i = 0; i < node->children.size(); ++i) {
            float dist = computeDistance(query, node->children[i]->center.data(), dimension_);
            if (dist <= min_dist * (1.0f + params_.cb_index)) {
                candidates.push_back({dist, i});
            }
        }
        
        // Sort by distance and explore closest
        std::sort(candidates.begin(), candidates.end());
        
        // For now, just take the closest (can be extended for priority search)
        node = node->children[candidates[0].second].get();
    }
    
    // Find leaf node index
    for (size_t i = 0; i < leaf_nodes_.size(); ++i) {
        if (leaf_nodes_[i] == node) {
            return i;
        }
    }
    
    return 0;
}

const std::vector<int>& KMeansTree::getLeafVectors(int leaf_id) const {
    if (leaf_id < 0 || leaf_id >= static_cast<int>(leaf_nodes_.size())) {
        throw std::runtime_error("Invalid leaf ID");
    }
    return leaf_nodes_[leaf_id]->vector_indices;
}

const KMeansTreeNode* KMeansTree::getLeafNode(int leaf_id) const {
    if (leaf_id < 0 || leaf_id >= static_cast<int>(leaf_nodes_.size())) {
        throw std::runtime_error("Invalid leaf ID");
    }
    return leaf_nodes_[leaf_id];
}

void KMeansTree::serializeToGPU(GPUTreeStructure& gpu_tree) const {
    // Count nodes for allocation
    int total_nodes = 0;
    std::function<void(const KMeansTreeNode*)> countNodes = [&](const KMeansTreeNode* node) {
        total_nodes++;
        if (!node->is_leaf) {
            for (const auto& child : node->children) {
                countNodes(child.get());
            }
        }
    };
    countNodes(root_.get());
    
    // Allocate GPU structure
    gpu_tree.num_nodes = total_nodes;
    gpu_tree.num_leaves = num_leaves_;
    gpu_tree.dimension = dimension_;
    gpu_tree.branching_factor = params_.branching_factor;
    gpu_tree.max_depth = params_.max_depth;
    
    gpu_tree.nodes.resize(total_nodes);
    gpu_tree.centers.resize(total_nodes * dimension_);
    gpu_tree.children.resize(total_nodes * params_.branching_factor);
    gpu_tree.is_leaf.resize(total_nodes);
    
    // Serialize recursively
    int node_idx = 0;
    serializeNodeRecursive(root_.get(), gpu_tree, node_idx);
}

void KMeansTree::serializeNodeRecursive(
    const KMeansTreeNode* node,
    GPUTreeStructure& gpu_tree,
    int& node_idx
) const {
    int current_idx = node_idx++;
    
    // Store node data
    gpu_tree.nodes[current_idx].center_offset = current_idx * gpu_tree.dimension;
    gpu_tree.nodes[current_idx].num_children = node->is_leaf ? 0 : node->children.size();
    gpu_tree.nodes[current_idx].children_offset = current_idx * gpu_tree.branching_factor;
    gpu_tree.is_leaf[current_idx] = node->is_leaf ? 1 : 0;
    
    // Store center
    std::memcpy(
        &gpu_tree.centers[current_idx * gpu_tree.dimension],
        node->center.data(),
        gpu_tree.dimension * sizeof(float)
    );
    
    // Store children indices
    if (!node->is_leaf) {
        std::vector<int> child_indices;
        for (const auto& child : node->children) {
            int child_idx = node_idx;
            serializeNodeRecursive(child.get(), gpu_tree, node_idx);
            child_indices.push_back(child_idx);
        }
        
        // Pad with -1 for unused children
        for (int i = 0; i < gpu_tree.branching_factor; ++i) {
            int child_idx = (i < static_cast<int>(child_indices.size())) ? child_indices[i] : -1;
            gpu_tree.children[current_idx * gpu_tree.branching_factor + i] = child_idx;
        }
    } else {
        // Leaf node - mark all children as invalid
        for (int i = 0; i < gpu_tree.branching_factor; ++i) {
            gpu_tree.children[current_idx * gpu_tree.branching_factor + i] = -1;
        }
    }
}

} // namespace gath_ann

