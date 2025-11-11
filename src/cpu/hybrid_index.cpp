#include "hybrid_index.hpp"
#include <algorithm>
#include <thread>
#include <mutex>
#include <atomic>
#include <cstring>

namespace gath_ann {

HybridIndex::HybridIndex(int dimension, const IndexParams& params)
    : dimension_(dimension), params_(params), num_vectors_(0), data_ptr_(nullptr) {
}

void HybridIndex::build(const float* data, int num_vectors, int dimension) {
    if (dimension != dimension_) {
        throw std::runtime_error("Dimension mismatch in HybridIndex::build");
    }
    
    num_vectors_ = num_vectors;
    data_ptr_ = data;
    
    // Step 1: Build k-means tree
    tree_ = std::make_unique<KMeansTree>(dimension_, params_.tree_params);
    tree_->build(data, num_vectors, dimension);
    
    // Step 2: Build HNSW graphs in parallel
    buildGraphsParallel(data, num_vectors);
}

void HybridIndex::buildGraphsParallel(const float* data, int num_vectors) {
    int num_leaves = tree_->getNumLeaves();
    graphs_.clear();
    graphs_.resize(num_leaves);
    
    // Determine number of threads
    // For large datasets, limit threads to avoid memory pressure
    int num_threads = params_.num_threads;
    if (num_threads <= 0) {
        int hardware_threads = std::thread::hardware_concurrency();
        if (hardware_threads == 0) {
            hardware_threads = 4;  // Default fallback
        }
        // Limit threads for large datasets to prevent memory corruption
        // Use fewer threads for very large datasets to reduce memory pressure
        // For very large datasets, use sequential building to avoid memory issues
        if (num_vectors > 1000000) {
            num_threads = 1;  // Sequential for 1M+ vectors
        } else if (num_vectors > 500000) {
            num_threads = std::min(hardware_threads, 2);  // Max 2 threads
        } else if (num_vectors > 100000) {
            num_threads = std::min(hardware_threads, 4);  // Max 4 threads
        } else {
            num_threads = hardware_threads;
        }
    }
    
    // Build graphs in parallel
    std::vector<std::thread> threads;
    threads.reserve(num_threads);  // Reserve to avoid reallocation
    std::mutex graph_mutex;
    std::atomic<int> next_leaf(0);
    std::atomic<int> error_flag(0);
    
    auto build_worker = [&]() {
        try {
            while (error_flag.load() == 0) {
                int leaf_id = next_leaf.fetch_add(1);
                if (leaf_id >= num_leaves) {
                    break;
                }
                
                // Validate leaf_id before accessing
                if (leaf_id < 0 || leaf_id >= num_leaves) {
                    error_flag.store(1);
                    break;
                }
                
                // Get vectors for this leaf
                const std::vector<int>& vector_indices = tree_->getLeafVectors(leaf_id);
                
                if (!vector_indices.empty()) {
                    // Create and build graph
                    auto graph = std::make_unique<HNSWGraph>(dimension_, params_.graph_params);
                    graph->build(data, vector_indices, dimension_);
                    
                    // Store graph (thread-safe)
                    {
                        std::lock_guard<std::mutex> lock(graph_mutex);
                        if (leaf_id >= 0 && leaf_id < static_cast<int>(graphs_.size())) {
                            graphs_[leaf_id] = std::move(graph);
                        } else {
                            error_flag.store(1);
                            break;
                        }
                    }
                }
            }
        } catch (const std::exception& e) {
            error_flag.store(1);
        } catch (...) {
            error_flag.store(1);
        }
    };
    
    // Launch threads
    for (int i = 0; i < num_threads; ++i) {
        threads.emplace_back(build_worker);
    }
    
    // Wait for all threads
    for (auto& t : threads) {
        t.join();
    }
    
    // Check for errors
    if (error_flag.load() != 0) {
        throw std::runtime_error("Error during parallel graph construction");
    }
}

void HybridIndex::searchCPU(const float* query, int k, int ef_search, std::vector<int>& results, std::vector<float>& distances) const {
    results.clear();
    distances.clear();
    
    // Step 1: Find target leaf using tree
    int leaf_id = tree_->findLeaf(query);
    
    // Step 2: Search in corresponding HNSW graph
    if (leaf_id >= 0 && leaf_id < static_cast<int>(graphs_.size()) && graphs_[leaf_id]) {
        std::vector<int> local_results;
        std::vector<float> local_distances;
        graphs_[leaf_id]->search(query, k, ef_search, local_results, local_distances);
        
        // Get global vector indices from leaf
        const std::vector<int>& leaf_vectors = tree_->getLeafVectors(leaf_id);
        
        // Convert local indices to global indices
        for (size_t i = 0; i < local_results.size(); ++i) {
            int local_idx = local_results[i];
            if (local_idx >= 0 && local_idx < static_cast<int>(leaf_vectors.size())) {
                results.push_back(leaf_vectors[local_idx]);
                distances.push_back(local_distances[i]);
            }
        }
    }
}

void HybridIndex::serializeToGPU(GPUTreeStructure& gpu_tree, GPUPackedGraphs& gpu_graphs) const {
    // Serialize tree
    tree_->serializeToGPU(gpu_tree);
    
    // Serialize all graphs
    int num_leaves = tree_->getNumLeaves();
    gpu_graphs.num_subgraphs = num_leaves;
    gpu_graphs.dimension = dimension_;
    
    // First pass: collect all graph structures
    std::vector<GPUGraphStructure> temp_graphs(num_leaves);
    size_t total_row_ptr_size = 0;
    size_t total_col_idx_size = 0;
    size_t total_vector_size = 0;
    
    for (int i = 0; i < num_leaves; ++i) {
        if (graphs_[i]) {
            graphs_[i]->serializeToGPU(temp_graphs[i], i, data_ptr_);
            
            total_row_ptr_size += temp_graphs[i].row_ptr.size();
            total_col_idx_size += temp_graphs[i].col_idx.size();
            total_vector_size += temp_graphs[i].vectors.size();
        } else {
            // Empty graph
            temp_graphs[i].leaf_id = i;
            temp_graphs[i].num_nodes = 0;
            temp_graphs[i].dimension = dimension_;
            temp_graphs[i].num_edges = 0;
        }
    }
    
    // Allocate packed arrays
    gpu_graphs.row_ptrs.resize(total_row_ptr_size);
    gpu_graphs.col_idxs.resize(total_col_idx_size);
    gpu_graphs.vectors.resize(total_vector_size);
    gpu_graphs.subgraph_offsets.resize(num_leaves);
    gpu_graphs.row_ptr_offsets.resize(num_leaves);
    gpu_graphs.vector_offsets.resize(num_leaves);
    
    // Second pass: pack all graphs
    size_t row_ptr_offset = 0;
    size_t col_idx_offset = 0;
    size_t vector_offset = 0;
    
    for (int i = 0; i < num_leaves; ++i) {
        gpu_graphs.subgraph_offsets[i] = col_idx_offset;
        gpu_graphs.row_ptr_offsets[i] = row_ptr_offset;
        gpu_graphs.vector_offsets[i] = vector_offset;
        
        if (temp_graphs[i].num_nodes > 0) {
            // Copy row pointers
            std::memcpy(
                &gpu_graphs.row_ptrs[row_ptr_offset],
                temp_graphs[i].row_ptr.data(),
                temp_graphs[i].row_ptr.size() * sizeof(int)
            );
            
            // Copy column indices
            std::memcpy(
                &gpu_graphs.col_idxs[col_idx_offset],
                temp_graphs[i].col_idx.data(),
                temp_graphs[i].col_idx.size() * sizeof(int)
            );
            
            // Copy vectors
            std::memcpy(
                &gpu_graphs.vectors[vector_offset],
                temp_graphs[i].vectors.data(),
                temp_graphs[i].vectors.size() * sizeof(float)
            );
            
            row_ptr_offset += temp_graphs[i].row_ptr.size();
            col_idx_offset += temp_graphs[i].col_idx.size();
            vector_offset += temp_graphs[i].vectors.size();
        } else {
            // Empty graph - add single row pointer entry
            gpu_graphs.row_ptrs[row_ptr_offset] = 0;
            row_ptr_offset++;
        }
    }
}

} // namespace gath_ann

