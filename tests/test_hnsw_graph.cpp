#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include "../src/cpu/hnsw_graph.hpp"
#include <vector>
#include <random>
#include <algorithm>
#include <cmath>

using namespace gath_ann;
using Catch::Approx;

TEST_CASE("HNSW Graph Construction", "[hnsw_graph]") {
    const int dimension = 128;
    const int num_vectors = 500;
    
    HNSWGraphParams params;
    params.M = 16;
    params.ef_construction = 100;
    
    HNSWGraph graph(dimension, params);
    
    // Generate random data
    std::vector<float> data(num_vectors * dimension);
    std::vector<int> indices(num_vectors);
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dis(0.0f, 1.0f);
    
    for (int i = 0; i < num_vectors; ++i) {
        indices[i] = i;
        for (int d = 0; d < dimension; ++d) {
            data[i * dimension + d] = dis(gen);
        }
    }
    
    REQUIRE_NOTHROW(graph.build(data.data(), indices, dimension));
    
    SECTION("Graph has correct structure") {
        REQUIRE(graph.getNumNodes() > 0);
        REQUIRE(graph.getNumNodes() <= num_vectors);
        REQUIRE(graph.getMaxLevel() >= 0);
    }
}

TEST_CASE("HNSW Graph Search", "[hnsw_graph]") {
    const int dimension = 64;
    const int num_vectors = 200;
    
    HNSWGraphParams params;
    params.M = 8;
    params.ef_construction = 50;
    
    HNSWGraph graph(dimension, params);
    
    // Generate random data
    std::vector<float> data(num_vectors * dimension);
    std::vector<int> indices(num_vectors);
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dis(0.0f, 1.0f);
    
    for (int i = 0; i < num_vectors; ++i) {
        indices[i] = i;
        for (int d = 0; d < dimension; ++d) {
            data[i * dimension + d] = dis(gen);
        }
    }
    
    graph.build(data.data(), indices, dimension);
    
    SECTION("Search returns results") {
        std::vector<float> query(dimension);
        for (int d = 0; d < dimension; ++d) {
            query[d] = dis(gen);
        }
        
        const int k = 10;
        const int ef_search = 50;
        std::vector<int> results;
        std::vector<float> distances;
        
        REQUIRE_NOTHROW(graph.search(query.data(), k, ef_search, results, distances));
        
        REQUIRE(results.size() <= static_cast<size_t>(k));
        REQUIRE(distances.size() == results.size());
        
        // Distances should be non-negative
        for (float dist : distances) {
            REQUIRE(dist >= 0.0f);
        }
        
        // Results should be valid indices
        for (int idx : results) {
            REQUIRE(idx >= 0);
            REQUIRE(idx < graph.getNumNodes());
        }
    }
    
    SECTION("Search with different k values") {
        std::vector<float> query(dimension);
        for (int d = 0; d < dimension; ++d) {
            query[d] = dis(gen);
        }
        
        for (int k : {1, 5, 10, 20}) {
            std::vector<int> results;
            std::vector<float> distances;
            
            graph.search(query.data(), k, 50, results, distances);
            
            REQUIRE(results.size() <= static_cast<size_t>(k));
            REQUIRE(distances.size() == results.size());
        }
    }
}

TEST_CASE("HNSW Graph Serialization", "[hnsw_graph]") {
    const int dimension = 32;
    const int num_vectors = 100;
    
    HNSWGraphParams params;
    params.M = 8;
    params.ef_construction = 50;
    
    HNSWGraph graph(dimension, params);
    
    std::vector<float> data(num_vectors * dimension);
    std::vector<int> indices(num_vectors);
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dis(0.0f, 1.0f);
    
    for (int i = 0; i < num_vectors; ++i) {
        indices[i] = i;
        for (int d = 0; d < dimension; ++d) {
            data[i * dimension + d] = dis(gen);
        }
    }
    
    graph.build(data.data(), indices, dimension);
    
    SECTION("Serialization produces valid CSR structure") {
        GPUGraphStructure gpu_graph;
        const int leaf_id = 0;
        
        REQUIRE_NOTHROW(graph.serializeToGPU(gpu_graph, leaf_id, data.data()));
        
        REQUIRE(gpu_graph.leaf_id == leaf_id);
        REQUIRE(gpu_graph.num_nodes == graph.getNumNodes());
        REQUIRE(gpu_graph.dimension == dimension);
        REQUIRE(gpu_graph.row_ptr.size() == static_cast<size_t>(gpu_graph.num_nodes + 1));
        REQUIRE(gpu_graph.vectors.size() == static_cast<size_t>(gpu_graph.num_nodes * dimension));
        
        // Check CSR validity
        REQUIRE(gpu_graph.row_ptr[0] == 0);
        REQUIRE(gpu_graph.row_ptr[gpu_graph.num_nodes] == gpu_graph.num_edges);
        
        for (size_t i = 0; i < gpu_graph.row_ptr.size() - 1; ++i) {
            REQUIRE(gpu_graph.row_ptr[i] <= gpu_graph.row_ptr[i + 1]);
        }
    }
}

TEST_CASE("HNSW Graph Empty Input", "[hnsw_graph]") {
    const int dimension = 64;
    HNSWGraphParams params;
    HNSWGraph graph(dimension, params);
    
    std::vector<int> empty_indices;
    std::vector<float> empty_data;
    
    SECTION("Building with empty data") {
        REQUIRE_NOTHROW(graph.build(empty_data.data(), empty_indices, dimension));
        REQUIRE(graph.getNumNodes() == 0);
    }
    
    SECTION("Search on empty graph") {
        graph.build(empty_data.data(), empty_indices, dimension);
        
        std::vector<float> query(dimension, 0.5f);
        std::vector<int> results;
        std::vector<float> distances;
        
        graph.search(query.data(), 10, 50, results, distances);
        REQUIRE(results.empty());
        REQUIRE(distances.empty());
    }
}

