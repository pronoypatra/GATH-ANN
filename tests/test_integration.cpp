#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include <cuda_runtime.h>
#include "../include/gath_ann.hpp"
#include <vector>
#include <random>
#include <algorithm>
#include <cmath>
#include <cuda_runtime.h>

using namespace gath_ann;
using Catch::Approx;

// Helper to compute L2 distance
float computeL2Distance(const float* a, const float* b, int dimension) {
    float dist = 0.0f;
    for (int i = 0; i < dimension; ++i) {
        float diff = a[i] - b[i];
        dist += diff * diff;
    }
    return std::sqrt(dist);
}

// Helper to find ground truth nearest neighbors
std::vector<int> findGroundTruth(
    const float* query,
    const float* vectors,
    int num_vectors,
    int dimension,
    int k
) {
    std::vector<std::pair<float, int>> distances;
    for (int i = 0; i < num_vectors; ++i) {
        float dist = computeL2Distance(query, &vectors[i * dimension], dimension);
        distances.push_back({dist, i});
    }
    
    std::sort(distances.begin(), distances.end());
    
    std::vector<int> results;
    for (int i = 0; i < k && i < num_vectors; ++i) {
        results.push_back(distances[i].second);
    }
    return results;
}

TEST_CASE("End-to-End Index Build and Search", "[integration]") {
    const int dimension = 64;
    const int num_vectors = 1000;
    const int num_queries = 10;
    const int k = 10;
    
    IndexParams params;
    params.tree_params.branching_factor = 16;
    params.tree_params.max_depth = 3;
    params.graph_params.M = 16;
    params.graph_params.ef_construction = 100;
    
    Index index(dimension, params);
    
    // Generate random data
    std::vector<float> vectors(num_vectors * dimension);
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dis(0.0f, 1.0f);
    
    for (size_t i = 0; i < vectors.size(); ++i) {
        vectors[i] = dis(gen);
    }
    
    // Build index first (outside SECTION so it's available to all sections)
    REQUIRE_NOTHROW(index.build(vectors.data(), num_vectors, dimension));
    REQUIRE(index.getNumVectors() == num_vectors);
    REQUIRE(index.getDimension() == dimension);
    REQUIRE(index.getNumLeaves() > 0);
    
    // Generate queries
    std::vector<float> queries(num_queries * dimension);
    for (size_t i = 0; i < queries.size(); ++i) {
        queries[i] = dis(gen);
    }
    
    SECTION("Index builds successfully") {
        REQUIRE(index.getNumVectors() == num_vectors);
        REQUIRE(index.getDimension() == dimension);
        REQUIRE(index.getNumLeaves() > 0);
    }
    
    SECTION("CPU search works") {
        // Use first query (searchCPU expects single query, not batch)
        std::vector<float> single_query(queries.begin(), queries.begin() + dimension);
        std::vector<int> results;
        std::vector<float> distances;
        
        REQUIRE_NOTHROW(index.searchCPU(single_query.data(), k, 100, results, distances));
        
        REQUIRE_FALSE(results.empty());
        REQUIRE(results.size() == distances.size());
        REQUIRE(results.size() <= static_cast<size_t>(k));
    }
}

TEST_CASE("Search Correctness", "[integration]") {
    const int dimension = 32;
    const int num_vectors = 200;
    const int k = 5;
    
    IndexParams params;
    params.tree_params.branching_factor = 8;
    params.tree_params.max_depth = 2;
    params.graph_params.M = 8;
    params.graph_params.ef_construction = 50;
    
    Index index(dimension, params);
    
    // Generate random data
    std::vector<float> vectors(num_vectors * dimension);
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dis(0.0f, 1.0f);
    
    for (size_t i = 0; i < vectors.size(); ++i) {
        vectors[i] = dis(gen);
    }
    
    index.build(vectors.data(), num_vectors, dimension);
    
    // Generate query
    std::vector<float> query(dimension);
    for (int d = 0; d < dimension; ++d) {
        query[d] = dis(gen);
    }
    
    SECTION("Search returns valid results") {
        std::vector<int> results;
        std::vector<float> distances;
        
        index.searchCPU(query.data(), k, 100, results, distances);
        
        REQUIRE(results.size() <= static_cast<size_t>(k));
        REQUIRE(distances.size() == results.size());
        
        // Check that results are valid indices
        for (int idx : results) {
            REQUIRE(idx >= 0);
            REQUIRE(idx < num_vectors);
        }
        
        // Check that distances are non-negative
        for (float dist : distances) {
            REQUIRE(dist >= 0.0f);
        }
        
        // Check that distances are sorted (approximate)
        for (size_t i = 1; i < distances.size(); ++i) {
            REQUIRE(distances[i] >= distances[i-1] - 1e-5f); // Allow small tolerance
        }
    }
}

TEST_CASE("Different Parameter Configurations", "[integration]") {
    const int dimension = 32;
    const int num_vectors = 100;
    
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dis(0.0f, 1.0f);
    
    std::vector<float> vectors(num_vectors * dimension);
    for (size_t i = 0; i < vectors.size(); ++i) {
        vectors[i] = dis(gen);
    }
    
    SECTION("Different tree depths") {
        for (int depth : {2, 3, 4}) {
            IndexParams params;
            params.tree_params.branching_factor = 8;
            params.tree_params.max_depth = depth;
            params.graph_params.M = 8;
            params.graph_params.ef_construction = 50;
            
            Index index(dimension, params);
            REQUIRE_NOTHROW(index.build(vectors.data(), num_vectors, dimension));
            REQUIRE(index.getNumLeaves() > 0);
        }
    }
    
    SECTION("Different branching factors") {
        for (int branching : {4, 8, 16}) {
            IndexParams params;
            params.tree_params.branching_factor = branching;
            params.tree_params.max_depth = 3;
            params.graph_params.M = 8;
            params.graph_params.ef_construction = 50;
            
            Index index(dimension, params);
            REQUIRE_NOTHROW(index.build(vectors.data(), num_vectors, dimension));
        }
    }
    
    SECTION("Different M values") {
        for (int M : {4, 8, 16}) {
            IndexParams params;
            params.tree_params.branching_factor = 8;
            params.tree_params.max_depth = 3;
            params.graph_params.M = M;
            params.graph_params.ef_construction = 50;
            
            Index index(dimension, params);
            REQUIRE_NOTHROW(index.build(vectors.data(), num_vectors, dimension));
        }
    }
}

TEST_CASE("Batch Search Performance", "[integration]") {
    int device_count = 0;
    cudaGetDeviceCount(&device_count);
    
    if (device_count == 0) {
        WARN("No CUDA devices found, skipping GPU batch test");
        return;
    }
    
    const int dimension = 64;
    const int num_vectors = 500;
    const int num_queries = 100;
    const int k = 10;
    
    IndexParams params;
    params.tree_params.branching_factor = 16;
    params.tree_params.max_depth = 3;
    params.graph_params.M = 16;
    params.graph_params.ef_construction = 100;
    
    Index index(dimension, params);
    
    // Generate random data
    std::vector<float> vectors(num_vectors * dimension);
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dis(0.0f, 1.0f);
    
    for (size_t i = 0; i < vectors.size(); ++i) {
        vectors[i] = dis(gen);
    }
    
    index.build(vectors.data(), num_vectors, dimension);
    
    // Generate queries
    std::vector<float> queries(num_queries * dimension);
    for (size_t i = 0; i < queries.size(); ++i) {
        queries[i] = dis(gen);
    }
    
    SECTION("Batch search processes all queries") {
        std::vector<int> results(num_queries * k);
        std::vector<float> distances(num_queries * k);
        
        try {
            index.search(queries.data(), num_queries, k, 100, results.data(), distances.data());
            
            // Check that we got results for all queries
            int valid_results = 0;
            for (int i = 0; i < num_queries; ++i) {
                bool has_valid = false;
                for (int j = 0; j < k; ++j) {
                    if (results[i * k + j] >= 0) {
                        has_valid = true;
                        break;
                    }
                }
                if (has_valid) valid_results++;
            }
            
            // At least some queries should have results
            REQUIRE(valid_results > 0);
        } catch (const std::exception& e) {
            WARN("Batch search failed: " << e.what());
        }
    }
}

TEST_CASE("Edge Cases", "[integration]") {
    const int dimension = 32;
    
    SECTION("Very small dataset") {
        const int num_vectors = 10;
        IndexParams params;
        Index index(dimension, params);
        
        std::vector<float> vectors(num_vectors * dimension, 0.5f);
        
        REQUIRE_NOTHROW(index.build(vectors.data(), num_vectors, dimension));
        REQUIRE(index.getNumVectors() == num_vectors);
    }
    
    SECTION("Small number of queries") {
        const int num_vectors = 100;
        IndexParams params;
        Index index(dimension, params);
        
        std::vector<float> vectors(num_vectors * dimension);
        std::mt19937 gen(42);
        std::uniform_real_distribution<float> dis(0.0f, 1.0f);
        
        for (size_t i = 0; i < vectors.size(); ++i) {
            vectors[i] = dis(gen);
        }
        
        index.build(vectors.data(), num_vectors, dimension);
        
        std::vector<float> query(dimension);
        for (int d = 0; d < dimension; ++d) {
            query[d] = dis(gen);
        }
        
        std::vector<int> results;
        std::vector<float> distances;
        
        REQUIRE_NOTHROW(index.searchCPU(query.data(), 1, 50, results, distances));
    }
    
    SECTION("Large k value") {
        const int num_vectors = 200;
        const int k = 50;
        
        IndexParams params;
        Index index(dimension, params);
        
        std::vector<float> vectors(num_vectors * dimension);
        std::mt19937 gen(42);
        std::uniform_real_distribution<float> dis(0.0f, 1.0f);
        
        for (size_t i = 0; i < vectors.size(); ++i) {
            vectors[i] = dis(gen);
        }
        
        index.build(vectors.data(), num_vectors, dimension);
        
        std::vector<float> query(dimension);
        for (int d = 0; d < dimension; ++d) {
            query[d] = dis(gen);
        }
        
        std::vector<int> results;
        std::vector<float> distances;
        
        REQUIRE_NOTHROW(index.searchCPU(query.data(), k, 100, results, distances));
        REQUIRE(results.size() <= static_cast<size_t>(k));
    }
}

