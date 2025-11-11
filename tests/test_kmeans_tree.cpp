#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include "../src/cpu/kmeans_tree.hpp"
#include <vector>
#include <random>
#include <cmath>

using namespace gath_ann;
using Catch::Approx;

TEST_CASE("K-Means Tree Construction", "[kmeans_tree]") {
    const int dimension = 128;
    const int num_vectors = 1000;
    
    KMeansTreeParams params;
    params.branching_factor = 16;
    params.max_depth = 3;
    params.iterations = 10;
    
    KMeansTree tree(dimension, params);
    
    // Generate random data
    std::vector<float> data(num_vectors * dimension);
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dis(0.0f, 1.0f);
    
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = dis(gen);
    }
    
    REQUIRE_NOTHROW(tree.build(data.data(), num_vectors, dimension));
    
    SECTION("Tree has correct structure") {
        REQUIRE(tree.getNumNodes() > 0);
        REQUIRE(tree.getNumLeaves() > 0);
        REQUIRE(tree.getRoot() != nullptr);
    }
    
    SECTION("All vectors assigned to leaves") {
        int total_vectors = 0;
        for (int i = 0; i < tree.getNumLeaves(); ++i) {
            const auto& vectors = tree.getLeafVectors(i);
            total_vectors += vectors.size();
        }
        REQUIRE(total_vectors == num_vectors);
    }
}

TEST_CASE("K-Means Tree Leaf Assignment", "[kmeans_tree]") {
    const int dimension = 64;
    const int num_vectors = 500;
    
    KMeansTreeParams params;
    params.branching_factor = 8;
    params.max_depth = 2;
    
    KMeansTree tree(dimension, params);
    
    // Generate clustered data
    std::vector<float> data(num_vectors * dimension);
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dis(0.0f, 1.0f);
    
    for (int i = 0; i < num_vectors; ++i) {
        for (int d = 0; d < dimension; ++d) {
            data[i * dimension + d] = dis(gen);
        }
    }
    
    tree.build(data.data(), num_vectors, dimension);
    
    SECTION("Queries find valid leaves") {
        std::vector<float> query(dimension);
        for (int d = 0; d < dimension; ++d) {
            query[d] = dis(gen);
        }
        
        int leaf_id = tree.findLeaf(query.data());
        REQUIRE(leaf_id >= 0);
        REQUIRE(leaf_id < tree.getNumLeaves());
        
        const auto& leaf_vectors = tree.getLeafVectors(leaf_id);
        REQUIRE(leaf_vectors.size() > 0);
    }
    
    SECTION("Multiple queries get assigned") {
        std::vector<float> queries(10 * dimension);
        for (int i = 0; i < 10; ++i) {
            for (int d = 0; d < dimension; ++d) {
                queries[i * dimension + d] = dis(gen);
            }
        }
        
        std::vector<int> leaf_ids(10);
        for (int i = 0; i < 10; ++i) {
            leaf_ids[i] = tree.findLeaf(&queries[i * dimension]);
            REQUIRE(leaf_ids[i] >= 0);
            REQUIRE(leaf_ids[i] < tree.getNumLeaves());
        }
    }
}

TEST_CASE("K-Means Tree Serialization", "[kmeans_tree]") {
    const int dimension = 32;
    const int num_vectors = 200;
    
    KMeansTreeParams params;
    params.branching_factor = 4;
    params.max_depth = 2;
    
    KMeansTree tree(dimension, params);
    
    std::vector<float> data(num_vectors * dimension);
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dis(0.0f, 1.0f);
    
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = dis(gen);
    }
    
    tree.build(data.data(), num_vectors, dimension);
    
    SECTION("Serialization produces valid structure") {
        GPUTreeStructure gpu_tree;
        REQUIRE_NOTHROW(tree.serializeToGPU(gpu_tree));
        
        REQUIRE(gpu_tree.num_nodes > 0);
        REQUIRE(gpu_tree.num_leaves > 0);
        REQUIRE(gpu_tree.dimension == dimension);
        REQUIRE(gpu_tree.branching_factor == params.branching_factor);
        REQUIRE(gpu_tree.max_depth == params.max_depth);
        REQUIRE(gpu_tree.nodes.size() == static_cast<size_t>(gpu_tree.num_nodes));
        REQUIRE(gpu_tree.centers.size() == static_cast<size_t>(gpu_tree.num_nodes * dimension));
        REQUIRE(gpu_tree.children.size() == static_cast<size_t>(gpu_tree.num_nodes * params.branching_factor));
    }
}

