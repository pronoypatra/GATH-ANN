#include <iostream>
#include <vector>
#include <chrono>
#include <iomanip>
#include <cuda_runtime.h>
#include <gath_ann.hpp>

using namespace gath_ann;
using namespace std::chrono;

int main(int argc, char* argv[]) {
    if (argc < 4) {
        std::cerr << "Usage: " << argv[0] << " <dimension> <num_vectors> <num_queries> [k] [ef_search]" << std::endl;
        return 1;
    }
    
    int dimension = std::stoi(argv[1]);
    int num_vectors = std::stoi(argv[2]);
    int num_queries = std::stoi(argv[3]);
    int k = (argc > 4) ? std::stoi(argv[4]) : 10;
    int ef_search = (argc > 5) ? std::stoi(argv[5]) : 200;
    
    // Generate random data
    std::vector<float> vectors(num_vectors * dimension);
    std::vector<float> queries(num_queries * dimension);
    
    std::srand(42);
    for (size_t i = 0; i < vectors.size(); ++i) {
        vectors[i] = static_cast<float>(std::rand()) / RAND_MAX;
    }
    for (size_t i = 0; i < queries.size(); ++i) {
        queries[i] = static_cast<float>(std::rand()) / RAND_MAX;
    }
    
    // Build index
    std::cout << "Building index..." << std::endl;
    IndexParams params;
    params.tree_params.branching_factor = 32;
    params.tree_params.max_depth = 4;
    params.graph_params.M = 16;
    params.graph_params.ef_construction = 200;
    
    Index index(dimension, params);
    
    auto build_start = high_resolution_clock::now();
    index.build(vectors.data(), num_vectors, dimension);
    auto build_end = high_resolution_clock::now();
    auto build_time = duration_cast<milliseconds>(build_end - build_start).count();
    
    std::cout << "Index built in " << build_time << " ms" << std::endl;
    std::cout << "Number of leaves: " << index.getNumLeaves() << std::endl;
    
    // Search
    std::vector<int> results(num_queries * k);
    std::vector<float> distances(num_queries * k);
    
    std::cout << "\nSearching..." << std::endl;
    auto search_start = high_resolution_clock::now();
    index.search(queries.data(), num_queries, k, ef_search, results.data(), distances.data());
    auto search_end = high_resolution_clock::now();
    auto search_time = duration_cast<milliseconds>(search_end - search_start).count();
    
    double qps = (num_queries * 1000.0) / search_time;
    double avg_latency = static_cast<double>(search_time) / num_queries;
    
    std::cout << "\nResults:" << std::endl;
    std::cout << "  Search time: " << search_time << " ms" << std::endl;
    std::cout << "  Queries per second: " << std::fixed << std::setprecision(2) << qps << std::endl;
    std::cout << "  Average latency: " << std::fixed << std::setprecision(2) << avg_latency << " ms" << std::endl;
    
    return 0;
}

