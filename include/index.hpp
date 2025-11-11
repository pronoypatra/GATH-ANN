#pragma once

#include <vector>
#include <memory>
#include <cstdint>

namespace gath_ann {

struct KMeansTreeParams {
    int branching_factor = 32;      // Number of children per node
    int max_depth = 4;               // Maximum tree depth
    int iterations = 11;            // K-means iterations per node
    int centers_init = 1;           // Centers initialization method (0=random, 1=kmeans++)
    float cb_index = 0.2f;          // Cluster boundary index (priority search parameter)
};

struct HNSWGraphParams {
    int M = 16;                      // Number of bidirectional links
    int ef_construction = 200;       // Size of dynamic candidate list during construction
    int max_elements = 0;           // Maximum elements (0 = auto from partition size)
};

struct IndexParams {
    KMeansTreeParams tree_params;
    HNSWGraphParams graph_params;
    int num_threads = 0;             // Number of threads (0 = auto)
};

} // namespace gath_ann

