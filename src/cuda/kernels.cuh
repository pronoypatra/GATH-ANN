#pragma once

#include <cuda_runtime.h>
#include <cuda.h>

namespace gath_ann {

// Compute L2 distance between two vectors
__device__ inline float computeDistance(
    const float* a,
    const float* b,
    int dimension
) {
    float dist = 0.0f;
    for (int i = 0; i < dimension; ++i) {
        float diff = a[i] - b[i];
        dist += diff * diff;
    }
    return dist;
}

// Find closest child node
__device__ inline int findClosestChild(
    const float* query,
    const float* centers,
    int dimension,
    int branching_factor,
    int children_offset
) {
    int closest = 0;
    float min_dist = computeDistance(query, &centers[0], dimension);
    
    for (int i = 1; i < branching_factor; ++i) {
        float dist = computeDistance(query, &centers[i * dimension], dimension);
        if (dist < min_dist) {
            min_dist = dist;
            closest = i;
        }
    }
    
    return closest;
}

} // namespace gath_ann

