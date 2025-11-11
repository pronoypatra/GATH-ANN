#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <cuda_runtime.h>
#include <gath_ann.hpp>
#include <vector>
#include <cstring>

namespace py = pybind11;
using namespace gath_ann;

PYBIND11_MODULE(gath_ann, m) {
    m.doc() = "GATH-ANN: GPU-Accelerated Tree-Graph Hybrid for Approximate Nearest Neighbor Search";
    
    // Parameter structures
    py::class_<KMeansTreeParams>(m, "KMeansTreeParams")
        .def(py::init<>())
        .def_readwrite("branching_factor", &KMeansTreeParams::branching_factor)
        .def_readwrite("max_depth", &KMeansTreeParams::max_depth)
        .def_readwrite("iterations", &KMeansTreeParams::iterations)
        .def_readwrite("centers_init", &KMeansTreeParams::centers_init)
        .def_readwrite("cb_index", &KMeansTreeParams::cb_index);
    
    py::class_<HNSWGraphParams>(m, "HNSWGraphParams")
        .def(py::init<>())
        .def_readwrite("M", &HNSWGraphParams::M)
        .def_readwrite("ef_construction", &HNSWGraphParams::ef_construction)
        .def_readwrite("max_elements", &HNSWGraphParams::max_elements);
    
    py::class_<IndexParams>(m, "IndexParams")
        .def(py::init<>())
        .def_readwrite("tree_params", &IndexParams::tree_params)
        .def_readwrite("graph_params", &IndexParams::graph_params)
        .def_readwrite("num_threads", &IndexParams::num_threads);
    
    // Main Index class
    py::class_<Index>(m, "Index")
        .def(py::init<int, IndexParams>(), 
             py::arg("dimension"),
             py::arg("params") = IndexParams())
        .def("build", [](Index& index, py::array_t<float> data, int num_vectors, int dimension) {
            py::buffer_info buf_info = data.request();
            if (buf_info.ndim != 2 || buf_info.shape[0] != num_vectors || buf_info.shape[1] != dimension) {
                throw std::runtime_error("Invalid data shape");
            }
            float* ptr = static_cast<float*>(buf_info.ptr);
            index.build(ptr, num_vectors, dimension);
        }, py::arg("data"), py::arg("num_vectors"), py::arg("dimension"))
        .def("search", [](Index& index, py::array_t<float> queries, int num_queries, int k, int ef_search) {
            py::buffer_info query_buf = queries.request();
            if (query_buf.ndim != 2) {
                throw std::runtime_error("Queries must be 2D array");
            }
            
            int dimension = index.getDimension();
            if (query_buf.shape[1] != dimension) {
                throw std::runtime_error("Query dimension mismatch");
            }
            
            float* query_ptr = static_cast<float*>(query_buf.ptr);
            
            // Allocate result arrays
            std::vector<int> results(num_queries * k);
            std::vector<float> distances(num_queries * k);
            
            index.search(query_ptr, num_queries, k, ef_search, results.data(), distances.data());
            
            // Convert to numpy arrays
            py::array_t<int> result_array({num_queries, k});
            py::array_t<float> distance_array({num_queries, k});
            
            int* result_ptr = static_cast<int*>(result_array.request().ptr);
            float* dist_ptr = static_cast<float*>(distance_array.request().ptr);
            
            std::memcpy(result_ptr, results.data(), num_queries * k * sizeof(int));
            std::memcpy(dist_ptr, distances.data(), num_queries * k * sizeof(float));
            
            return std::make_pair(result_array, distance_array);
        }, py::arg("queries"), py::arg("num_queries"), py::arg("k"), py::arg("ef_search") = 200)
        .def("search_cpu", [](Index& index, py::array_t<float> query, int k, int ef_search) {
            py::buffer_info query_buf = query.request();
            if (query_buf.ndim != 1) {
                throw std::runtime_error("Query must be 1D array");
            }
            
            float* query_ptr = static_cast<float*>(query_buf.ptr);
            std::vector<int> results;
            std::vector<float> distances;
            
            index.searchCPU(query_ptr, k, ef_search, results, distances);
            
            py::array_t<int> result_array(results.size());
            py::array_t<float> distance_array(distances.size());
            
            int* result_ptr = static_cast<int*>(result_array.request().ptr);
            float* dist_ptr = static_cast<float*>(distance_array.request().ptr);
            
            std::memcpy(result_ptr, results.data(), results.size() * sizeof(int));
            std::memcpy(dist_ptr, distances.data(), distances.size() * sizeof(float));
            
            return std::make_pair(result_array, distance_array);
        }, py::arg("query"), py::arg("k"), py::arg("ef_search") = 200)
        .def("get_num_vectors", &Index::getNumVectors)
        .def("get_dimension", &Index::getDimension)
        .def("get_num_leaves", &Index::getNumLeaves);
}

