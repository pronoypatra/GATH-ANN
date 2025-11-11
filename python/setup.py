from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup, Extension
import pybind11
import os

# Find CUDA
cuda_path = os.environ.get('CUDA_PATH', '/usr/local/cuda')
if not os.path.exists(cuda_path):
    # Try common CUDA paths
    for path in ['/usr/local/cuda-12.8', '/usr/local/cuda-12', '/usr/local/cuda']:
        if os.path.exists(path):
            cuda_path = path
            break

cuda_include = os.path.join(cuda_path, 'include')
cuda_lib = os.path.join(cuda_path, 'lib64')

ext_modules = [
    Pybind11Extension(
        "gath_ann",
        [
            "pybind11_wrapper.cpp",
            "../src/cpu/kmeans_tree.cpp",
            "../src/cpu/hnsw_graph.cpp",
            "../src/cpu/hybrid_index.cpp",
            "../src/cpu/index.cpp",
            "../src/gpu/gpu_index.cpp",
        ],
        include_dirs=[
            "../include",
            "../src",
            pybind11.get_cmake_dir() + "/../../../include",
            cuda_include,
        ],
        library_dirs=[cuda_lib] if os.path.exists(cuda_lib) else [],
        language='c++',
        cxx_std=17,
        extra_compile_args=['-O3'],
        extra_link_args=['-lcudart'],
    ),
]

setup(
    name="gath-ann",
    version="1.0.0",
    author="GATH-ANN Contributors",
    description="GPU-Accelerated Tree-Graph Hybrid for Approximate Nearest Neighbor Search",
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
    zip_safe=False,
    python_requires=">=3.6",
)

