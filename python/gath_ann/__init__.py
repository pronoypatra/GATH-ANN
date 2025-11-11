"""
GATH-ANN: GPU-Accelerated Tree-Graph Hybrid for Approximate Nearest Neighbor Search
"""

try:
    from .gath_ann import Index, IndexParams, KMeansTreeParams, HNSWGraphParams
    __all__ = ['Index', 'IndexParams', 'KMeansTreeParams', 'HNSWGraphParams']
except ImportError:
    # If the extension module is not built, provide a fallback
    __all__ = []

__version__ = "1.0.0"

