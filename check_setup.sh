#!/bin/bash
# Check setup prerequisites

echo "=========================================="
echo "GATH-ANN Setup Check"
echo "=========================================="

ERRORS=0

# Check Python 3.10
echo -n "Checking Python 3.10... "
if command -v python3.10 &> /dev/null; then
    echo "✓ $(python3.10 --version)"
else
    echo "✗ Not found"
    ERRORS=$((ERRORS + 1))
fi

# Check CUDA
echo -n "Checking CUDA... "
if command -v nvcc &> /dev/null; then
    CUDA_VERSION=$(nvcc --version | grep "release" | sed 's/.*release \([0-9]\+\.[0-9]\+\).*/\1/')
    echo "✓ CUDA $CUDA_VERSION (nvcc found)"
else
    echo "⚠ nvcc not in PATH"
    if [ -n "$CUDA_PATH" ]; then
        echo "  CUDA_PATH is set to: $CUDA_PATH"
        if [ -f "$CUDA_PATH/bin/nvcc" ]; then
            echo "  ✓ nvcc found at $CUDA_PATH/bin/nvcc"
        else
            echo "  ✗ nvcc not found at $CUDA_PATH/bin/nvcc"
            ERRORS=$((ERRORS + 1))
        fi
    else
        echo "  Try setting CUDA_PATH environment variable"
        echo "  Common locations: /usr/local/cuda-12.8, /usr/local/cuda"
    fi
fi

# Check CMake
echo -n "Checking CMake... "
if command -v cmake &> /dev/null; then
    CMAKE_VERSION=$(cmake --version | head -n 1 | awk '{print $3}')
    echo "✓ $CMAKE_VERSION"
else
    echo "✗ Not found"
    ERRORS=$((ERRORS + 1))
fi

# Check C++ compiler
echo -n "Checking C++ compiler... "
if command -v g++ &> /dev/null; then
    GXX_VERSION=$(g++ --version | head -n 1)
    echo "✓ $GXX_VERSION"
elif command -v clang++ &> /dev/null; then
    CLANG_VERSION=$(clang++ --version | head -n 1)
    echo "✓ $CLANG_VERSION"
else
    echo "✗ Not found"
    ERRORS=$((ERRORS + 1))
fi

# Check GPU
echo -n "Checking GPU... "
if command -v nvidia-smi &> /dev/null; then
    GPU_INFO=$(nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader | head -n 1)
    echo "✓ $GPU_INFO"
else
    echo "⚠ nvidia-smi not found"
fi

echo ""
if [ $ERRORS -eq 0 ]; then
    echo "✓ All prerequisites met!"
    echo ""
    echo "You can now run: ./setup.sh"
else
    echo "✗ Found $ERRORS issue(s). Please fix them before proceeding."
    exit 1
fi

