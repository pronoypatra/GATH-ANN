#!/bin/bash
# ==========================================================
#  GATH-ANN Setup Script
# ==========================================================

set -e  # Exit immediately on error

echo "=========================================="
echo " GATH-ANN Setup Script "
echo "=========================================="

# ----------------------------------------------------------
# 1. CUDA Environment Setup
# ----------------------------------------------------------
echo "[1/6] Checking for CUDA installation..."

if command -v nvcc &> /dev/null; then
    echo "CUDA detected via PATH:"
    nvcc --version | head -n 1
else
    echo "CUDA not found in PATH — searching common locations..."
    CUDA_CANDIDATES=(
        /usr/local/cuda-12.9
        /usr/local/cuda-12.8
        /usr/local/cuda-12
        /usr/local/cuda
        /opt/cuda
    )

    CUDA_FOUND=0
    for path in "${CUDA_CANDIDATES[@]}"; do
        if [ -x "$path/bin/nvcc" ]; then
            export CUDA_HOME="$path"
            export PATH="$CUDA_HOME/bin:$PATH"
            export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$LD_LIBRARY_PATH"
            export CUDACXX="$CUDA_HOME/bin/nvcc"
            echo "Found CUDA at: $CUDA_HOME"
            CUDA_FOUND=1
            break
        fi
    done

    if [ $CUDA_FOUND -eq 0 ]; then
        echo "Warning: CUDA not found!"
        echo "Falling back to default path: /usr/local/cuda-12"
        export CUDA_HOME="/usr/local/cuda-12"
        export PATH="$CUDA_HOME/bin:$PATH"
        export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$LD_LIBRARY_PATH"
        export CUDACXX="$CUDA_HOME/bin/nvcc"
    fi
fi

# Show CUDA info
echo "Using CUDA from: $CUDA_HOME"
nvcc --version | head -n 1 || echo "Warning: nvcc unavailable in PATH."

# ----------------------------------------------------------
# 2. Python Environment Setup
# ----------------------------------------------------------
echo ""
echo "[2/6] Checking Python installation..."
if ! command -v python3.10 &> /dev/null; then
    echo "Error: Python 3.10 not found."
    echo "Please install it or adjust PYTHON_BIN variable."
    exit 1
fi

PYTHON_BIN=python3.10
$PYTHON_BIN --version

# ----------------------------------------------------------
# 3. Virtual Environment
# ----------------------------------------------------------
echo ""
echo "[3/6] Creating virtual environment..."
if [ ! -d "venv" ]; then
    $PYTHON_BIN -m venv venv
    echo "Virtual environment created!"
else
    echo "Virtual environment already exists — skipping creation."
fi

# Activate
source venv/bin/activate
echo "Activated virtual environment."

# ----------------------------------------------------------
# 4. Python Dependencies
# ----------------------------------------------------------
echo ""
echo "[4/6] Installing Python dependencies..."
pip install --upgrade pip setuptools wheel
pip install numpy pybind11

# ----------------------------------------------------------
# 5. CMake Configuration & Build
# ----------------------------------------------------------
echo ""
echo "[5/6] Configuring and building project..."
mkdir -p build && cd build

cmake .. -DCMAKE_BUILD_TYPE=Release \
         -DCMAKE_CUDA_COMPILER="$CUDACXX" \
         -DBUILD_PYTHON_BINDINGS=ON \
         -DBUILD_TESTS=ON \
         -DBUILD_BENCHMARKS=ON

make -j"$(nproc)"

# ----------------------------------------------------------
# 6. Final Instructions
# ----------------------------------------------------------
echo ""
echo "=========================================="
echo "✅ Build complete!"
echo "=========================================="
echo ""
echo "To activate the virtual environment:"
echo "  source venv/bin/activate"
echo ""
echo "To install Python package:"
echo "  cd python && pip install -e ."
echo ""
echo "To run tests:"
echo "  cd build && ctest"
echo ""
