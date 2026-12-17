#!/usr/bin/env bash
set -euo pipefail

# Apply dual RTX 4090 (SM89 / CUDA) patches onto a llama.cpp checkout and build CUDA binaries.
# Usage:
#   ./scripts/apply-and-build.sh /path/to/llama.cpp [/path/to/build-dir]
# Optional env vars:
#   CUDA_HOME=/usr/local/cuda-13.0
#   CUDA_ARCH=89
#   PATCH_FILE=<repo>/patches/rtx4090-sm89-full.patch
#   FA_QUANTS="q8_0-q8_0;f16-f16;f8_e4m3-f8_e4m3;bf16-bf16"
#   USE_CCACHE=1           # auto-disabled if ccache not found
#   USE_MOLD=1             # auto-disabled if mold not found
#   ENABLE_MTMD_VIDEO=1    # enables ffmpeg/ffprobe subprocess decoding (required for WebP)
#   ENABLE_OPENSSL=0       # set 1 (with libssl-dev installed) to enable remote https:// image URLs
#   JOBS=$(nproc)
#   TASKSET_CPUS=""        # e.g. "8-23" to keep builds on E-cores while serving on P-cores 0-7
#   TARGET=llama-server    # or "ggml-cuda" / "llama" / "mtmd" for fast incremental rebuilds

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_DIR="${1:?Usage: $0 /path/to/llama.cpp [build-dir]}"
BUILD_DIR="${2:-${LLAMA_DIR}/build-cuda}"
PATCH_FILE="${PATCH_FILE:-${REPO_ROOT}/patches/rtx4090-sm89-full.patch}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"
CUDA_ARCH="${CUDA_ARCH:-89}"
FA_QUANTS="${FA_QUANTS:-q8_0-q8_0;f16-f16;f8_e4m3-f8_e4m3;bf16-bf16}"
USE_CCACHE="${USE_CCACHE:-1}"
USE_MOLD="${USE_MOLD:-1}"
ENABLE_MTMD_VIDEO="${ENABLE_MTMD_VIDEO:-1}"
ENABLE_OPENSSL="${ENABLE_OPENSSL:-0}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 8)}"
TARGET="${TARGET:-llama-server}"
TASKSET_CPUS="${TASKSET_CPUS:-}"

NVCC="${CUDA_HOME}/bin/nvcc"
if [ ! -x "${NVCC}" ]; then
  if command -v nvcc >/dev/null 2>&1; then
    NVCC="$(command -v nvcc)"
  else
    echo "ERROR: nvcc not found at ${NVCC} or in PATH. Set CUDA_HOME." >&2
    exit 1
  fi
fi

run_cmd() {
  if [ -n "${TASKSET_CPUS}" ]; then
    taskset -c "${TASKSET_CPUS}" "$@"
  else
    "$@"
  fi
}

echo "[1/3] Checking patch cleanly against ${LLAMA_DIR}..."
(
  cd "${LLAMA_DIR}"
  if patch --dry-run -p1 --fuzz=0 -N < "${PATCH_FILE}" >/dev/null 2>&1; then
    patch -p1 --fuzz=0 -N < "${PATCH_FILE}"
    echo "      Patch applied cleanly (0-fuzz)."
  elif patch --dry-run -p1 --fuzz=0 -R < "${PATCH_FILE}" >/dev/null 2>&1; then
    echo "      Patch already applied; skipping."
  else
    echo "ERROR: Patch does not apply cleanly. Inspect conflicts with: patch --dry-run -p1 < ${PATCH_FILE}" >&2
    exit 1
  fi
)

echo "[2/3] Configuring CMake (CUDA SM${CUDA_ARCH}, nvcc=${NVCC})..."
if [ ! -f "${BUILD_DIR}/CMakeCache.txt" ]; then
  CMAKE_ARGS=(
    -S "${LLAMA_DIR}"
    -B "${BUILD_DIR}"
    -DCMAKE_BUILD_TYPE=Release
    -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}"
    -DCMAKE_CUDA_COMPILER="${NVCC}"
    -DBUILD_SHARED_LIBS=ON
    -DGGML_NATIVE=ON
    -DGGML_CPU_ALL_VARIANTS=OFF
    -DGGML_CUDA=ON
    -DGGML_CUDA_FA=ON
    -DGGML_CUDA_FA_ALL_QUANTS=OFF
    -DGGML_CUDA_FA_QUANTS="${FA_QUANTS}"
    -DGGML_CUDA_GRAPHS=ON
    -DGGML_LTO=OFF
    -DLLAMA_BUILD_SERVER=ON
    -DLLAMA_BUILD_TOOLS=ON
    -DLLAMA_BUILD_TESTS=OFF
    -DLLAMA_BUILD_EXAMPLES=OFF
  )

  if command -v ninja >/dev/null 2>&1; then
    CMAKE_ARGS+=(-G Ninja)
  fi
  if [ "${USE_CCACHE}" = "1" ] && command -v ccache >/dev/null 2>&1; then
    CMAKE_ARGS+=(
      -DCMAKE_C_COMPILER_LAUNCHER=ccache
      -DCMAKE_CXX_COMPILER_LAUNCHER=ccache
      -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache
      -DGGML_CCACHE=ON
    )
  fi
  if [ "${USE_MOLD}" = "1" ] && command -v mold >/dev/null 2>&1; then
    CMAKE_ARGS+=(-DCMAKE_SHARED_LINKER_FLAGS="-fuse-ld=mold")
  fi
  if [ "${ENABLE_MTMD_VIDEO}" = "1" ]; then
    CMAKE_ARGS+=(-DLLAMA_SUBPROCESS=ON -DMTMD_VIDEO=ON)
  else
    CMAKE_ARGS+=(-DMTMD_VIDEO=OFF)
  fi
  if [ "${ENABLE_OPENSSL}" = "1" ]; then
    CMAKE_ARGS+=(-DLLAMA_OPENSSL=ON)
  else
    CMAKE_ARGS+=(-DLLAMA_OPENSSL=OFF)
  fi

  run_cmd cmake "${CMAKE_ARGS[@]}"
else
  echo "      Existing CMakeCache.txt found; skipping configure."
fi

echo "[3/3] Building target '${TARGET}' (-j ${JOBS}${TASKSET_CPUS:+, taskset -c ${TASKSET_CPUS}})..."
run_cmd cmake --build "${BUILD_DIR}" --target "${TARGET}" -j "${JOBS}"

echo "Done! Binaries in: ${BUILD_DIR}/bin"
