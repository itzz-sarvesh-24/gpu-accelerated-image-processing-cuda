# GPU-Accelerated Image Processing Pipeline with CUDA

## Objective
Implement and evaluate image-processing operations using NVIDIA CUDA, comparing a CPU implementation against a GPU implementation for correctness and execution time.

## Problem and motivation
Pixel-wise and neighborhood-based image-processing operations can be parallelized. A GPU can process many pixels concurrently, potentially reducing execution time for larger images. This project provides a compact demonstration of data-parallel programming and performance evaluation.

## Approach
1. Read a PPM image.
2. Convert pixels to grayscale and apply Sobel edge detection on the CPU.
3. Run a corresponding CUDA kernel for the same operation.
4. Compare CPU and GPU output for correctness.
5. Measure execution time and calculate speedup (CPU time divided by GPU time).

## Implementation
- C++ host code for input/output, CPU reference, memory allocation, launch and timing.
- CUDA kernel with one thread per pixel.
- PPM format keeps input/output dependencies minimal.

## Evaluation
Record the actual run environment (GPU model, CUDA version, image dimensions), CPU and GPU elapsed times, output comparison, and speedup. Results depend on hardware, image size, and timing methodology; no performance figures are asserted in this document.

## Limitations and future work
The starter uses a simple image format and basic Sobel operator. Future improvements include larger image datasets, additional filters, CUDA streams, shared-memory tiling, and more robust timing over repeated trials.
