# GPU-Accelerated Image Processing Pipeline with CUDA

A CUDA capstone starter project that compares CPU and GPU image-processing implementations (grayscale + Sobel edge detection) on PPM images.

## Requirements
- Linux or Windows with NVIDIA CUDA Toolkit and a CUDA-capable GPU for GPU benchmarking
- C++ compiler and `nvcc`

## Build
```bash
make
```

## Run
```bash
./image_pipeline input.ppm output_cpu.ppm output_gpu.ppm
```
The program reports CPU and GPU timings, speedup, and output agreement. For GPU timing, run on a CUDA-capable machine. This starter uses a PPM (P6/P3) image.

## Included
- `src/main.cu`: CPU and CUDA implementation
- `sample.ppm`: small sample image
- `docs/PROJECT_DESCRIPTION.md`: ready-to-adapt description
- `docs/VIDEO_SCRIPT.md`: recording script
- `docs/PEER_REVIEW_TEMPLATE.md`: honest peer-review evidence guide
- `docs/SCORE_TEMPLATE.md`: score evidence cover page (not an official grade)
- `run.sh`: build/run helper

## Important
Do not claim benchmarks, peer-review completion, or course scores unless you personally run/submit them and capture the authentic evidence.
