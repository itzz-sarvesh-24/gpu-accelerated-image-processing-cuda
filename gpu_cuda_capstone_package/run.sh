#!/usr/bin/env bash
set -e
make
./image_pipeline sample.ppm output_cpu.ppm output_gpu.ppm
