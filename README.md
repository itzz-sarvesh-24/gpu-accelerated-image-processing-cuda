# Leveraging CUDA for Efficient Genetic Algorithms in High-Dimensional Spaces

## Project Overview

This project demonstrates how NVIDIA CUDA can accelerate Genetic Algorithms (GAs) for optimization problems in high-dimensional spaces.

The Genetic Algorithm is used to minimize the Sphere function, while CUDA parallel processing accelerates fitness evaluation across the population.

## Objective

The main objective is to implement a CUDA-accelerated Genetic Algorithm and evaluate its performance in solving a high-dimensional optimization problem.

## Problem Description

The Sphere function is defined as:

\[
f(x) = \sum_{i=1}^{n} x_i^2
\]

The goal is to find the minimum value of the function, which is 0, when all variables are equal to zero.

## Configuration

| Parameter | Value |
|---|---:|
| Population Size | 1024 |
| Dimensions | 100 |
| Generations | 1000 |
| Crossover Rate | 0.7 |
| Mutation Rate | 0.01 |
| Optimization Function | Sphere Function |
| Programming Language | C++ / CUDA |

## Technologies Used

- C++
- NVIDIA CUDA
- GPU Parallel Computing
- Genetic Algorithms
- Makefile

## Project Structure

```text
gpu_cuda_capstone_package/
│
├── src/
│   └── main.cu
│
├── docs/
│   ├── PROJECT_DESCRIPTION.md
│   ├── PEER_REVIEW_TEMPLATE.md
│   ├── SCORE_TEMPLATE.md
│   └── VIDEO_SCRIPT.md
│
├── Makefile
├── README.md
└── run.sh
```

Other presentation, sample, and supporting files are also included in the repository.

## Algorithm Workflow

1. Initialize a population of candidate solutions.
2. Evaluate fitness using the Sphere function.
3. Select individuals based on fitness.
4. Apply crossover to generate offspring.
5. Apply mutation to maintain genetic diversity.
6. Repeat the process for the specified number of generations.
7. Record the best fitness value for each generation.

## CUDA Implementation

CUDA is used to parallelize fitness evaluation across the population.

Each GPU thread can evaluate an individual's fitness, allowing multiple candidate solutions to be processed concurrently.

This approach demonstrates how GPU parallelism can improve computational efficiency for optimization workloads.

## Expected Output

The program is designed to:

- Find an approximate minimum of the Sphere function.
- Track the best fitness value across generations.
- Record convergence information in a CSV file.
- Support visualization of the optimization process.

## Requirements

- NVIDIA GPU with CUDA support
- NVIDIA CUDA Toolkit
- CUDA-compatible C++ compiler
- Make

## Build and Run

Open a terminal in the project directory.

Build the project:

```bash
make
```

Run the executable:

```bash
./genetic_algorithm
```

*Note: The executable name and run instructions should match the actual Makefile and source code in your environment.*

## Results and Evaluation

The project evaluates the Genetic Algorithm by observing:

- Best fitness value
- Convergence over generations
- Effect of crossover and mutation rates
- GPU-based fitness evaluation

Actual performance measurements should be added after running the program.

## Conclusion

This project explores the use of NVIDIA CUDA to accelerate Genetic Algorithms for high-dimensional optimization.

By parallelizing fitness evaluation, it demonstrates the potential of GPU computing for computationally intensive optimization problems.

## Author

SARVESH M
