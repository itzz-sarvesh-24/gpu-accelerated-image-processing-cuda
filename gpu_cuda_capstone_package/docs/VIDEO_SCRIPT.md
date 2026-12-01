# Video Presentation Script (5–7 minutes)

**0:00–0:40 — Introduction**  
Hello. My capstone project is GPU-Accelerated Image Processing Pipeline with CUDA. The objective is to compare a CPU implementation with a GPU implementation for an image-processing task.

**0:40–1:30 — Motivation**  
Image processing often involves repeating the same calculation over many pixels. GPU parallelism can allow many pixels to be handled at once.

**1:30–2:30 — Design**  
The project reads a PPM image, computes grayscale and Sobel edge information, and has CPU and CUDA paths. Each CUDA thread is responsible for a pixel.

**2:30–3:30 — Code walkthrough**  
Show src/main.cu. Explain the host code, device kernel, memory transfer, launch configuration, and error handling.

**3:30–4:30 — Run demonstration**  
Build using `make`. Run the program on the sample image. Show the generated CPU and GPU output files and terminal log. This section should be recorded on a CUDA-capable machine.

**4:30–5:30 — Validation and performance**  
Explain the output comparison and the measured CPU and GPU time. Show actual measurements and calculate speedup; do not use placeholder or invented numbers.

**5:30–6:30 — Lessons and next steps**  
Discuss parallel decomposition, memory transfers, kernel launch overhead, and how larger images or optimized kernels could affect performance.

**6:30–7:00 — Conclusion**  
Summarize what was learned about CUDA programming and CPU/GPU performance evaluation. Thank you.
