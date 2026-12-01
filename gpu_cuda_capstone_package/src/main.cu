#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <string>
#include <fstream>
#include <iostream>
#include <chrono>
#include <cmath>

#define CUDA_CHECK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){ \
  std::cerr<<"CUDA error: "<<cudaGetErrorString(e)<<" at "<<__FILE__<<":"<<__LINE__<<"\n"; return 1; }} while(0)

struct Image { int w=0,h=0; std::vector<unsigned char> p; };

bool readPPM(const std::string& path, Image& im){
  std::ifstream f(path,std::ios::binary); if(!f) return false;
  std::string magic; f>>magic; if(magic!="P6" && magic!="P3") return false;
  f>>im.w>>im.h; int maxv; f>>maxv; f.get();
  if(im.w<=0 || im.h<=0 || maxv!=255) return false;
  im.p.resize((size_t)im.w*im.h*3);
  if(magic=="P6"){ f.read((char*)im.p.data(), im.p.size()); return (bool)f; }
  for(auto &v:im.p){ int t; f>>t; v=(unsigned char)t; }
  return (bool)f;
}
bool writePPM(const std::string& path,const Image& im){
  std::ofstream f(path,std::ios::binary); if(!f) return false;
  f<<"P6\n"<<im.w<<" "<<im.h<<"\n255\n";
  f.write((char*)im.p.data(),im.p.size()); return (bool)f;
}
__host__ __device__ inline unsigned char gray(unsigned char r,unsigned char g,unsigned char b){
  return (unsigned char)(0.299f*r+0.587f*g+0.114f*b);
}
void cpuSobel(const Image& in, Image& out){
  out.w=in.w; out.h=in.h; out.p.resize(in.p.size());
  std::vector<unsigned char> g((size_t)in.w*in.h);
  for(int y=0;y<in.h;y++) for(int x=0;x<in.w;x++){
    size_t i=((size_t)y*in.w+x)*3; g[(size_t)y*in.w+x]=gray(in.p[i],in.p[i+1],in.p[i+2]);
  }
  for(int y=0;y<in.h;y++) for(int x=0;x<in.w;x++){
    int gx=0,gy=0;
    if(x>0&&x<in.w-1&&y>0&&y<in.h-1){
      int a=g[(y-1)*in.w+x-1],b=g[(y-1)*in.w+x],c=g[(y-1)*in.w+x+1];
      int d=g[y*in.w+x-1],e=g[y*in.w+x+1];
      int f=g[(y+1)*in.w+x-1],h=g[(y+1)*in.w+x],i=g[(y+1)*in.w+x+1];
      gx=-a+c-2*d+2*e-f+i; gy=-a-2*b-c+f+2*h+i;
    }
    unsigned char v=(unsigned char)std::fminf(255.0f,sqrtf((float)(gx*gx+gy*gy)));
    size_t j=((size_t)y*in.w+x)*3; out.p[j]=out.p[j+1]=out.p[j+2]=v;
  }
}
__global__ void sobelKernel(const unsigned char* rgb,unsigned char* out,int w,int h){
  int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
  if(x>=w||y>=h)return;
  int gx=0,gy=0;
  if(x>0&&x<w-1&&y>0&&y<h-1){
    int a=gray(rgb[((y-1)*w+x-1)*3],rgb[((y-1)*w+x-1)*3+1],rgb[((y-1)*w+x-1)*3+2]);
    int b=gray(rgb[((y-1)*w+x)*3],rgb[((y-1)*w+x)*3+1],rgb[((y-1)*w+x)*3+2]);
    int c=gray(rgb[((y-1)*w+x+1)*3],rgb[((y-1)*w+x+1)*3+1],rgb[((y-1)*w+x+1)*3+2]);
    int d=gray(rgb[(y*w+x-1)*3],rgb[(y*w+x-1)*3+1],rgb[(y*w+x-1)*3+2]);
    int e=gray(rgb[(y*w+x+1)*3],rgb[(y*w+x+1)*3+1],rgb[(y*w+x+1)*3+2]);
    int f=gray(rgb[((y+1)*w+x-1)*3],rgb[((y+1)*w+x-1)*3+1],rgb[((y+1)*w+x-1)*3+2]);
    int h0=gray(rgb[((y+1)*w+x)*3],rgb[((y+1)*w+x)*3+1],rgb[((y+1)*w+x)*3+2]);
    int i=gray(rgb[((y+1)*w+x+1)*3],rgb[((y+1)*w+x+1)*3+1],rgb[((y+1)*w+x+1)*3+2]);
    gx=-a+c-2*d+2*e-f+i; gy=-a-2*b-c+f+2*h0+i;
  }
  unsigned char v=(unsigned char)fminf(255.0f,sqrtf((float)(gx*gx+gy*gy)));
  int q=(y*w+x)*3; out[q]=out[q+1]=out[q+2]=v;
}
int main(int argc,char**argv){
  std::string input=argc>1?argv[1]:"sample.ppm";
  std::string cpuout=argc>2?argv[2]:"output_cpu.ppm";
  std::string gpuout=argc>3?argv[3]:"output_gpu.ppm";
  Image in,cpu,gpu; if(!readPPM(input,in)){std::cerr<<"Could not read PPM input: "<<input<<"\n";return 1;}
  auto c0=std::chrono::high_resolution_clock::now(); cpuSobel(in,cpu);
  auto c1=std::chrono::high_resolution_clock::now();
  double cpu_ms=std::chrono::duration<double,std::milli>(c1-c0).count();
  if(!writePPM(cpuout,cpu)){std::cerr<<"CPU output write failed\n";return 1;}
  unsigned char *di=nullptr,*do_=nullptr; size_t n=in.p.size();
  CUDA_CHECK(cudaMalloc(&di,n)); CUDA_CHECK(cudaMalloc(&do_,n));
  CUDA_CHECK(cudaMemcpy(di,in.p.data(),n,cudaMemcpyHostToDevice));
  dim3 block(16,16),grid((in.w+15)/16,(in.h+15)/16);
  cudaEvent_t start,stop; cudaEventCreate(&start); cudaEventCreate(&stop);
  cudaEventRecord(start); sobelKernel<<<grid,block>>>(di,do_,in.w,in.h);
  CUDA_CHECK(cudaGetLastError()); cudaEventRecord(stop); cudaEventSynchronize(stop);
  float gpu_ms=0; cudaEventElapsedTime(&gpu_ms,start,stop);
  gpu.w=in.w;gpu.h=in.h;gpu.p.resize(n);
  CUDA_CHECK(cudaMemcpy(gpu.p.data(),do_,n,cudaMemcpyDeviceToHost));
  if(!writePPM(gpuout,gpu)){std::cerr<<"GPU output write failed\n";return 1;}
  int mismatches=0;for(size_t i=0;i<n;i++) if(cpu.p[i]!=gpu.p[i]) mismatches++;
  std::cout<<"Image: "<<in.w<<"x"<<in.h<<"\nCPU time (ms): "<<cpu_ms
           <<"\nGPU kernel time (ms): "<<gpu_ms<<"\nSpeedup (kernel-only): "<<(gpu_ms>0?cpu_ms/gpu_ms:0)
           <<"\nByte mismatches: "<<mismatches<<" / "<<n<<"\n";
  cudaFree(di);cudaFree(do_);cudaEventDestroy(start);cudaEventDestroy(stop);
  return 0;
}
