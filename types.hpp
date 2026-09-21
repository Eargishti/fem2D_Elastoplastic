#include <cstdint>

#if defined(__NVCC__) || defined(__CUDACC__) || defined(__NVIDIA_CUDA__)
    #ifndef CL_TARGET_OPENCL_VERSION
        #define CL_TARGET_OPENCL_VERSION 120
    #endif
#else
    #ifndef CL_TARGET_OPENCL_VERSION
        // Default to a higher version like 200 or 300 for non-NVIDIA platforms if desired
        #define CL_TARGET_OPENCL_VERSION 300 
    #endif
#endif




#ifdef __APPLE__
    #include <OpenCL/opencl.h>
#else
    #include <CL/cl.h>
#endif

#pragma once

#define FEM_USE_DOUBLE 1

#if FEM_USE_DOUBLE
using scalar = double;
#define FEM_OPENCL_BUILD_OPTIONS "-DUSE_DOUBLE"
#else
using scalar = float;
#define FEM_OPENCL_BUILD_OPTIONS ""
#endif

#define SCALAR


// BE SURE BOTH MATCH!!!!!!!!!!!!!
using index_t = int;

#define KERNEL_TYPES "typedef int index_t;\n"
