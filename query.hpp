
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

#include <stdio.h>
#include <stdlib.h>
#include <string>
#include <iostream>


#define CHECK(err, msg)                                                        \
  do {																		   \
  if (err != CL_SUCCESS) {                                                     \
    fprintf(stderr, "%s failed with error %d\n", msg, err);                    \
    exit(1);                                                                   \
  }																			   \
	} while (0)																   

#define CL_DEVICE_TYPE_CHOSEN CL_DEVICE_TYPE_ALL

template<typename T>
struct PlatFormDevice 
{
	T Platform;
	T Device;
	cl_device_id ChosenDevice;
	cl_platform_id ChosenPlatform;
};


std::string PrintDeviceType(cl_device_type DeviceType);

PlatFormDevice<cl_uint> QueryPlatFormDevice(void);
