#ifndef QUERY_H
	#define QUERY_H
#endif
#include "query.hpp"

#define CL_DEVICE_TYPE_CHOSEN CL_DEVICE_TYPE_ALL

std::string PrintDeviceType(cl_device_type DeviceType){
	switch (DeviceType){
		case CL_DEVICE_TYPE_DEFAULT:
			return "CL_DEVICE_TYPE_DEFAULT";
		case CL_DEVICE_TYPE_CPU:
			return "CL_DEVICE_TYPE_CPU";
		case CL_DEVICE_TYPE_GPU:
			return "CL_DEVICE_TYPE_GPU";
		case CL_DEVICE_TYPE_ACCELERATOR:
			return "CL_DEVICE_TYPE_ACCELERATOR";
		case CL_DEVICE_TYPE_CUSTOM:
			return "CL_DEVICE_TYPE_CUSTOM";
		default:
		return "CL_DEVICE_TYPE_NOT_SPECIFIED";
	}

};

PlatFormDevice<cl_uint> QueryPlatFormDevice(void) {
   cl_int err;

   cl_uint numPlatforms = 0;
   CHECK(clGetPlatformIDs(0, NULL, &numPlatforms), "clGetPlatformIDs count");

   if (numPlatforms == 0) {
     fprintf(stderr, "No OpenCL platforms found.\n");
	 exit(1);
   }

   printf("Platforms found: %d\n", numPlatforms);
   cl_platform_id *platforms = (cl_platform_id *)malloc(sizeof(cl_platform_id) * numPlatforms);

   CHECK(clGetPlatformIDs(numPlatforms, platforms, NULL), "clGetPlatformIDs get");
   cl_uint numDevices = 0;

   for (cl_uint j = 0; j < numPlatforms; j++) {
       char platform_name[128];
	   
   
       CHECK(clGetPlatformInfo(platforms[j], CL_PLATFORM_NAME, sizeof(platform_name), platform_name, NULL), "clGetPlatformInfo");

	   printf("Platform %u name: %s\n", j, platform_name);
       cl_uint numDevices = 0;
       err = clGetDeviceIDs(platforms[j],CL_DEVICE_TYPE_CHOSEN,0,NULL,&numDevices);
   
	   if (err == CL_DEVICE_NOT_FOUND){
			printf("Platform %u has %u devices, CL_DEVICE_NOT_FOUND\n", j, numDevices);
			continue;
	   }
       CHECK(err, "clGetDeviceIDs count");
       cl_device_id *devices = (cl_device_id*) malloc(numDevices * sizeof(cl_device_id));
   
       CHECK(clGetDeviceIDs(platforms[j],CL_DEVICE_TYPE_CHOSEN,numDevices,devices,NULL), "clGetDeviceIDs");
	   printf("Platform %u has %u devices\n", j, numDevices);
   
       for (cl_uint k = 0; k < numDevices; k++) {
           cl_uint compute_units = 0;
		   char DeviceName[256];
		   char Version[128];
		   cl_device_type DeviceType;
           CHECK(clGetDeviceInfo(devices[k],CL_DEVICE_MAX_COMPUTE_UNITS,sizeof(compute_units),&compute_units,NULL),"CL_DEVICE_MAX_COMPUTE_UNITS");
		   CHECK(clGetDeviceInfo(devices[k], CL_DEVICE_NAME, sizeof(DeviceName), DeviceName, NULL), "CL_DEVICE_NAME");
		   CHECK(clGetDeviceInfo(devices[k], CL_DEVICE_TYPE, sizeof(DeviceType), &DeviceType, NULL), "CL_DEVICE_TYPE");
		   CHECK(clGetDeviceInfo(devices[k], CL_DEVICE_VERSION, sizeof(Version), Version, NULL), "CL_DEVICE_VERSION");

		   
           printf("Platform %u device %u compute units: %u\n", j, k, compute_units);
           printf("Platform %u device %u name: %s\n", j, k, DeviceName);
		   printf("Platform %u device %u version: %s\n", j, k, Version);
		   std::cout << "Platform " << j << " device " << k << " type: " << PrintDeviceType(DeviceType) << std::endl;
		   
       }
   
       free(devices);
   }
   PlatFormDevice<cl_uint> MyPlatFormDeivceObject;
   std::cout << "Platform: ";
   std::cin >> MyPlatFormDeivceObject.Platform;
   std::cout << std::endl;
   std::cout << "Device: ";
   std::cin >> MyPlatFormDeivceObject.Device;
   std::cout << "Chose Platform " << MyPlatFormDeivceObject.Platform << ", Device " << MyPlatFormDeivceObject.Device << std::endl;

       err = clGetDeviceIDs(platforms[MyPlatFormDeivceObject.Platform],CL_DEVICE_TYPE_CHOSEN,0,NULL,&numDevices);
       cl_device_id *devices = (cl_device_id*) malloc(numDevices * sizeof(cl_device_id));
	   clGetDeviceIDs(platforms[MyPlatFormDeivceObject.Platform],CL_DEVICE_TYPE_CHOSEN,numDevices,devices,NULL);
	   MyPlatFormDeivceObject.ChosenDevice = devices[MyPlatFormDeivceObject.Device];
	   MyPlatFormDeivceObject.ChosenPlatform = platforms[MyPlatFormDeivceObject.Platform];




   free(platforms);
   free(devices);
   FILE *foing = fopen("config.txt", "w");
   fprintf(foing, "platform = %d\n", (int) MyPlatFormDeivceObject.Platform);
   fprintf(foing, "device = %d\n", (int) MyPlatFormDeivceObject.Device);
   return MyPlatFormDeivceObject;
   
}
