#include "types.hpp"
#include <iostream>
#include <limits>
#include <vector>
#include <string>
#include <cmath>
#include <concepts>
#include <type_traits>
#include <fstream>
#include <chrono>
#include <stdexcept>
#include <cstdlib>
#include <algorithm>





const char* getOpenCLErrorString(cl_int error);


struct CSR_Matrix{
	index_t n;
	std::vector<index_t> row_ptr;
 	std::vector<index_t> col_idx;;
 	std::vector<scalar> values;
};

struct SparseMatrixOpenCL {
    index_t n;
    index_t nnz;

    cl_mem dRowPtr;
    cl_mem dColIdx;
    cl_mem dValues;
};





struct ContextDevice{
	cl_context Context;
	cl_device_id Device;

};


struct OpenCLRuntime {
    cl_context context;
    cl_device_id device;
    cl_command_queue queue;
};


ContextDevice CreateContextDevice();
//OpenCLRuntime runtime =  InitializeOpenCL();

OpenCLRuntime InitializeOpenCL();



struct PCGOpenCL {

    //cl_context       context = nullptr;
    //cl_device_id     device  = nullptr;
    //cl_command_queue queue   = nullptr;
	//^Refactoring

    cl_program program = nullptr;

    // ========================================================
    // Kernels
    // ========================================================

    cl_kernel kSpMV         = nullptr;
    cl_kernel kBuildInvDiag = nullptr;
    cl_kernel kResidual     = nullptr;
    cl_kernel kJacobi       = nullptr;
    cl_kernel kCopy         = nullptr;
    cl_kernel kUpdateXR     = nullptr;
    cl_kernel kUpdateP      = nullptr;
    cl_kernel kDot          = nullptr;

    // ========================================================
    // Fixed CSR topology
    // ========================================================

 //   index_t n   = 0;
 //   index_t nnz = 0;

    //cl_mem dRowPtr = nullptr;
    //cl_mem dColIdx = nullptr;

    // ========================================================
    // Matrix values
    //
    // Contents change each Newton iteration,
    // allocation does not.
    // ========================================================

  //  cl_mem dValues = nullptr;

    // ========================================================
    // PCG vectors
    // ========================================================

    cl_mem dB = nullptr;
    cl_mem dX = nullptr;

    cl_mem dR = nullptr;
    cl_mem dZ = nullptr;
    cl_mem dP = nullptr;
    cl_mem dQ = nullptr;

    // Used for initial A*x
    cl_mem dAx = nullptr;

    // Jacobi inverse diagonal
    cl_mem dInvDiag = nullptr;

    // ========================================================
    // Reduction storage
    // ========================================================

    cl_mem dPartial = nullptr;

    size_t localSize  = 0;
    size_t globalSize = 0;
    size_t numGroups  = 0;

    /*
        Host buffer for final portion of reduction.

        Allocated once instead of reconstructing a vector
        every dot product.
    */
    std::vector<scalar> partialHost;
};









void checkOpenCLError(cl_int err, const std::string& operation);



bool solve_csr_sdd_opencl_pilot(index_t num_rows, const std::vector<index_t>& host_row_ptr, const std::vector<index_t>& host_col_idx, const std::vector<scalar>& host_values, const std::vector<scalar>& host_b, std::vector<scalar>& host_x, index_t max_iterations, scalar tolerance);


//struct SparseMatrixOpenCL {
//    index_t n;
//    index_t nnz;
//
//    cl_mem dRowPtr;
//    cl_mem dColIdx;
//    cl_mem dValues;
//};



PCGOpenCL InitializePCGOpenCL(
	const OpenCLRuntime& runtime,
	SparseMatrixOpenCL& mat,
    index_t n,
    const std::vector<index_t>& row_ptr,
    const std::vector<index_t>& col_idx);

void ConfigurePersistentPCGKernelArguments(PCGOpenCL& pcg, SparseMatrixOpenCL& mat);

//void ConfigureSparseMatrixKernelArguments(SparseMatrixOpenCL& Mat);



void PCGSpMV(PCGOpenCL& pcg, const OpenCLRuntime& runtime, cl_mem input, cl_mem output);

scalar PCGDot(PCGOpenCL& pcg, SparseMatrixOpenCL& mat, const OpenCLRuntime& runtime, cl_mem a, cl_mem b);

void UpdatePCGSystem(PCGOpenCL& pcg, SparseMatrixOpenCL& mat, const OpenCLRuntime& runtime,const std::vector<scalar>& values,const std::vector<scalar>& b);


void SetPCGInitialGuess(PCGOpenCL& pcg, SparseMatrixOpenCL& mat, const OpenCLRuntime& runtime, const std::vector<scalar>& x);





size_t roundUp(size_t value, size_t multiple);
size_t chooseLocalSize(cl_device_id device);

bool solvePCGOpenCL(
    PCGOpenCL& pcg,
	SparseMatrixOpenCL& mat,
	const OpenCLRuntime& runtime,
    const std::vector<scalar>& values,
    const std::vector<scalar>& b,
    std::vector<scalar>& x,
    index_t maxIterations,
    scalar tolerance);





