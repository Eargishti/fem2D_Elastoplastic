#pragma once

#include "types.hpp"
#include <CL/cl.h>
#include <iostream>
#include <vector>
#include <array>
#include <string>
#include <cmath>
#include <concepts>
#include <type_traits>
#include <fstream>
#include <chrono>
#include <stdexcept>
#include <cstdlib>
#include <map>
#include <algorithm>
#include <utility>
#include <variant>
#include <atomic>
#include <memory>
#include <tuple>


#define IS_SET_MASK 0x01
//use & operator

inline void donothing(void){};
const char* getOpenCLErrorString(cl_int error);

const char * const _work_group_size_info_str = "workGroupSizeInfo.txt";

enum class LinearSolverBackend {
    CustomPCG,
    ViennaCLCG
};

// Requested cap for chooseLocalSize; the selected size is a power of two.
extern int min_work_group_size;
struct CSR_Matrix{
	index_t n;
	std::vector<index_t> row_ptr;
 	std::vector<index_t> col_idx;;
 	std::vector<scalar> values;
};


void checkOpenCLError(cl_int err, const std::string& operation);
struct CSRTopologyRectangle{
    index_t n;

    std::vector<index_t> rowPtr;
    std::vector<index_t> colIdx;

};





struct SparseMatrixOpenCL {
    index_t n = 0;
    index_t nnz = 0;

    cl_mem dRowPtr = nullptr;
    cl_mem dColIdx = nullptr;
    cl_mem dKvalues = nullptr;
};


struct ResidualIncrementOpenCL {
	cl_mem dResidual = nullptr;
	cl_mem ddeltaU = nullptr;
	cl_mem ResidualVector = nullptr;
};

enum class SVMType : cl_device_svm_capabilities{
	COARSE_GRAIN_BUFFER = CL_DEVICE_SVM_COARSE_GRAIN_BUFFER,
	FINE_GRAIN_BUFFER = CL_DEVICE_SVM_FINE_GRAIN_BUFFER,
	FINE_GRAIN_BUFFER_ATOMICS = CL_DEVICE_SVM_FINE_GRAIN_BUFFER | CL_DEVICE_SVM_ATOMICS,
	FINE_GRAIN_SYSTEM = CL_DEVICE_SVM_FINE_GRAIN_SYSTEM,
	FINE_GRAIN_SYSTEM_ATOMICS = CL_DEVICE_SVM_FINE_GRAIN_SYSTEM | CL_DEVICE_SVM_ATOMICS,
	UNINITIALIZED = 0x8A3B34918CCC9
};
struct MainArguments_t {
    LinearSolverBackend linearSolver = LinearSolverBackend::CustomPCG;
    index_t nel = 20000;
    scalar tractionOverYieldStress = static_cast<scalar>(1.2);
    index_t loadIncrements = 50;
    index_t maxNewtonIter = 55;
    index_t maxPCGIter = 15000;
    index_t checkEvery = 72;
    int minWorkGroupSize = 256;
    // Whether to request SVM, and the preferred protocol when enabled.
    std::tuple<bool, SVMType> svmProtocol{false, SVMType::UNINITIALIZED};
};





struct ContextDevice{
	cl_context Context;
	cl_device_id Device;

};


struct ViennaCLContextState;

struct OpenCLRuntime {
    cl_context context = nullptr;
    cl_device_id device = nullptr;
    cl_command_queue queue = nullptr;
    // Optional library context/program cache, bound to this exact device/queue.
    mutable std::shared_ptr<ViennaCLContextState> viennaCLContext;
};


ContextDevice CreateContextDevice();
//OpenCLRuntime runtime =  InitializeOpenCL();

OpenCLRuntime InitializeOpenCL();

template<typename T>
void CL_CALLBACK OnReadComplete(cl_event event, cl_int status, void* user_data);


struct ReductionOpenCL {
	private:
		cl_int err;
		void CreateKernels();
		void InitializeBuffers(const OpenCLRuntime &runtime);
		void SetPersistentKernelArgs(const OpenCLRuntime& runtime);
	public:
	cl_program program = nullptr;
	cl_kernel kL2NormPartial	  = nullptr;
	cl_kernel kReduceSum         = nullptr;
	cl_kernel kSqrt = nullptr;
	cl_kernel kDivide = nullptr;
	cl_kernel kMaxAbsPartial = nullptr;

	cl_mem dReductionA = nullptr;
	cl_mem dReductionB = nullptr;

	size_t numDofs = 0;
	size_t reductionCapacity = 0;
	size_t localSize;
	
	ReductionOpenCL(const OpenCLRuntime& runtime, index_t nDofs);
	ReductionOpenCL(const ReductionOpenCL&) = delete;
	ReductionOpenCL& operator=(const ReductionOpenCL&) = delete;

	void DeviceL2Norm(const OpenCLRuntime& runtime, cl_mem dX, cl_mem result);

	void DeviceL2Norm(const OpenCLRuntime& runtime, cl_mem dX, scalar* hostResult);

	void DeviceL2Norm(const OpenCLRuntime& runtime, cl_mem dX, scalar* hostResult, cl_mem result);
	void DeviceMaxAbs(const OpenCLRuntime& runtime, cl_mem dX, cl_mem result);
	void DeviceMaxAbs(const OpenCLRuntime& runtime, cl_mem dX, scalar* hostResult, cl_mem result);




	~ReductionOpenCL();

};


struct NormResidualScalars {
private:
    cl_mem numerator = nullptr;
    cl_mem denominator = nullptr;
    cl_int err;
    
    ReductionOpenCL& m_reduction; 

	
public:
    cl_mem dfullForceNorm = nullptr;
    cl_mem dresidualNorm = nullptr;
    cl_mem drelativeResidual = nullptr;
    cl_mem dDisplacementCorrection = nullptr;
    cl_mem dMaxDisplacement = nullptr;

    NormResidualScalars(const OpenCLRuntime& runtime, ReductionOpenCL& reduction)
        : m_reduction(reduction) 
    {

    auto CreateScalarBuffer =
        [&](const char* name) -> cl_mem
    {
        cl_mem buffer =
            clCreateBuffer(
                runtime.context,
                CL_MEM_READ_WRITE,
                sizeof(scalar),
                nullptr,
                &err
            );

        checkOpenCLError(
            err,
            name
        );

        return buffer;
    };
    numerator =  CreateScalarBuffer("numerator");
    denominator = CreateScalarBuffer("denominator");
    dfullForceNorm = CreateScalarBuffer("dFullForceNorm");
    dresidualNorm = CreateScalarBuffer("dresidualNorm");
    drelativeResidual = CreateScalarBuffer("drelativeResidual");
    dDisplacementCorrection = CreateScalarBuffer("dDisplacementCorrection");
    dMaxDisplacement = CreateScalarBuffer("dMaxDisplacement");

    checkOpenCLError(
        clSetKernelArg(
            this->m_reduction.kDivide,
            0,
            sizeof(cl_mem),
			&numerator
        ),
        "kDivide numerator input"
    );

    checkOpenCLError(
        clSetKernelArg(
            this->m_reduction.kDivide,
            1,
            sizeof(cl_mem),
			&denominator
        ),
        "kDivide denominator input"
    );


    }



void RelativeIncrementNorm(const OpenCLRuntime& runtime, cl_mem ddeltaU, cl_mem dU, cl_mem result);
~NormResidualScalars();
NormResidualScalars(const NormResidualScalars&) = delete;
NormResidualScalars& operator=(const NormResidualScalars&) = delete;

};

// Explicit masks avoid implementation-defined C++ bit-field layout. Both
// kernels write a 32-bit uint, including the atomic_uint SVM variant.
using PCGFlag = cl_uint;
using AtomicPCGFlag = std::atomic<PCGFlag>;
static_assert(sizeof(PCGFlag) == 4);
static_assert(sizeof(AtomicPCGFlag) == sizeof(PCGFlag));
static_assert(AtomicPCGFlag::is_always_lock_free);

#define PCG_FLAG_DEFINITIONS \
    "#define FLAG_VALUE_SET 0x01u\n" \
    "#define FLAG_PAP_FAILED 0x02u\n" \
    "#define FLAG_RELATIVE_RESIDUAL_CONVERGED 0x04u\n" \
    "#define FLAG_RHO_FAILED 0x08u\n"

constexpr PCGFlag PCG_VALUE_SET = 0x01u;
constexpr PCGFlag PCG_PAP_FAILED = 0x02u;
constexpr PCGFlag PCG_RELATIVE_RESIDUAL_CONVERGED = 0x04u;
constexpr PCGFlag PCG_RHO_FAILED = 0x08u;



inline constexpr std::array<SVMType, 5> DefaultSVMOrder = {
    SVMType::FINE_GRAIN_SYSTEM_ATOMICS,
    SVMType::FINE_GRAIN_BUFFER_ATOMICS,
    SVMType::FINE_GRAIN_SYSTEM,
    SVMType::FINE_GRAIN_BUFFER,
    SVMType::COARSE_GRAIN_BUFFER
};




using _SetKernelArgPicker = std::variant< 
	std::monostate, 
	MakeDeferredStore<decltype(&clSetKernelArgSVMPointer)>, 
	MakeDeferredStore<decltype(&clSetKernelArg)>>;



using _SetDeviceToHostFunction = std::variant< 
	std::monostate,
	MakeDeferredStore<decltype(&clEnqueueSVMMap)>,
	MakeDeferredStore<decltype(&clEnqueueReadBuffer)>,
	MakeDeferredStore<decltype(&clWaitForEvents)>,
	MakeDeferredStore<decltype(&clFinish)>
	>;


using _SetHostToDeviceFunction = std::variant< 
	std::monostate,
	MakeDeferredStore<decltype(&clEnqueueSVMUnmap)>,
	MakeDeferredStore<void(*)(void)>
	>;

   

using Device_side_pcg_flags_ptr_t = std::variant<cl_mem, PCGFlag*, std::atomic<PCGFlag>*>;
using Host_side_pcg_flags_ptr_t = std::variant<PCGFlag*, std::atomic<PCGFlag>*>;

enum class UsingAtomics{
	True,
	False
};

enum class UsingSVM{
	True,
	False
};


struct PCGFlagCallBackHandler {
	public:
    bool usingSVM = false;
	_SetKernelArgPicker kernelArgFunction;
	_SetDeviceToHostFunction deviceToHostFunction;
	_SetHostToDeviceFunction hostToDeviceFunction;
    Host_side_pcg_flags_ptr_t host_flag_ptr = static_cast<PCGFlag*>(nullptr);
	Device_side_pcg_flags_ptr_t device_flag_ptr = static_cast<cl_mem>(nullptr);
    cl_bool blocking = CL_FALSE;
	index_t num_pcg_flags = 0;
	std::string KernelString = "pcg_set_single_flag";
	
	std::array<SVMType, 5> OrderOfDesiredSVM = DefaultSVMOrder;
	SVMType selectedSVM = SVMType::UNINITIALIZED;


	void setKernelString(const UsingAtomics&& UsingAtomicKernel){
		if (UsingAtomicKernel == UsingAtomics::True){
			this->KernelString = "pcg_set_single_flag_atomics";
		} else this->KernelString = "pcg_set_single_flag";

	};


	void setKernelArgFunction(_SetKernelArgPicker picker){
		this->kernelArgFunction = picker;
	};
	void setDeviceToHostFunction(_SetDeviceToHostFunction picker){
		this->deviceToHostFunction = picker;
	};
	void setHostToDeviceFunction(_SetHostToDeviceFunction picker){
		this->hostToDeviceFunction = picker;
	};




};

struct PCGOpenCL {

    cl_program program = nullptr;

    // ========================================================
    // Kernels
    // ========================================================

    cl_kernel kSpMV         = nullptr;
    cl_kernel kBuildInvDiag = nullptr;
    cl_kernel kResidual     = nullptr;
    cl_kernel kJacobi       = nullptr;
    cl_kernel kCopy         = nullptr;
	cl_kernel kComputeAlpha = nullptr;
	cl_kernel kComputeBeta = nullptr;
    cl_kernel kUpdateXR     = nullptr;
    cl_kernel kUpdateP      = nullptr;
	cl_kernel kSetRhoRhoNew = nullptr;
    cl_kernel kDot          = nullptr;
	cl_kernel kReduceSum = nullptr;

	cl_kernel kSetFlags = nullptr;


    // ========================================================
    // PCG vectors
    // ========================================================

 //   cl_mem dB = nullptr;
 //  cl_mem dX = nullptr;

    cl_mem dR = nullptr;
    cl_mem dZ = nullptr;
    cl_mem dP = nullptr;
    cl_mem dQ = nullptr;


	//output
	//cl_mem ddeltaU = nullptr;

    // Used for initial A*x
    cl_mem dAx = nullptr;

    // Jacobi inverse diagonal
    cl_mem dInvDiag = nullptr;

    // ========================================================
    // Reduction storage
    // ========================================================

 //   cl_mem dPartial = nullptr;

	//Replaced with these 2 vvv
	cl_mem dReduceA = nullptr;
	cl_mem dReduceB = nullptr;


	cl_mem dRho  = nullptr;
	cl_mem dPAP  = nullptr;
	cl_mem dRhoNew = nullptr;
	cl_mem dRNormSquared = nullptr;
	cl_mem dBNormSquared = nullptr;

	
	cl_mem dAlpha = nullptr;
	cl_mem dBeta  = nullptr;
    // Sticky terminal state prevents queued iterations from advancing after
    // convergence/breakdown, even when the host only checks every N steps.
    cl_mem dIterationFlags = nullptr;







    size_t localSize  = 0;
    size_t globalSize = 0;
    size_t numGroups  = 0;
	index_t maxIterations = 0;
	index_t checkEvery = 1;

	PCGFlagCallBackHandler flagHandler;

	//OrderOfDesiredSVM = { CL_DEVICE_SVM_FINE_GRAIN_SYSTEM, CL_DEVICE_SVM_FINE_GRAIN_BUFFER, CL_DEVICE_SVM_COARSE_GRAIN_BUFFER, CL_DEVICE_SVM_ATOMICS,


};



bool solve_csr_sdd_opencl_pilot(index_t num_rows, const std::vector<index_t>& host_row_ptr, const std::vector<index_t>& host_col_idx, const std::vector<scalar>& host_values, const std::vector<scalar>& host_b, std::vector<scalar>& host_x, index_t max_iterations, scalar tolerance);


//struct SparseMatrixOpenCL {
//    index_t n;
//    index_t nnz;
//
//    cl_mem dRowPtr;
//    cl_mem dColIdx;
//    cl_mem dValues;
//};


//template <auto Func>
//PCGFlag* process(int val) {
//    // This is a DIRECT call resolved at compile time!
//    return Func(val); 
//}


void SVMTypeSpecificFlagAllocate(const OpenCLRuntime& runtime, cl_svm_mem_flags initflags, PCGFlagCallBackHandler& flagHandler);


void AllocateFlags(const OpenCLRuntime& runtime, PCGFlagCallBackHandler& flagHandler, bool SVMDesired);

void AllocateArguments(const OpenCLRuntime& runtime, PCGFlagCallBackHandler& flagHandler, cl_kernel kernel);


// Uploads the shared system once. The caller may immediately discard all host
// CSR storage on return (CL_MEM_COPY_HOST_PTR, not CL_MEM_USE_HOST_PTR).
void InitializeSparseSystemOpenCL(
    const OpenCLRuntime& runtime, SparseMatrixOpenCL& mat,
    ResidualIncrementOpenCL& incr, const CSRTopologyRectangle& csr);

// Allocates only the custom solver workspace for an already-uploaded system.
PCGOpenCL InitializePCGWorkspaceOpenCL(
    const OpenCLRuntime& runtime, SparseMatrixOpenCL& mat,
    ResidualIncrementOpenCL& incr,
    index_t maxIterations = 5000, index_t checkEvery = 1,
    cl_bool blocking = CL_FALSE, bool SVMDesired = true,
    const std::array<SVMType, 5> OrderOfDesiredSVM = DefaultSVMOrder);

// Convenience entry point retaining the original upload-plus-PCG interface.
PCGOpenCL InitializePCGOpenCL(
	const OpenCLRuntime& runtime,
	SparseMatrixOpenCL& mat,
    ResidualIncrementOpenCL& incr,
    const CSRTopologyRectangle& csr,
    index_t maxIterations = 5000, index_t checkEvery = 1,
    cl_bool blocking = CL_FALSE, bool SVMDesired = true,
    const std::array<SVMType, 5> OrderOfDesiredSVM = DefaultSVMOrder);

void ConfigurePersistentPCGKernelArguments(PCGOpenCL& pcg, SparseMatrixOpenCL& mat,
    ResidualIncrementOpenCL& incr, scalar tolerance);

//void ConfigureSparseMatrixKernelArguments(SparseMatrixOpenCL& Mat);



void PCGSpMV(PCGOpenCL& pcg, const OpenCLRuntime& runtime, cl_mem input, cl_mem output);



void PCGDot(
    const OpenCLRuntime& runtime,
    PCGOpenCL& pcg,
	SparseMatrixOpenCL& mat,
    cl_mem a,
    cl_mem b,
    cl_mem dResult);

scalar PCGDotwithReturn(
    const OpenCLRuntime& runtime,
    PCGOpenCL& pcg,
	SparseMatrixOpenCL& mat,
    cl_mem a,
    cl_mem b,
    cl_mem dResult);



void EnqueueDeviceDot(
    const OpenCLRuntime& runtime,
    PCGOpenCL& pcg,
    cl_mem a,
    cl_mem b,
    index_t N,
    cl_mem dResult);


void UpdatePCGSystem(PCGOpenCL& pcg, SparseMatrixOpenCL& mat, const OpenCLRuntime& runtime,ResidualIncrementOpenCL& incr);




void SetPCGInitialGuess(PCGOpenCL& pcg, SparseMatrixOpenCL& mat, const OpenCLRuntime& runtime, ResidualIncrementOpenCL& incr);





size_t roundUp(size_t value, size_t multiple);
size_t chooseLocalSize(cl_device_id device);


void KernelInfoLogger(const cl_kernel kernel, const cl_device_id device, const char* kernelname);



PCGFlag CheckPCGConvergence(PCGOpenCL& pcg, const OpenCLRuntime& runtime);

void DestroyPCGFlags(const OpenCLRuntime& runtime, PCGFlagCallBackHandler& flagHandler);

void pcg_step(
	PCGOpenCL& pcg,
	SparseMatrixOpenCL& mat,
	const OpenCLRuntime& runtime
);





bool solvePCGOpenCL(
    PCGOpenCL& pcg,
	SparseMatrixOpenCL& mat,
	const OpenCLRuntime& runtime,
    // Solves mat.dKvalues * incr.ddeltaU = incr.dResidual on the device.
	ResidualIncrementOpenCL& incr,
    index_t maxIterations,
    index_t checkEvery,
    scalar tolerance);
