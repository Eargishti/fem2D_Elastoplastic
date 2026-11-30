#include "matrixfunctions.hpp"
#include "query.hpp"
#include "types.hpp"
#include <CL/cl.h>
#include <cstddef>
#include <new>
#include <limits>

int min_work_group_size = 256;


//clBuildProgram(program, 1, &device, "-DUSE_DOUBLE", NULL, NULL);



static const char* PCG_KernelSource = R"CLC(
	#ifdef USE_DOUBLE
	
	#pragma OPENCL EXTENSION cl_khr_fp64 : enable
	typedef double scalar;
	#define SCALAR_C(x) x
	
	#else
	
	typedef float scalar;
	#define SCALAR_C(x) x##f
	
	#endif
    )CLC" 
    KERNEL_TYPES
    PCG_FLAG_DEFINITIONS
    R"CLC(


typedef uint PCGFlag;

#define FLAG_TERMINAL (FLAG_PAP_FAILED | FLAG_RELATIVE_RESIDUAL_CONVERGED | FLAG_RHO_FAILED)

inline PCGFlag pcg_conditions(scalar pAp, scalar r2, scalar b2,
                             scalar tolerance, scalar rho)
{
    PCGFlag flags = FLAG_VALUE_SET;
    if (!isfinite(r2) || !isfinite(b2) || r2 < (scalar)0 || b2 < (scalar)0)
        return flags | FLAG_RHO_FAILED;

    // Equivalent to ||r|| / ||b|| <= tolerance; use an absolute norm
    // when ||b|| <= 1e-20. Check convergence before a zero-rho breakdown.
    const scalar normalization2 = b2 > (scalar)1e-40 ? b2 : (scalar)1;
    if (r2 <= normalization2 * tolerance * tolerance)
        return flags | FLAG_RELATIVE_RESIDUAL_CONVERGED;

    if (!isfinite(pAp) || pAp <= (scalar)0)
        flags |= FLAG_PAP_FAILED;
    if (!isfinite(rho) || rho <= (scalar)0 || fabs(rho) < (scalar)1e-30)
        flags |= FLAG_RHO_FAILED;
    return flags;
}


/*
    y = A*x

    One work-item processes one matrix row.
*/
__kernel void csr_spmv(
    const index_t n,
    __global const index_t* row_ptr,
    __global const index_t* col_idx,
    __global const scalar* values,
    __global const scalar* x,
    __global scalar* y)
{
    size_t row = get_global_id(0);

    if (row >= (size_t) n)
        return;

    scalar sum = 0.0f;

    index_t begin = row_ptr[row];
    index_t end   = row_ptr[row + 1];

    for (index_t j = begin; j < end; ++j)
        sum += values[j] * x[col_idx[j]];

    y[row] = sum;
}


/*
    Construct the Jacobi preconditioner

        M^{-1}_{ii} = 1 / A_{ii}

    directly from the CSR matrix.
*/
__kernel void build_inverse_diagonal(
    const index_t n,
    __global const index_t* row_ptr,
    __global const index_t* col_idx,
    __global const scalar* values,
    __global scalar* inv_diag)
{
    size_t row = get_global_id(0);

    if (row >= (size_t) n)
        return;

    scalar diagonal = 0.0f;

    index_t begin = row_ptr[row];
    index_t end   = row_ptr[row + 1];

    for (index_t j = begin; j < end; ++j) {
        if (col_idx[j] == row) {
            diagonal = values[j];
            break;
        }
    }

    /*
        For an SPD matrix used by CG, the diagonal should
        normally be positive.

        A zero here means the matrix/preconditioner is invalid.
    */
    if (fabs(diagonal) > 1.0e-20f)
        inv_diag[row] = 1.0f / diagonal;
    else
        inv_diag[row] = 0.0f;
}


/*
    r = b - A*x
*/
__kernel void calculate_residual(
    const index_t n,
    __global const scalar* b,
    __global const scalar* Ax,
    __global scalar* r)
{
    size_t i = get_global_id(0);

    if (i >= (size_t) n)
        return;

    r[i] = b[i] - Ax[i];
}


/*
    Jacobi preconditioner:

        z = M^{-1} r
*/
__kernel void apply_jacobi(
    const index_t n,
    __global const scalar* inv_diag,
    __global const scalar* r,
    __global scalar* z)
{
    size_t i = get_global_id(0);

    if (i >= (size_t) n)
        return;

    z[i] = inv_diag[i] * r[i];
}


/*
    p = z

    Used during PCG initialization.
*/
__kernel void copy_vector(
    const index_t n,
    __global const scalar* src,
    __global scalar* dst)
{
    size_t i = get_global_id(0);

    if (i >= (size_t) n)
        return;

    dst[i] = src[i];
}


/*
    Simultaneously update

        x <- x + alpha*p
        r <- r - alpha*q

    where

        q = A*p
*/

__kernel void compute_alpha(
    __global const scalar* rho, __global const scalar* pAp,
    __global scalar* alpha, __global const scalar* r2,
    __global const scalar* b2, const scalar tolerance,
    __global PCGFlag* state)
{
    *alpha = (scalar)0;
    if (*state & FLAG_TERMINAL) return;
    *state = pcg_conditions(*pAp, *r2, *b2, tolerance, *rho);
    if (*state & FLAG_TERMINAL) return;
    *alpha = *rho / *pAp;
    if (!isfinite(*alpha)) *state |= FLAG_PAP_FAILED;
}

__kernel void compute_beta(
    __global const scalar* rhoNew, __global const scalar* rho,
    __global scalar* beta, __global const scalar* r2,
    __global const scalar* b2, const scalar tolerance,
    __global PCGFlag* state)
{
    *beta = (scalar)0;
    if (*state & FLAG_TERMINAL) return;
    *state = pcg_conditions((scalar)1, *r2, *b2, tolerance, *rhoNew);
    if (*state & FLAG_TERMINAL) return;
    *beta = *rhoNew / *rho;
    if (!isfinite(*beta)) *state |= FLAG_RHO_FAILED;
}


__kernel void update_x_r(
    const index_t n,
 //   const scalar alpha, Previous
    __global scalar* x,
    __global scalar* r,
    __global const scalar* p,
    __global const scalar* q,
	__global const scalar* alpha_buf,
    __global const PCGFlag* state)
{
    size_t i = get_global_id(0);

    if (i >= (size_t) n || (*state & FLAG_TERMINAL))
        return;
	const scalar alpha = *alpha_buf; 
    x[i] += alpha * p[i];
    r[i] -= alpha * q[i];
}


/*
    p <- z + beta*p
*/

__kernel void update_p(
    const index_t n,
    //const scalar beta,
    __global const scalar* z,
    __global scalar* p,
	__global const scalar* beta_buf,
    __global const PCGFlag* state)
{
    size_t i = get_global_id(0);

    if (i >= (size_t) n || (*state & FLAG_TERMINAL))
        return;

	const scalar beta = *beta_buf;
    p[i] = z[i] + beta * p[i];
}
__kernel void rho_rho_new(
	__global scalar* rho,
	__global const scalar* rhoNew){
	if(get_global_id(0) == 0){

	*rho = *(rhoNew);
	};


};



/*
    Parallel dot-product reduction.

    Each workgroup produces one partial sum.

    Partial sums are reduced to a single scalar on the device.
*/

//dot product partial is the exact same as L2NormPartial but with a, b instead of x
__kernel void dot_product_partial(
    const index_t n,
    __global const scalar* a,
    __global const scalar* b,
    __global scalar* partial,
    __local scalar* scratch)
{
    size_t gid = get_global_id(0);
    size_t lid = get_local_id(0);

    size_t local_size = get_local_size(0);

    scalar value = SCALAR_C(0.0);

    if (gid < (size_t) n)
        value = a[gid] * b[gid];

    scratch[lid] = value;

    barrier(CLK_LOCAL_MEM_FENCE);

    /*
        Tree reduction inside the workgroup.
    */
    for (size_t offset = local_size / 2;
         offset > 0;
         offset >>= 1)
    {
        if (lid < offset)
            scratch[lid] += scratch[lid + offset];

        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lid == 0)
        partial[get_group_id(0)] = scratch[0];
}

__kernel void reduce_sum_partial(
    const index_t n,

    __global const scalar* input,
    __global scalar* output,

    __local scalar* scratch)
{
    const size_t gid =
        get_global_id(0);

    const size_t lid =
        get_local_id(0);

    const size_t local_size =
        get_local_size(0);

    scalar value =
        (scalar)0;

    if (gid < (size_t)n)
    {
        value =
            input[gid];
    }

    scratch[lid] =
        value;

    barrier(
        CLK_LOCAL_MEM_FENCE
    );

    for (
        size_t offset =
            local_size / 2;

        offset > 0;

        offset >>= 1
    )
    {
        if (lid < offset)
        {
            scratch[lid] +=
                scratch[
                    lid + offset
                ];
        }

        barrier(
            CLK_LOCAL_MEM_FENCE
        );
    }

    if (lid == 0)
    {
        output[
            get_group_id(0)
        ] =
            scratch[0];
    }
}

// one work item kernels:
__kernel void square_root(
    __global const scalar* input,
    __global scalar* output){

		*output = sqrt(*input);

};

__kernel void divide(
	__global const scalar* numerator,
	__global const scalar* denominator,
	__global scalar* output){

		*output = (*numerator) / fmax(*denominator, (scalar)1e-12);

}

__kernel void pcg_set_single_flag(
    __global const scalar* pAp,
    __global const scalar* RNormSquared,
    __global const scalar* BNormSquared,
    const scalar tolerance,
    __global const scalar* rho,
    __global PCGFlag* global_flags,
    __global const PCGFlag* state)
{
    global_flags[0] = (*state & FLAG_TERMINAL) ? *state :
        pcg_conditions(*pAp, *RNormSquared, *BNormSquared, tolerance, *rho);

};



#ifdef PCG_USE_SVM_ATOMICS
__kernel void pcg_set_single_flag_atomics(
    __global const scalar* pAp,
    __global const scalar* RNormSquared,
    __global const scalar* BNormSquared,
    const scalar tolerance,
    __global const scalar* rho,
    __global volatile atomic_uint* global_flags,
    __global const PCGFlag* state)
{
    const PCGFlag element_flag = (*state & FLAG_TERMINAL) ? *state :
        pcg_conditions(*pAp, *RNormSquared, *BNormSquared, tolerance, *rho);

    atomic_store_explicit(
        &global_flags[0],
        element_flag,
        memory_order_release,
        memory_scope_all_svm_devices
    );

};
#endif

// The same reduction handles the original vector and nonnegative partial maxima.
__kernel void max_abs_partial(
    const index_t n, __global const scalar* input,
    __global scalar* output, __local scalar* scratch)
{
    const size_t gid = get_global_id(0);
    const size_t lid = get_local_id(0);
    scalar value = gid < (size_t)n ? fabs(input[gid]) : (scalar)0;
    // Preserve invalid input as an infinite diagnostic rather than hiding NaNs.
    scratch[lid] = isfinite(value) ? value : (scalar)INFINITY;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (size_t offset = get_local_size(0) / 2; offset > 0; offset >>= 1) {
        if (lid < offset) scratch[lid] = fmax(scratch[lid], scratch[lid + offset]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) output[get_group_id(0)] = scratch[0];
}



)CLC";



static const char* csr_sdd_pilot_jacobi_iteration= R"CLC(

	#ifdef USE_DOUBLE
	
	#pragma OPENCL EXTENSION cl_khr_fp64 : enable
	typedef double scalar;
	#define SCALAR_C(x) x
	
	#else
	
	typedef float scalar;
	#define SCALAR_C(x) x##f
	
	#endif
    )CLC" 
    KERNEL_TYPES 
    R"CLC(





__kernel void csr_sdd_iteration(  const index_t num_rows,  __global const index_t* row_ptr,  __global const index_t* col_idx,  __global const scalar* values,  __global const scalar* b,  __global const scalar* x_old,  __global scalar* x_new) { 


 	index_t row = get_global_id(0);  
   if (row >= num_rows) return; 
 	index_t row_start = row_ptr[row]; 
 	index_t row_end = row_ptr[row + 1]; 
 	scalar diag = 0.0f; 
 	scalar sum = 0.0f; 
 	// Evaluate the row-wise inner product equation 
 	for (index_t i = row_start; i < row_end; ++i) { 
 		index_t col = col_idx[i]; 
 		scalar val = values[i]; 
 		if (col == row) { 
 			diag = val; 
 		} else { 
 			sum += val * x_old[col]; 
 		} 
 	} 
 	
 	// Parallel update of the unknowns 
 	if (diag != 0.0f) { 
 		x_new[row] = (b[row] - sum) / diag; 
 	} else { 
 		x_new[row] = x_old[row]; 
 	} 
} 


)CLC";



ContextDevice CreateContextDevice(){
	cl_context context;
	std::ifstream ConfigFile;
	std::string temp_string;
    cl_uint numPlatforms = 0;
    PlatFormDevice<cl_uint> MyPlatFormDeivceObject;
	
	ConfigFile.open("config.txt");
	ConfigFile >> temp_string;
	ConfigFile >> temp_string;
	ConfigFile >> MyPlatFormDeivceObject.Platform;
	ConfigFile >> temp_string;

	ConfigFile >> temp_string;
	ConfigFile >> MyPlatFormDeivceObject.Device;
    if (!ConfigFile) {
        throw std::runtime_error("Cannot read platform/device selection from config.txt.");
    }

	std::cout << "CreateContextDevice chose Platform " << MyPlatFormDeivceObject.Platform << ", Device " << MyPlatFormDeivceObject.Device << std::endl;

    cl_int err;

   CHECK(clGetPlatformIDs(0, NULL, &numPlatforms), "clGetPlatformIDs count");

   std::vector<cl_platform_id> platforms(numPlatforms);
   if (MyPlatFormDeivceObject.Platform >= numPlatforms)
       throw std::runtime_error("Configured OpenCL platform is out of range.");

	checkOpenCLError(
	    clGetPlatformIDs(numPlatforms, platforms.data(), nullptr),
	    "clGetPlatformIDs list"
	);

    cl_uint numDevices = 0;

	checkOpenCLError(clGetDeviceIDs(platforms[MyPlatFormDeivceObject.Platform],CL_DEVICE_TYPE_ALL,0,NULL,&numDevices), "clGetDeviceIDs in CreateContext");
    std::vector<cl_device_id> devices(numDevices);
    if (MyPlatFormDeivceObject.Device >= numDevices) {
        throw std::runtime_error("Configured OpenCL device is out of range.");
    }

	checkOpenCLError(clGetDeviceIDs(platforms[MyPlatFormDeivceObject.Platform],CL_DEVICE_TYPE_ALL,numDevices,devices.data(),NULL), "clGetDeviceIDs in CreateContext");
	MyPlatFormDeivceObject.ChosenDevice = devices[MyPlatFormDeivceObject.Device];
	MyPlatFormDeivceObject.ChosenPlatform = platforms[MyPlatFormDeivceObject.Platform];


	cl_context_properties properties[] = {
		CL_CONTEXT_PLATFORM, (cl_context_properties) MyPlatFormDeivceObject.ChosenPlatform,
		0
	};
	cl_device_id device = MyPlatFormDeivceObject.ChosenDevice;

	context = clCreateContext(properties, 1, &device, nullptr, nullptr, &err);
	CHECK(err, "clCreateContext from CreateContextDevice");

    return {context, device};
};

void KernelInfoLogger(const cl_kernel kernel, const cl_device_id device, const char* kernelname){
	std::ofstream workGroupSizeInfo;
	size_t preferred_work_group_multiple;

	workGroupSizeInfo.open(_work_group_size_info_str, std::ios_base::app);
	clGetKernelWorkGroupInfo(kernel, device, CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE, sizeof(size_t), &preferred_work_group_multiple, nullptr);
	workGroupSizeInfo << kernelname << "CL_KERNEL_PREFFERED_WORK_GROUP_SIZE_MULTIPLE: " << preferred_work_group_multiple << "\n";
};


OpenCLRuntime InitializeOpenCL(){
    cl_int err;
	ContextDevice cd = CreateContextDevice();
	cl_context context = cd.Context;
	cl_device_id device = cd.Device;
    size_t maxWorkGroupSize = 0;
    err = clGetDeviceInfo(
        device,
        CL_DEVICE_MAX_WORK_GROUP_SIZE,
        sizeof(size_t),
        &maxWorkGroupSize,
        nullptr);
    checkOpenCLError(
        err,
        "clGetDeviceInfo(CL_DEVICE_MAX_WORK_GROUP_SIZE)");
	
	size_t maxWorkItemSizes[3];

	std::ofstream workGroupSizeInfo;

	workGroupSizeInfo.open(_work_group_size_info_str, std::ios_base::out);
	workGroupSizeInfo << "selected device CL_DEVICE_MAX_GROUP_SIZE: " << maxWorkGroupSize << "\n";

	for (int i : {0,1,2})
	workGroupSizeInfo << "selected device CL_DEVICE_MAX_WORK_ITEM_SIZE[" << i << "]: "<< maxWorkItemSizes[i]<< "\n";

    err = clGetDeviceInfo(
        device,
        CL_DEVICE_MAX_WORK_ITEM_SIZES,
        sizeof(size_t),
        &maxWorkGroupSize,
        nullptr);

	

	#if CL_TARGET_OPENCL_VERSION >= 200
	cl_queue_properties props[] = { CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0 };
	cl_command_queue queue = clCreateCommandQueueWithProperties(context, device, props, &err);
	CHECK(err, "cl_command_queue in InitializeOpenCL");
	#else
	cl_command_queue queue = clCreateCommandQueue(context, device, CL_QUEUE_PROFILING_ENABLE, &err);
	CHECK(err, "cl_command_queue in InitializeOpenCL");
	#endif
	return {context, device, queue, {}};

};


static void BuildPCGProgram(cl_program program, const OpenCLRuntime& runtime, bool atomics)
{
    std::string options = FEM_OPENCL_BUILD_OPTIONS;
    if (atomics) {
        cl_version version = 0;
        const cl_int status = clGetDeviceInfo(runtime.device, CL_DEVICE_NUMERIC_VERSION,
                                              sizeof(version), &version, nullptr);
        options += status == CL_SUCCESS && CL_VERSION_MAJOR(version) >= 3
            ? " -cl-std=CL3.0" : " -cl-std=CL2.0";
        options += " -DPCG_USE_SVM_ATOMICS";
    } else {
        options += " -cl-std=CL1.2";
    }
    const cl_int status = clBuildProgram(program, 1, &runtime.device,
                                         options.c_str(), nullptr, nullptr);
    if (status != CL_SUCCESS) {
        size_t bytes = 0;
        clGetProgramBuildInfo(program, runtime.device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &bytes);
        std::vector<char> log(bytes + 1, '\0');
        clGetProgramBuildInfo(program, runtime.device, CL_PROGRAM_BUILD_LOG, bytes, log.data(), nullptr);
        std::cerr << "PCG/reduction OpenCL build log:\n" << log.data() << '\n';
    }
    checkOpenCLError(status, "clBuildProgram(PCG/reduction)");
}

void ReductionOpenCL::CreateKernels(){
	this->kL2NormPartial =
    clCreateKernel(
        this->program,
        //"L2NormPartial",
		"dot_product_partial",
        &err
    );
	

checkOpenCLError(
    err,
    "clCreateKernel(dot_product_partial)"
);

this->kReduceSum =
    clCreateKernel(
        this->program,
        "reduce_sum_partial",
        &err
    );

checkOpenCLError(
    err,
    "clCreateKernel(reduce_sum_partial)"
);

this->kSqrt =
    clCreateKernel(
        this->program,
        "square_root",
        &err
    );

checkOpenCLError(
    err,
    "clCreateKernel(square_root)"
);

this->kDivide =
    clCreateKernel(
        this->program,
        "divide",
        &err
    );

checkOpenCLError(
    err,
    "clCreateKernel(divide)"
);

this->kMaxAbsPartial = clCreateKernel(this->program, "max_abs_partial", &err);
checkOpenCLError(err, "clCreateKernel(max_abs_partial)");

};


void ReductionOpenCL::InitializeBuffers(const OpenCLRuntime& runtime){
	this->localSize = chooseLocalSize(runtime.device); 
	this->reductionCapacity =
	    (numDofs + localSize - 1 ) / localSize;

this->dReductionA =
    clCreateBuffer(
        runtime.context,
        CL_MEM_READ_WRITE,
        this->reductionCapacity
            * sizeof(scalar),
        nullptr,
        &err
    );

checkOpenCLError(
    err,
    "clCreateBuffer(reductionA)"
);


this->dReductionB =
    clCreateBuffer(
        runtime.context,
        CL_MEM_READ_WRITE,
        this->reductionCapacity
            * sizeof(scalar),
        nullptr,
        &err
    );

checkOpenCLError(
    err,
    "clCreateBuffer(reductionB)"
);


};


void ReductionOpenCL::SetPersistentKernelArgs(const OpenCLRuntime&){

	index_t N = static_cast<index_t>(this->numDofs);
	const size_t currentLocalSize = this->localSize;
    checkOpenCLError(
        clSetKernelArg(
            this->kL2NormPartial,
            0,
            sizeof(index_t),
            &N
        ),
        "L2 partial N"
    );


    checkOpenCLError(
        clSetKernelArg(
            this->kL2NormPartial,
            3,
            sizeof(cl_mem),
            &this->dReductionA
        ),
        "L2 partial result"
    );

    checkOpenCLError(
        clSetKernelArg(
            this->kL2NormPartial,
            4,
            localSize * sizeof(scalar),
            nullptr
        ),
        "L2 partial scratch"
    );

    checkOpenCLError(
        clSetKernelArg(
            this->kReduceSum,
            3,
            currentLocalSize
                * sizeof(scalar),
            nullptr
        ),
        "ReduceSum scratch"
    );

};


ReductionOpenCL::ReductionOpenCL(const OpenCLRuntime &runtime, index_t nDofs){
    if (nDofs <= 0) throw std::invalid_argument("Reduction size must be positive.");
    const char* source = PCG_KernelSource;
	this->numDofs = static_cast<size_t>(nDofs);
		this->program = clCreateProgramWithSource(
				runtime.context,
				1,
				&source,
				nullptr,
				&err
		);
		checkOpenCLError(err, "clCreateProgramWithSource (ReductNorm)");
		BuildPCGProgram(this->program, runtime, false);
		this->CreateKernels();
		this->InitializeBuffers(runtime);
		this->SetPersistentKernelArgs(runtime);
};



void ReductionOpenCL::DeviceL2Norm (const  OpenCLRuntime& runtime, cl_mem dX, cl_mem result)
{
    size_t currentN = this->numDofs; 
	
    size_t numGroups = this->reductionCapacity;
	const size_t currentLocalSize = localSize;

    size_t globalSize =
        numGroups
        *
        currentLocalSize;


    //const index_t n,
    //__global const scalar* a,
    //__global const scalar* b,
    //__global scalar* partial,
    //__local scalar* scratch)


    checkOpenCLError(
        clSetKernelArg(
            this->kL2NormPartial,
            1,
            sizeof(cl_mem),
            &dX
        ),
        "L2 partial scalar *a"
    );

    checkOpenCLError(
        clSetKernelArg(
            this->kL2NormPartial,
            2,
            sizeof(cl_mem),
            &dX
        ),
        "L2 partial scalar *b"
    );

    checkOpenCLError(
        clEnqueueNDRangeKernel(
            runtime.queue,
            this->kL2NormPartial,
            1,
            nullptr,
            &globalSize,
            &currentLocalSize,
            0,
            nullptr,
            nullptr
        ),
        "L2NormPartial"
    );


    // ========================================================
    // Repeatedly reduce partial sums
    // ========================================================

    cl_mem input =
        this->dReductionA;

    cl_mem output =
        this->dReductionB;

    currentN =
        numGroups;

    while (currentN > 1)
    {
        numGroups =
            (
                currentN
                +
                currentLocalSize - 1
            )
            /
            currentLocalSize;

        globalSize =
            numGroups
            *
            currentLocalSize;

        index_t reductionN =
            static_cast<index_t>(
                currentN
            );

        checkOpenCLError(
            clSetKernelArg(
                this->kReduceSum,
                1,
                sizeof(cl_mem),
                &input
            ),
            "ReduceSum input"
        );

        checkOpenCLError(
            clSetKernelArg(
                this->kReduceSum,
                2,
                sizeof(cl_mem),
                &output
            ),
            "ReduceSum output"
        );

		//arg 3 is const

        checkOpenCLError(
            clSetKernelArg(
                this->kReduceSum,
                0,
                sizeof(index_t),
                &reductionN
            ),
            "ReduceSum N"
        );

        checkOpenCLError(
            clEnqueueNDRangeKernel(
                runtime.queue,
                this->kReduceSum,
                1,
                nullptr,
                &globalSize,
                &currentLocalSize,
                0,
                nullptr,
                nullptr
            ),
            "ReduceSum"
        );

        currentN =
            numGroups;

        std::swap(
            input,
            output
        );
    }

    // ========================================================
    // Read exactly ONE scalar
    // ========================================================

    checkOpenCLError(
        clSetKernelArg(
            this->kSqrt,
            0,
            sizeof(cl_mem),
            &input
        ),
        "kSqrt input"
    );

    checkOpenCLError(
        clSetKernelArg(
            this->kSqrt,
            1,
            sizeof(cl_mem),
            &result
        ),
        "kSqrt output"
    );
	const size_t sqrt_size_local = 1;
	const size_t sqrt_size_global = 1;

        checkOpenCLError(
            clEnqueueNDRangeKernel(
                runtime.queue,
                this->kSqrt,
                1,
                nullptr,
                &sqrt_size_local,
                &sqrt_size_global,
                0,
                nullptr,
                nullptr
            ),
            "kSqrt"
        );

}

void ReductionOpenCL::DeviceL2Norm(const OpenCLRuntime& runtime, cl_mem dX, scalar* hostResult, cl_mem result) {
    
    this->DeviceL2Norm(runtime, dX, result); 

    cl_event readEvent = nullptr;

	checkOpenCLError(
	    clEnqueueReadBuffer(
	        runtime.queue,
	        result,
	        CL_FALSE,
	        0,
	        sizeof(scalar),
	        hostResult,
	        0,
	        nullptr,
	        &readEvent
	    ),
	    "clEnqueueReadBuffer failed"
	);
	
	checkOpenCLError(
	    clWaitForEvents(1, &readEvent),
	    "Waiting for L2 norm read failed"
	);
	
	clReleaseEvent(readEvent);



}

void ReductionOpenCL::DeviceL2Norm(const OpenCLRuntime& runtime, cl_mem dX, scalar* hostResult)
{
    cl_mem result = clCreateBuffer(runtime.context, CL_MEM_READ_WRITE, sizeof(scalar), nullptr, &err);
    checkOpenCLError(err, "Create temporary norm result");
    DeviceL2Norm(runtime, dX, hostResult, result);
    clReleaseMemObject(result);
}

void ReductionOpenCL::DeviceMaxAbs(const OpenCLRuntime& runtime, cl_mem dX, cl_mem result)
{
    index_t count = static_cast<index_t>(numDofs);
    cl_mem input = dX;
    cl_mem scratchOutput = dReductionA;
    do {
        const size_t globalSize = roundUp(static_cast<size_t>(count), localSize);
        const index_t nextCount = static_cast<index_t>(globalSize / localSize);
        cl_mem output = nextCount == 1 ? result : scratchOutput;
        checkOpenCLError(clSetKernelArg(kMaxAbsPartial, 0, sizeof(index_t), &count), "MaxAbs count");
        checkOpenCLError(clSetKernelArg(kMaxAbsPartial, 1, sizeof(cl_mem), &input), "MaxAbs input");
        checkOpenCLError(clSetKernelArg(kMaxAbsPartial, 2, sizeof(cl_mem), &output), "MaxAbs output");
        checkOpenCLError(clSetKernelArg(kMaxAbsPartial, 3, localSize * sizeof(scalar), nullptr), "MaxAbs scratch");
        checkOpenCLError(clEnqueueNDRangeKernel(runtime.queue, kMaxAbsPartial, 1, nullptr,
                            &globalSize, &localSize, 0, nullptr, nullptr), "max_abs_partial");
        input = output;
        scratchOutput = output == dReductionA ? dReductionB : dReductionA;
        count = nextCount;
    } while (count > 1);
}

void ReductionOpenCL::DeviceMaxAbs(const OpenCLRuntime& runtime, cl_mem dX,
                                  scalar* hostResult, cl_mem result)
{
    DeviceMaxAbs(runtime, dX, result);
    checkOpenCLError(clEnqueueReadBuffer(runtime.queue, result, CL_TRUE, 0,
                        sizeof(scalar), hostResult, 0, nullptr, nullptr), "Read maximum displacement");
}

ReductionOpenCL::~ReductionOpenCL()
{
    for (cl_kernel kernel : {kL2NormPartial, kReduceSum, kSqrt, kDivide, kMaxAbsPartial})
        if (kernel) clReleaseKernel(kernel);
    for (cl_mem buffer : {dReductionA, dReductionB})
        if (buffer) clReleaseMemObject(buffer);
    if (program) clReleaseProgram(program);
}

NormResidualScalars::~NormResidualScalars()
{
    for (cl_mem buffer : {numerator, denominator, dfullForceNorm, dresidualNorm,
                          drelativeResidual, dDisplacementCorrection, dMaxDisplacement})
        if (buffer) clReleaseMemObject(buffer);
}





void NormResidualScalars::RelativeIncrementNorm(const OpenCLRuntime& runtime, cl_mem ddeltaU, cl_mem dU, cl_mem result){

	this->m_reduction.DeviceL2Norm(runtime, ddeltaU, numerator);
	this->m_reduction.DeviceL2Norm(runtime, dU, denominator);
    checkOpenCLError(clSetKernelArg(m_reduction.kDivide, 0, sizeof(cl_mem), &numerator),
                     "RelativeIncrementNorm numerator");
    checkOpenCLError(clSetKernelArg(m_reduction.kDivide, 1, sizeof(cl_mem), &denominator),
                     "RelativeIncrementNorm denominator");
    checkOpenCLError(
        clSetKernelArg(
            this->m_reduction.kDivide,
            2,
            sizeof(cl_mem),
			&result
        ),
        "kDivide result "
    );

	
	size_t num_divisions = 1;
     checkOpenCLError(
         clEnqueueNDRangeKernel(
             runtime.queue,
             this->m_reduction.kDivide,
             1,
             nullptr,
             &num_divisions,
             &num_divisions,
             0,
             nullptr,
             nullptr
         ),
         "kDivide Execute"
     );


};







// ============================================================================
// RUNTIME OPENCL ERROR DIAGNOSTIC DICTIONARY
// ============================================================================
const char* getOpenCLErrorString(cl_int error) {
switch(error){
case CL_SUCCESS: return "Success";
case CL_DEVICE_NOT_FOUND: return "Device not found";
case CL_DEVICE_NOT_AVAILABLE: return "Device not available";
case CL_COMPILER_NOT_AVAILABLE: return "Compiler not available";
case CL_MEM_OBJECT_ALLOCATION_FAILURE: return "Memory object allocation failure";
case CL_OUT_OF_RESOURCES: return "Out of resources";
case CL_OUT_OF_HOST_MEMORY: return "Out of host memory";
case CL_PROFILING_INFO_NOT_AVAILABLE: return "Profiling info not available";
case CL_MEM_COPY_OVERLAP: return "Mem copy overlap";
case CL_IMAGE_FORMAT_MISMATCH: return "Image format mismatch";
case CL_IMAGE_FORMAT_NOT_SUPPORTED: return "Image format not supported";
case CL_BUILD_PROGRAM_FAILURE: return "Build program failure";
case CL_MAP_FAILURE: return "Map failure";
case CL_INVALID_VALUE: return "Invalid value";
case CL_INVALID_DEVICE_TYPE: return "Invalid device type";
case CL_INVALID_PLATFORM: return "Invalid platform";
case CL_INVALID_DEVICE: return "Invalid device";
case CL_INVALID_CONTEXT: return "Invalid context";
case CL_INVALID_QUEUE_PROPERTIES: return "Invalid queue properties";
case CL_INVALID_COMMAND_QUEUE: return "Invalid command queue";
case CL_INVALID_HOST_PTR: return "Invalid host ptr";
case CL_INVALID_MEM_OBJECT: return "Invalid mem object";
case CL_INVALID_IMAGE_FORMAT_DESCRIPTOR: return "Invalid image format descriptor";
case CL_INVALID_IMAGE_SIZE: return "Invalid image size";
case CL_INVALID_SAMPLER: return "Invalid sampler";
case CL_INVALID_BINARY: return "Invalid binary";
case CL_INVALID_BUILD_OPTIONS: return "Invalid build options";
case CL_INVALID_PROGRAM: return "Invalid program";
case CL_INVALID_PROGRAM_EXECUTABLE: return "Invalid program executable";
case CL_INVALID_KERNEL_NAME: return "Invalid kernel name";
case CL_INVALID_KERNEL_DEFINITION: return "Invalid kernel definition";
case CL_INVALID_KERNEL: return "Invalid kernel";
case CL_INVALID_ARG_INDEX: return "Invalid arg index";
case CL_INVALID_ARG_VALUE: return "Invalid arg value";
case CL_INVALID_ARG_SIZE: return "Invalid arg size";
case CL_INVALID_KERNEL_ARGS: return "Invalid kernel args";
case CL_INVALID_WORK_DIMENSION: return "Invalid work dimension";
case CL_INVALID_WORK_GROUP_SIZE: return "Invalid work group size";
case CL_INVALID_WORK_ITEM_SIZE: return "Invalid work item size";
case CL_INVALID_GLOBAL_OFFSET: return "Invalid global offset";
case CL_INVALID_EVENT_WAIT_LIST: return "Invalid event wait list";
case CL_INVALID_EVENT: return "Invalid event";
case CL_INVALID_OPERATION: return "Invalid operation";
case CL_INVALID_GL_OBJECT: return "Invalid GL object";
case CL_INVALID_BUFFER_SIZE: return "Invalid buffer size";
case CL_INVALID_MIP_LEVEL: return "Invalid mip level";
default: return "Unknown OpenCL status code error";
}
}

void checkOpenCLError(cl_int err, const std::string& operation) {
if (err != CL_SUCCESS) {
std::cerr << "[CRITICAL API ERROR] Failure during: " << operation
<< " -> " << getOpenCLErrorString(err) << " (Code: " << err << ")\n";
exit(EXIT_FAILURE);
}
}

// ============================================================================
// MAIN COMPRESSED SPARSE ROW ITERATIVE SOLVER ROUTINE
// ============================================================================
bool solve_csr_sdd_opencl_pilot(index_t num_rows,const std::vector<index_t>& host_row_ptr,const std::vector<index_t>& host_col_idx,const std::vector<scalar>& host_values,const std::vector<scalar>& host_b,std::vector<scalar>& host_x,index_t max_iterations,scalar tolerance)
{
	cl_int err;
	
   PlatFormDevice<cl_uint> MyPlatFormDeviceObject;
   MyPlatFormDeviceObject = QueryPlatFormDevice();
   cl_device_id device = MyPlatFormDeviceObject.ChosenDevice;
   cl_platform_id platform = MyPlatFormDeviceObject.ChosenPlatform;
	
	cl_context_properties properties[] = {
		CL_CONTEXT_PLATFORM, (cl_context_properties)platform,
		0
	};

	cl_context context = clCreateContext(properties, 1, &device, nullptr, nullptr, &err);
	checkOpenCLError(err, "clCreateContext instantiation");
	
	#if CL_TARGET_OPENCL_VERSION >= 200
	cl_command_queue queue = clCreateCommandQueueWithProperties(context, device, nullptr, &err);
	checkOpenCLError(err, "clCreateCommandQueue deployment");
	#else
	cl_command_queue queue = clCreateCommandQueue(context, device, 0, &err);
	#endif
	
	cl_program program = clCreateProgramWithSource(context, 1, &csr_sdd_pilot_jacobi_iteration, nullptr, &err);
	checkOpenCLError(err, "clCreateProgramWithSource validation");

        err = clBuildProgram(program,1,&device,FEM_OPENCL_BUILD_OPTIONS,nullptr,nullptr);
	if (err == CL_BUILD_PROGRAM_FAILURE) {
	size_t log_size;
	clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_size);
	std::vector<char> log(log_size);
	clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, log_size, log.data(), nullptr);
	std::cerr << "\n[COMPILER LOG ERROR] Compilation compilation stack trace:\n" << log.data() << "\n";
	return false;
	}
	checkOpenCLError(err, "clBuildProgram compile");
	// 6. Bind Kernel Handles
	cl_kernel kernel = clCreateKernel(program, "csr_sdd_iteration", &err);
	checkOpenCLError(err, "clCreateKernel allocation");
	// 7. Establish Native Device VRAM Memory Buffers
	size_t bytes_row_ptr = (num_rows + 1) * sizeof(index_t);
	size_t bytes_col_idx = host_col_idx.size() * sizeof(index_t);
	size_t bytes_values = host_values.size() * sizeof(scalar);
	size_t bytes_vector = num_rows * sizeof(scalar);
	cl_mem dev_row_ptr = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, bytes_row_ptr, (void*)host_row_ptr.data(), &err);
	checkOpenCLError(err, "clCreateBuffer (dev_row_ptr)");
	cl_mem dev_col_idx = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, bytes_col_idx, (void*)host_col_idx.data(), &err);
	checkOpenCLError(err, "clCreateBuffer (dev_col_idx)");
	cl_mem dev_values = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, bytes_values, (void*)host_values.data(), &err);
	checkOpenCLError(err, "clCreateBuffer (dev_values)");
	cl_mem dev_b = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, bytes_vector, (void*)host_b.data(), &err);
	checkOpenCLError(err, "clCreateBuffer (dev_b)");
	cl_mem dev_x_old = clCreateBuffer(context, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, bytes_vector, (void*)host_x.data(), &err);
	checkOpenCLError(err, "clCreateBuffer (dev_x_old)");
	cl_mem dev_x_new = clCreateBuffer(context, CL_MEM_READ_WRITE, bytes_vector, nullptr, &err);
	checkOpenCLError(err, "clCreateBuffer (dev_x_new)");
	// 8. Bind Constant Kernel Arguments
	err = clSetKernelArg(kernel, 0, sizeof(index_t), &num_rows);
	err |= clSetKernelArg(kernel, 1, sizeof(cl_mem), &dev_row_ptr);
	err |= clSetKernelArg(kernel, 2, sizeof(cl_mem), &dev_col_idx);
	err |= clSetKernelArg(kernel, 3, sizeof(cl_mem), &dev_values);
	err |= clSetKernelArg(kernel, 4, sizeof(cl_mem), &dev_b);
	checkOpenCLError(err, "clSetKernelArg base parameters configuration");
	// 9. Process Numerical Execution Pipeline Loop
	std::vector<scalar> host_x_temp(num_rows);
	bool converged = false;
	index_t iteration = 0;
	size_t global_work_size = num_rows;
	std::cout << "[SOLVER RUN] Commencing iteration sequence loops...\n";
	while (iteration < max_iterations && !converged) {
	// Ping-pong buffers back and forth to keep processing logic on device without extra copies
	cl_mem current_x_old = (iteration % 2 == 0) ? dev_x_old : dev_x_new;
	cl_mem current_x_new = (iteration % 2 == 0) ? dev_x_new : dev_x_old;
	err = clSetKernelArg(kernel, 5, sizeof(cl_mem), &current_x_old);
	err |= clSetKernelArg(kernel, 6, sizeof(cl_mem), &current_x_new);
	checkOpenCLError(err, "clSetKernelArg ping-pong vector configuration");
	// Enqueue execution grid over the dimensions of rows
	err = clEnqueueNDRangeKernel(queue, kernel, 1, nullptr, &global_work_size, nullptr, 0, nullptr, nullptr);
	checkOpenCLError(err, "clEnqueueNDRangeKernel invocation step");
	// Fetch vector slice data backwards to examine local numeric matrix tolerance convergence
	err = clEnqueueReadBuffer(queue, current_x_new, CL_TRUE, 0, bytes_vector, host_x_temp.data(), 0, nullptr, nullptr);
	checkOpenCLError(err, "clEnqueueReadBuffer synchronization checkpoint");
	// Compute L2 Relative Residual Norm: ||b - Ax|| / ||b||
	scalar residual_norm = 0.0f;
	scalar b_norm = 0.0f;
	for (index_t r = 0; r < num_rows; ++r) {
	scalar ax_val = 0.0f;
	for (index_t i = host_row_ptr[r]; i < host_row_ptr[r + 1]; ++i) {
	ax_val += host_values[i] * host_x_temp[host_col_idx[i]];
	}
	scalar diff = host_b[r] - ax_val;
	residual_norm += diff * diff;
	b_norm += host_b[r] * host_b[r];
	}
	residual_norm = std::sqrt(residual_norm);
	b_norm = std::sqrt(b_norm);
	scalar relative_residual = (b_norm > 0.0f) ? (residual_norm / b_norm) : residual_norm;
	if (relative_residual < tolerance) {
	converged = true;
	host_x = host_x_temp;
	std::cout << "[CONVERGED] Target hit at iteration " << iteration + 1
	<< " | Final Relative Residual L2: " << relative_residual << "\n";
	}
	iteration++;
	}
	if (!converged) {
	cl_mem final_output = (iteration % 2 == 0) ? dev_x_old : dev_x_new;
	clEnqueueReadBuffer(queue, final_output, CL_TRUE, 0, bytes_vector, host_x.data(), 0, nullptr, nullptr);
	std::cout << "[MAX ITERATIONS HIT] Routine capped out without satisfying tolerance parameters.\n";
	}
	// 10. Memory Reclamation and Asset Deallocation
	clReleaseMemObject(dev_row_ptr);
	clReleaseMemObject(dev_col_idx);
	clReleaseMemObject(dev_values);
	clReleaseMemObject(dev_b);
	clReleaseMemObject(dev_x_old);
	clReleaseMemObject(dev_x_new);
	clReleaseKernel(kernel);
	clReleaseProgram(program);
	clReleaseCommandQueue(queue);
	clReleaseContext(context);
	return converged;
}


// ------------------------------------------------------------
// OpenCL kernels
// ------------------------------------------------------------


void SVMTypeSpecificFlagAllocate(const OpenCLRuntime& runtime, cl_svm_mem_flags initflags, PCGFlagCallBackHandler& flagHandler){
    if (flagHandler.num_pcg_flags <= 0)
        throw std::invalid_argument("PCG flag count must be positive.");
    const size_t bytes = static_cast<size_t>(flagHandler.num_pcg_flags) * sizeof(PCGFlag);
    const bool atomics = flagHandler.selectedSVM == SVMType::FINE_GRAIN_BUFFER_ATOMICS ||
                         flagHandler.selectedSVM == SVMType::FINE_GRAIN_SYSTEM_ATOMICS;

    switch (flagHandler.selectedSVM) {
    case SVMType::COARSE_GRAIN_BUFFER:
    case SVMType::FINE_GRAIN_BUFFER:
    case SVMType::FINE_GRAIN_BUFFER_ATOMICS: {
        // Allocation flags are CL_MEM_*, not CL_DEVICE_SVM_* capabilities.
        initflags &= ~(CL_MEM_SVM_FINE_GRAIN_BUFFER | CL_MEM_SVM_ATOMICS);
        if (flagHandler.selectedSVM != SVMType::COARSE_GRAIN_BUFFER)
            initflags |= CL_MEM_SVM_FINE_GRAIN_BUFFER;
        if (atomics) initflags |= CL_MEM_SVM_ATOMICS;
        void* memory = clSVMAlloc(runtime.context, initflags, bytes, alignof(AtomicPCGFlag));
        if (!memory) throw std::bad_alloc();
        if (atomics) {
            auto* flags = static_cast<AtomicPCGFlag*>(memory);
            for (index_t i = 0; i < flagHandler.num_pcg_flags; ++i)
                new (flags + i) AtomicPCGFlag(0);
            flagHandler.device_flag_ptr = flags;
            flagHandler.host_flag_ptr = flags;
        } else {
            // Coarse-grained storage is first touched by the kernel, then mapped.
            auto* flags = static_cast<PCGFlag*>(memory);
            flagHandler.device_flag_ptr = flags;
            flagHandler.host_flag_ptr = flags;
        }
        break;
    }
    case SVMType::FINE_GRAIN_SYSTEM: {
        auto* flags = new PCGFlag[flagHandler.num_pcg_flags]{};
        flagHandler.device_flag_ptr = flags;
        flagHandler.host_flag_ptr = flags;
        break;
    }
    case SVMType::FINE_GRAIN_SYSTEM_ATOMICS: {
        auto* flags = new AtomicPCGFlag[flagHandler.num_pcg_flags];
        for (index_t i = 0; i < flagHandler.num_pcg_flags; ++i)
            flags[i].store(0, std::memory_order_relaxed);
        flagHandler.device_flag_ptr = flags;
        flagHandler.host_flag_ptr = flags;
        break;
    }
    default:
        throw std::invalid_argument("No supported SVMType selected.");
    }

    flagHandler.usingSVM = true;
    flagHandler.setKernelString(atomics ? UsingAtomics::True : UsingAtomics::False);
    // System SVM pointers also use clSetKernelArgSVMPointer.
    flagHandler.setKernelArgFunction(clSetKernelArgSVMPointer);
    if (flagHandler.selectedSVM == SVMType::COARSE_GRAIN_BUFFER) {
        flagHandler.setDeviceToHostFunction(clEnqueueSVMMap);
        flagHandler.setHostToDeviceFunction(clEnqueueSVMUnmap);
    } else {
        flagHandler.setDeviceToHostFunction(clWaitForEvents);
        flagHandler.setHostToDeviceFunction(donothing);
    }
}

void AllocateFlags(const OpenCLRuntime& runtime, PCGFlagCallBackHandler& flagHandler, bool SVMDesired) {
    if (flagHandler.num_pcg_flags <= 0)
        throw std::invalid_argument("PCG flag count must be positive.");
    flagHandler.usingSVM = false;
    flagHandler.selectedSVM = SVMType::UNINITIALIZED;
    size_t bytes = sizeof(PCGFlag) * flagHandler.num_pcg_flags;
    cl_int err;

#if HAS_SVM_COMPILE_TIME

    cl_device_svm_capabilities svmCaps = 0;
    err = clGetDeviceInfo(runtime.device, CL_DEVICE_SVM_CAPABILITIES,
                          sizeof(svmCaps), &svmCaps, nullptr);
    // OpenCL 1.x devices can share the ordinary buffer implementation.
    if (err != CL_INVALID_VALUE) checkOpenCLError(err, "clGetDeviceInfo SVM");

    // Report device support even when SVM is not requested for this allocation.
	
//CL_DEVICE_NON_UNIFORM_WORK_GROUP_SUPPORT
    

    const auto printSVMSupport = [svmCaps](SVMType type, const char* name) {
        const auto requiredCaps = static_cast<cl_device_svm_capabilities>(type);
        std::cout << name << " - "
                  << ((svmCaps & requiredCaps) == requiredCaps ? "Supported" : "Not Supported")
                  << '\n';
    };
    printSVMSupport(SVMType::COARSE_GRAIN_BUFFER, "COARSE_GRAIN_BUFFER");
    printSVMSupport(SVMType::FINE_GRAIN_BUFFER, "FINE_GRAIN_BUFFER");
    printSVMSupport(SVMType::FINE_GRAIN_BUFFER_ATOMICS, "FINE_GRAIN_BUFFER_ATOMICS");
    printSVMSupport(SVMType::FINE_GRAIN_SYSTEM, "FINE_GRAIN_SYSTEM");
    printSVMSupport(SVMType::FINE_GRAIN_SYSTEM_ATOMICS, "FINE_GRAIN_SYSTEM_ATOMICS");

    if (SVMDesired) {
        for (SVMType type : flagHandler.OrderOfDesiredSVM) {
            if (std::find(DefaultSVMOrder.begin(), DefaultSVMOrder.end(), type) == DefaultSVMOrder.end())
                continue;
            const auto requiredCaps = static_cast<cl_device_svm_capabilities>(type);
            if ((svmCaps & requiredCaps) == requiredCaps) {
                flagHandler.selectedSVM = type;
                SVMTypeSpecificFlagAllocate(runtime, CL_MEM_READ_WRITE, flagHandler);
                return;
            }
        }
    }

#endif
	flagHandler.setKernelArgFunction(clSetKernelArg);
	flagHandler.setDeviceToHostFunction(clEnqueueReadBuffer);
	flagHandler.setHostToDeviceFunction(donothing);
	flagHandler.host_flag_ptr = new PCGFlag[flagHandler.num_pcg_flags]{};
    flagHandler.device_flag_ptr = clCreateBuffer(runtime.context, CL_MEM_READ_WRITE, bytes, nullptr, &err);
	flagHandler.setKernelString(UsingAtomics::False);
	


	checkOpenCLError(err, "clCreateBuffer for PCGFlags");
    
}

void AllocateArguments(const OpenCLRuntime& runtime, PCGFlagCallBackHandler& flagHandler, cl_kernel kernel){
    (void)runtime;
    std::visit([&](auto& function) {
        using T = std::decay_t<decltype(function)>;
        if constexpr (std::is_same_v<T, std::monostate>) {
            throw std::logic_error("PCG flag arguments require allocated flags.");
        } else {
            if constexpr (std::is_same_v<T, MakeDeferredStore<decltype(&clSetKernelArgSVMPointer)>>) {
                const void* pointer = std::visit([](auto pointer) -> const void* {
                    using P = decltype(pointer);
                    if constexpr (std::is_same_v<P, cl_mem>)
                        throw std::logic_error("An SVM kernel argument requires an SVM pointer.");
                    else return pointer;
                }, flagHandler.device_flag_ptr);
                function.SetArguments(kernel, 5, pointer);
            } else {
                // Pass the cl_mem handle's address, never the variant object's address.
                auto& buffer = std::get<cl_mem>(flagHandler.device_flag_ptr);
                function.SetArguments(kernel, 5, sizeof(cl_mem), &buffer);
            }
            checkOpenCLError(function.execute(), "Set PCG flag kernel argument");
        }
    }, flagHandler.kernelArgFunction);
}



static const char* SVMTypeName(SVMType type)
{
    switch (type) {
    case SVMType::COARSE_GRAIN_BUFFER: return "Coarse Grain Buffer";
    case SVMType::FINE_GRAIN_BUFFER: return "Fine Grain Buffer";
    case SVMType::FINE_GRAIN_BUFFER_ATOMICS: return "Fine Grain Buffer Atomics";
    case SVMType::FINE_GRAIN_SYSTEM: return "Fine Grain System";
    case SVMType::FINE_GRAIN_SYSTEM_ATOMICS: return "Fine Grain System Atomics";
    case SVMType::UNINITIALIZED: break;
    }
    throw std::logic_error("No SVM type selected.");
}

void InitializeSparseSystemOpenCL(
	const OpenCLRuntime& runtime, SparseMatrixOpenCL& mat,
    ResidualIncrementOpenCL& incr, const CSRTopologyRectangle& csr)
{
    if (mat.dRowPtr || mat.dColIdx || mat.dKvalues || incr.dResidual || incr.ddeltaU)
        throw std::invalid_argument("InitializeSparseSystemOpenCL requires empty shared buffers.");
    if (csr.n <= 0 || csr.rowPtr.size() != static_cast<size_t>(csr.n) + 1 ||
        csr.colIdx.empty() || csr.colIdx.size() > static_cast<size_t>(std::numeric_limits<index_t>::max()) ||
        csr.rowPtr.front() != 0 || csr.rowPtr.back() != static_cast<index_t>(csr.colIdx.size()))
        throw std::invalid_argument("Invalid CSR dimensions or row pointers.");

    mat.n = csr.n;
    mat.nnz = static_cast<index_t>(csr.colIdx.size());
    const auto allocate = [&](size_t bytes, const void* host, const char* name) {
        cl_int err = CL_SUCCESS;
        cl_mem buffer = clCreateBuffer(runtime.context,
            host ? CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR : CL_MEM_READ_WRITE,
            bytes, const_cast<void*>(host), &err);
        checkOpenCLError(err, name);
        return buffer;
    };
    // Store handles directly in the caller's owners, including on partial failure.
    mat.dRowPtr = allocate(csr.rowPtr.size() * sizeof(index_t), csr.rowPtr.data(), "Upload CSR rows");
    mat.dColIdx = allocate(csr.colIdx.size() * sizeof(index_t), csr.colIdx.data(), "Upload CSR columns");
    mat.dKvalues = allocate(csr.colIdx.size() * sizeof(scalar), nullptr, "Allocate CSR values");
    incr.dResidual = allocate(static_cast<size_t>(mat.n) * sizeof(scalar), nullptr, "Allocate residual");
    incr.ddeltaU = allocate(static_cast<size_t>(mat.n) * sizeof(scalar), nullptr, "Allocate increment");
}

PCGOpenCL InitializePCGOpenCL(
	const OpenCLRuntime& runtime, SparseMatrixOpenCL& mat, ResidualIncrementOpenCL& incr,
    const CSRTopologyRectangle& csr, index_t maxIterations, index_t checkEvery,
    cl_bool blocking, bool SVMDesired, const std::array<SVMType, 5> OrderOfDesiredSVM)
{
    InitializeSparseSystemOpenCL(runtime, mat, incr, csr);
    return InitializePCGWorkspaceOpenCL(runtime, mat, incr, maxIterations, checkEvery,
                                        blocking, SVMDesired, OrderOfDesiredSVM);
}

PCGOpenCL InitializePCGWorkspaceOpenCL(
	const OpenCLRuntime& runtime,
	SparseMatrixOpenCL& mat,
	ResidualIncrementOpenCL& incr,
	index_t maxIterations, index_t checkEvery, cl_bool blocking, bool SVMDesired, const std::array<SVMType, 5> OrderOfDesiredSVM
	)
{
    PCGOpenCL pcg{};

    if (mat.n <= 0 || maxIterations < 0 || checkEvery <= 0)
        throw std::invalid_argument("Invalid PCG dimensions or iteration limits.");
    if (!mat.dRowPtr || !mat.dColIdx || !mat.dKvalues || !incr.dResidual || !incr.ddeltaU)
        throw std::invalid_argument("Initialize shared buffers before the PCG workspace.");
    pcg.flagHandler.OrderOfDesiredSVM = OrderOfDesiredSVM;
    pcg.flagHandler.blocking = blocking;
    pcg.flagHandler.num_pcg_flags = 1;
    pcg.maxIterations = maxIterations;
    pcg.checkEvery = checkEvery;
    AllocateFlags(runtime, pcg.flagHandler, SVMDesired);
    if (pcg.flagHandler.usingSVM) {
        std::cout << "Using SVMType " << SVMTypeName(pcg.flagHandler.selectedSVM) << std::endl;
    } else {
        std::cout << "Not using SVM" << std::endl;
    }

    cl_int err;

    const char* source =
        PCG_KernelSource;

    pcg.program =
        clCreateProgramWithSource(
            runtime.context,
            1,
            &source,
            nullptr,
            &err
        );

    checkOpenCLError(
        err,
        "clCreateProgramWithSource"
    );

    BuildPCGProgram(pcg.program, runtime,
                    std::holds_alternative<AtomicPCGFlag*>(pcg.flagHandler.host_flag_ptr));

    pcg.kSpMV =
        clCreateKernel(
            pcg.program,
            "csr_spmv",
            &err
        );


    checkOpenCLError(
        err,
        "clCreateKernel(csr_spmv)"
    );

	KernelInfoLogger(pcg.kSpMV, runtime.device, "csr_spmv");

    pcg.kBuildInvDiag =
        clCreateKernel(
            pcg.program,
            "build_inverse_diagonal",
            &err
        );

    checkOpenCLError(
        err,
        "clCreateKernel(build_inverse_diagonal)"
    );

	KernelInfoLogger(pcg.kBuildInvDiag, runtime.device, "kBuildInvDiag");

    pcg.kResidual =
        clCreateKernel(
            pcg.program,
            "calculate_residual",
            &err
        );

    checkOpenCLError(
        err,
        "clCreateKernel(calculate_residual)"
    );

    pcg.kJacobi =
        clCreateKernel(
            pcg.program,
            "apply_jacobi",
            &err
        );

    checkOpenCLError(
        err,
        "clCreateKernel(apply_jacobi)"
    );

	KernelInfoLogger(pcg.kJacobi, runtime.device, "kJacobi");
    pcg.kCopy =
        clCreateKernel(
            pcg.program,
            "copy_vector",
            &err
        );

    checkOpenCLError(
        err,
        "clCreateKernel(copy_vector)"
    );

    pcg.kComputeAlpha =
        clCreateKernel(
            pcg.program,
            "compute_alpha",
            &err
        );

    checkOpenCLError(
        err,
        "clCreateKernel(compute_alpha)"
    );

    pcg.kComputeBeta =
        clCreateKernel(
            pcg.program,
            "compute_beta",
            &err
        );

    checkOpenCLError(
        err,
        "clCreateKernel(compute_beta)"
    );

    pcg.kUpdateXR =
        clCreateKernel(
            pcg.program,
            "update_x_r",
            &err
        );

    checkOpenCLError(
        err,
        "clCreateKernel(update_x_r)"
    );




    pcg.kUpdateP =
        clCreateKernel(
            pcg.program,
            "update_p",
            &err
        );

    checkOpenCLError(
        err,
        "clCreateKernel(update_p)"
    );


    pcg.kSetRhoRhoNew =
        clCreateKernel(
            pcg.program,
            "rho_rho_new",
            &err
        );

    checkOpenCLError(
        err,
        "clCreateKernel(rho_rho_new)"
    );

    pcg.kDot =
        clCreateKernel(
            pcg.program,
            "dot_product_partial",
            &err
        );

    checkOpenCLError(
        err,
        "clCreateKernel(dot_product_partial)"
    );

    pcg.kReduceSum =
        clCreateKernel(
            pcg.program,
            "reduce_sum_partial",
            &err
        );

    checkOpenCLError(
        err,
        "clCreateKernel(reduce_sum_partial)"
    );


    // ========================================================
    // Workgroup dimensions
    // ========================================================

    pcg.localSize =
        chooseLocalSize(
            runtime.device
        );

    pcg.globalSize =
        roundUp(
            static_cast<size_t>(mat.n),
            pcg.localSize
        );

    pcg.numGroups =
        pcg.globalSize
        /
        pcg.localSize;

    // ========================================================
    // Vector buffers
    // ========================================================

    const size_t vectorBytes_mat_n =
        static_cast<size_t>(mat.n)
        *
        sizeof(scalar);

    auto CreateVectorBuffer =
        [&](const char* name,size_t Size) -> cl_mem
    {
        cl_mem buffer =
            clCreateBuffer(
                runtime.context,
                CL_MEM_READ_WRITE,
                Size,
                nullptr,
                &err
            );

        checkOpenCLError(
            err,
            name
        );

        return buffer;
    };

    pcg.dR =
        CreateVectorBuffer(
            "clCreateBuffer(r)", vectorBytes_mat_n
        );

    pcg.dZ =
        CreateVectorBuffer(
            "clCreateBuffer(z)", vectorBytes_mat_n
        );

    pcg.dP =
        CreateVectorBuffer(
            "clCreateBuffer(p)", vectorBytes_mat_n
        );

    pcg.dQ =
        CreateVectorBuffer(
            "clCreateBuffer(q)", vectorBytes_mat_n
        );

    pcg.dAx =
        CreateVectorBuffer(
            "clCreateBuffer(Ax)", vectorBytes_mat_n
        );

    pcg.dInvDiag =
        CreateVectorBuffer(
            "clCreateBuffer(inv_diag)", vectorBytes_mat_n
        );

    // ========================================================
    // Reduction buffer
    // ========================================================


	pcg.dReduceA =
	    clCreateBuffer(
	        runtime.context,
	        CL_MEM_READ_WRITE,
	        pcg.numGroups * sizeof(scalar),
	        nullptr,
	        &err
	    );
	
	checkOpenCLError(
	    err,
	    "clCreateBuffer(dReduceA)"
	);
	
	pcg.dReduceB =
	    clCreateBuffer(
	        runtime.context,
	        CL_MEM_READ_WRITE,
	        pcg.numGroups * sizeof(scalar),
	        nullptr,
	        &err
	    );
	
	checkOpenCLError(
	    err,
	    "clCreateBuffer(dReduceB)"
	);

	pcg.dRho = CreateVectorBuffer("dRho", sizeof(scalar));

	pcg.dPAP = CreateVectorBuffer("dRho", sizeof(scalar));

	pcg.dRhoNew = CreateVectorBuffer("dRhowNew", sizeof(scalar)); 
	pcg.dRNormSquared = CreateVectorBuffer("dRNormSquared", sizeof(scalar));

	pcg.dBNormSquared = CreateVectorBuffer("dRNormSquared", sizeof(scalar));
	
	pcg.dAlpha = CreateVectorBuffer("dAlpha", sizeof(scalar));
	pcg.dBeta  = CreateVectorBuffer("dBeta", sizeof(scalar));
    pcg.dIterationFlags = CreateVectorBuffer("dIterationFlags", sizeof(PCGFlag));



	//ATOMICS, COARSE_GRAIN, FINE_GRAIN_BUFFER, FINE_GRAIN_SYSTEM
	
    pcg.kSetFlags =
        clCreateKernel(
            pcg.program,
            pcg.flagHandler.KernelString.c_str(),
            &err
        );

    checkOpenCLError(
        err,
        "clCreateKernel(pcg_set_single_flag)"
    );
	

	AllocateArguments(runtime, pcg.flagHandler, pcg.kSetFlags);


	
	//pcg.flagHandler.





    return pcg;
}


void ConfigurePersistentPCGKernelArguments(
    PCGOpenCL& pcg, SparseMatrixOpenCL& mat, ResidualIncrementOpenCL& incr, scalar tolerance)
{
    // ========================================================
    // SpMV
    // ========================================================
	
    checkOpenCLError(
        clSetKernelArg(
            pcg.kDot,
            0,
            sizeof(index_t),
            &mat.n
        ),
        "Dot n"
    );

    checkOpenCLError(
        clSetKernelArg(
            pcg.kDot,
            3,
            sizeof(cl_mem),
            &pcg.dReduceA
        ),
        "Dot partial output"
    );

    checkOpenCLError(
        clSetKernelArg(
            pcg.kDot,
            4,
            pcg.localSize
                * sizeof(scalar),
            nullptr
        ),
        "Dot local memory"
    );

    checkOpenCLError(
        clSetKernelArg(
            pcg.kSpMV,
            0,
            sizeof(index_t),
            &mat.n
        ),
        "SpMV n"
    );

    checkOpenCLError(
        clSetKernelArg(
            pcg.kSpMV,
            1,
            sizeof(cl_mem),
            &mat.dRowPtr
        ),
        "SpMV row_ptr"
    );

    checkOpenCLError(
        clSetKernelArg(
            pcg.kSpMV,
            2,
            sizeof(cl_mem),
            &mat.dColIdx
        ),
        "SpMV col_idx"
    );

    checkOpenCLError(
        clSetKernelArg(
            pcg.kSpMV,
            3,
            sizeof(cl_mem),
            &mat.dKvalues
        ),
        "SpMV values"
    );

    // ========================================================
    // Jacobi diagonal construction
    // ========================================================
	//
    //const index_t n,
    //__global const index_t* row_ptr,
    //__global const index_t* col_idx,
    //__global const scalar* values,
    //__global scalar* inv_diag)

    checkOpenCLError(
        clSetKernelArg(
            pcg.kBuildInvDiag,
            0,
            sizeof(index_t),
            &mat.n
        ),
        "BuildInvDiag n"
    );

    checkOpenCLError(
        clSetKernelArg(
            pcg.kBuildInvDiag,
            1,
            sizeof(cl_mem),
            &mat.dRowPtr
        ),
        "BuildInvDiag row_ptr"
    );

    checkOpenCLError(
        clSetKernelArg(
            pcg.kBuildInvDiag,
            2,
            sizeof(cl_mem),
            &mat.dColIdx
        ),
        "BuildInvDiag col_idx"
    );

    checkOpenCLError(
        clSetKernelArg(
            pcg.kBuildInvDiag,
            3,
            sizeof(cl_mem),
            &mat.dKvalues
        ),
        "BuildInvDiag values"
    );

    checkOpenCLError(
        clSetKernelArg(
            pcg.kBuildInvDiag,
            4,
            sizeof(cl_mem),
            &pcg.dInvDiag
        ),
        "BuildInvDiag inverse diagonal"
    );

    // ========================================================
    // Residual
    // ========================================================

    checkOpenCLError(
        clSetKernelArg(
            pcg.kResidual,
            0,
            sizeof(index_t),
            &mat.n
        ),
        "Residual n"
    );

    checkOpenCLError(
        clSetKernelArg(
            pcg.kResidual,
            1,
            sizeof(cl_mem),
            &incr.dResidual
        ),
        "Residual b"
    );

    checkOpenCLError(
        clSetKernelArg(
            pcg.kResidual,
            2,
            sizeof(cl_mem),
            &pcg.dAx
        ),
        "Residual Ax"
    );

    checkOpenCLError(
        clSetKernelArg(
            pcg.kResidual,
            3,
            sizeof(cl_mem),
            &pcg.dR
        ),
        "Residual r"
    );

    // ========================================================
    // Jacobi application
    // ========================================================

    checkOpenCLError(
        clSetKernelArg(
            pcg.kJacobi,
            0,
            sizeof(index_t),
            &mat.n
        ),
        "Jacobi n"
    );

    checkOpenCLError(
        clSetKernelArg(
            pcg.kJacobi,
            1,
            sizeof(cl_mem),
            &pcg.dInvDiag
        ),
        "Jacobi invdiag"
    );

    checkOpenCLError(
        clSetKernelArg(
            pcg.kJacobi,
            2,
            sizeof(cl_mem),
            &pcg.dR
        ),
        "Jacobi r"
    );

    checkOpenCLError(
        clSetKernelArg(
            pcg.kJacobi,
            3,
            sizeof(cl_mem),
            &pcg.dZ
        ),
        "Jacobi z"
    );

    // ========================================================
    // Copy z -> p
    // ========================================================

    checkOpenCLError(
        clSetKernelArg(
            pcg.kCopy,
            0,
            sizeof(index_t),
            &mat.n
        ),
        "Copy n"
    );

    checkOpenCLError(
        clSetKernelArg(
            pcg.kCopy,
            1,
            sizeof(cl_mem),
            &pcg.dZ
        ),
        "Copy source"
    );
    checkOpenCLError(clSetKernelArg(pcg.kCopy, 2, sizeof(cl_mem), &pcg.dP),
                     "Copy destination");

    for (cl_kernel kernel : {pcg.kComputeAlpha, pcg.kComputeBeta}) {
        checkOpenCLError(clSetKernelArg(kernel, 3, sizeof(cl_mem), &pcg.dRNormSquared), "PCG step r2");
        checkOpenCLError(clSetKernelArg(kernel, 4, sizeof(cl_mem), &pcg.dBNormSquared), "PCG step b2");
        checkOpenCLError(clSetKernelArg(kernel, 5, sizeof(scalar), &tolerance), "PCG step tolerance");
        checkOpenCLError(clSetKernelArg(kernel, 6, sizeof(cl_mem), &pcg.dIterationFlags), "PCG step state");
    }
    checkOpenCLError(clSetKernelArg(pcg.kUpdateXR, 6, sizeof(cl_mem), &pcg.dIterationFlags), "updateXR state");
    checkOpenCLError(clSetKernelArg(pcg.kUpdateP, 4, sizeof(cl_mem), &pcg.dIterationFlags), "updateP state");

    checkOpenCLError(
        clSetKernelArg(
            pcg.kComputeAlpha,
            0,
            sizeof(cl_mem),
            &pcg.dRho
        ),
        "kComputeAlpha rho"
    );
	
    checkOpenCLError(
        clSetKernelArg(
            pcg.kComputeAlpha,
            1,
            sizeof(cl_mem),
            &pcg.dPAP
        ),
        "kComputeAlpha pAp"
    );

    checkOpenCLError(
        clSetKernelArg(
            pcg.kComputeAlpha,
            2,
            sizeof(cl_mem),
            &pcg.dAlpha
        ),
        "kComputeAlpha dAlpha"
    );


    checkOpenCLError(
        clSetKernelArg(
            pcg.kComputeBeta,
            0,
            sizeof(cl_mem),
            &pcg.dRhoNew
        ),
        "kComputeBeta rhoNew"
    );
	
    checkOpenCLError(
        clSetKernelArg(
            pcg.kComputeBeta,
            1,
            sizeof(cl_mem),
            &pcg.dRho
        ),
        "kComputeBeta Rho"
    );

    checkOpenCLError(
        clSetKernelArg(
            pcg.kComputeBeta,
            2,
            sizeof(cl_mem),
            &pcg.dBeta
        ),
        "kComputeBeta Beta"
    );

     checkOpenCLError(
         clSetKernelArg(
             pcg.kUpdateXR,
             0,
             sizeof(index_t),
             &mat.n
         ),
         "updateXR n"
     );


     checkOpenCLError(
         clSetKernelArg(
             pcg.kUpdateXR,
             1,
             sizeof(cl_mem),
             &incr.ddeltaU
         ),
         "updateXR x"
     );

     checkOpenCLError(
         clSetKernelArg(
             pcg.kUpdateXR,
             2,
             sizeof(cl_mem),
             &pcg.dR
         ),
         "updateXR r"
     );

     checkOpenCLError(
         clSetKernelArg(
             pcg.kUpdateXR,
             3,
             sizeof(cl_mem),
             &pcg.dP
         ),
         "updateXR p"
     );

     checkOpenCLError(
         clSetKernelArg(
             pcg.kUpdateXR,
             4,
             sizeof(cl_mem),
             &pcg.dQ
         ),
         "updateXR q"
     );

     checkOpenCLError(
         clSetKernelArg(
             pcg.kUpdateXR,
             5,
             sizeof(cl_mem),
             &pcg.dAlpha
         ),
         "updateXR dAlpha"
     );

      checkOpenCLError(
          clSetKernelArg(
              pcg.kUpdateP,
              0,
              sizeof(index_t),
              &mat.n
          ),
          "updateP n"
      );


      checkOpenCLError(
          clSetKernelArg(
              pcg.kUpdateP,
              1,
              sizeof(cl_mem),
              &pcg.dZ
          ),
          "updateP z"
      );

      checkOpenCLError(
          clSetKernelArg(
              pcg.kUpdateP,
              2,
              sizeof(cl_mem),
              &pcg.dP
          ),
          "updateP p"
      );

      checkOpenCLError(
          clSetKernelArg(
              pcg.kUpdateP,
              3,
              sizeof(cl_mem),
              &pcg.dBeta
          ),
          "updateP dBeta"
      );

      checkOpenCLError(
          clSetKernelArg(
              pcg.kSetRhoRhoNew,
              0,
              sizeof(cl_mem),
              &pcg.dRho
          ),
          "kSetRhoRhoNew dRho"
      );

      checkOpenCLError(
          clSetKernelArg(
              pcg.kSetRhoRhoNew,
              1,
              sizeof(cl_mem),
              &pcg.dRhoNew
          ),
          "kSetRhoRhoNew dRhoNew"
      );

		//__global const* scalar pAp,
		//__global const* scalar RNormSquared,
		//__global const* scalar BNormSquared,
		//const scalar tolerance,
		//__global const* scalar rho
		//__global PCGFlag* global_flags){

	  checkOpenCLError(
		  clSetKernelArg(
			  pcg.kSetFlags,
			  0,
			  sizeof(cl_mem),
			  &pcg.dPAP
			),
		  "kSetFlags dPaP");

	  checkOpenCLError(
		  clSetKernelArg(
			  pcg.kSetFlags,
			  1,
			  sizeof(cl_mem),
			  &pcg.dRNormSquared
			),
		  "kSetFlags dRNormSquared");

	  checkOpenCLError(
		  clSetKernelArg(
			  pcg.kSetFlags,
			  2,
			  sizeof(cl_mem),
			  &pcg.dBNormSquared
			),
		  "kSetFlags dBNormSquared");

	  checkOpenCLError(
		  clSetKernelArg(
			  pcg.kSetFlags,
			  3,
			  sizeof(scalar),
			  &tolerance
			),
		  "kSetFlags  tolerance");

	  checkOpenCLError(
		  clSetKernelArg(
			  pcg.kSetFlags,
			  4,
			  sizeof(cl_mem),
			  &pcg.dRho
			),
		  "kSetFlags  dRho");

    checkOpenCLError(clSetKernelArg(pcg.kSetFlags, 6, sizeof(cl_mem), &pcg.dIterationFlags),
                     "kSetFlags state");
    // Argument 5 is bound by AllocateArguments when the flags are allocated.

}

void PCGSpMV(
    PCGOpenCL& pcg,
	const OpenCLRuntime& runtime,
    cl_mem input,
    cl_mem output)
{
    /*
        Args 0..3 were configured once.

        Only these change:
    */

    checkOpenCLError(
        clSetKernelArg(
            pcg.kSpMV,
            4,
            sizeof(cl_mem),
            &input
        ),
        "SpMV input"
    );

    checkOpenCLError(
        clSetKernelArg(
            pcg.kSpMV,
            5,
            sizeof(cl_mem),
            &output
        ),
        "SpMV output"
    );

    checkOpenCLError(
        clEnqueueNDRangeKernel(
            runtime.queue,
            pcg.kSpMV,
            1,
            nullptr,
            &pcg.globalSize,
            &pcg.localSize,
            0,
            nullptr,
            nullptr
        ),
        "csr_spmv"
    );
}

void PCGDot(
    const OpenCLRuntime& runtime,
    PCGOpenCL& pcg,
	SparseMatrixOpenCL&,
    cl_mem a,
    cl_mem b,
    cl_mem dResult)
{
    // ========================================================
    // First dot-product stage
    // ========================================================


	//mat.n set for 0
    checkOpenCLError(
        clSetKernelArg(
            pcg.kDot,
            1,
            sizeof(cl_mem),
            &a
        ),
        "Dot a"
    );

    checkOpenCLError(
        clSetKernelArg(
            pcg.kDot,
            2,
            sizeof(cl_mem),
            &b
        ),
        "Dot b"
    );

	//3 is pcg.dReduceA (const)
	//4 is nullptr


    checkOpenCLError(
        clEnqueueNDRangeKernel(
            runtime.queue,
            pcg.kDot,
            1,
            nullptr,
            &pcg.globalSize,
            &pcg.localSize,
            0,
            nullptr,
            nullptr
        ),
        "dot_product_partial"
    );

    index_t count =
        static_cast<index_t>(
            pcg.numGroups
        );

    /*
        Special case:

        First stage already produced exactly one scalar.
    */
    if (count == 1)
    {
        checkOpenCLError(
            clEnqueueCopyBuffer(
                runtime.queue,

                pcg.dReduceA,
                dResult,

                0,
                0,

                sizeof(scalar),

                0,
                nullptr,
                nullptr
            ),
            "Copy dot result"
        );

		return;

	};
    cl_mem input =
        pcg.dReduceA;

    cl_mem scratchOutput =
        pcg.dReduceB;

    // ========================================================
    // Further reductions
    // ========================================================

    while (count > 1)
    {
        const size_t globalSize =
            roundUp(
                static_cast<size_t>(
                    count
                ),
                pcg.localSize
            );

        const index_t nextCount =
            static_cast<index_t>(
                globalSize
                /
                pcg.localSize
            );

        /*
            On the FINAL reduction pass, write directly into
            the desired scalar destination.
        */

        cl_mem output =
            (nextCount == 1)
            ?
            dResult
            :
            scratchOutput;

        checkOpenCLError(
            clSetKernelArg(
                pcg.kReduceSum,
                0,
                sizeof(index_t),
                &count
            ),
            "ReduceSum n"
        );

        checkOpenCLError(
            clSetKernelArg(
                pcg.kReduceSum,
                1,
                sizeof(cl_mem),
                &input
            ),
            "ReduceSum input"
        );

        checkOpenCLError(
            clSetKernelArg(
                pcg.kReduceSum,
                2,
                sizeof(cl_mem),
                &output
            ),
            "ReduceSum output"
        );

        checkOpenCLError(
            clSetKernelArg(
                pcg.kReduceSum,
                3,
                pcg.localSize
                    *
                    sizeof(scalar),
                nullptr
            ),
            "ReduceSum local"
        );

        checkOpenCLError(
            clEnqueueNDRangeKernel(
                runtime.queue,
                pcg.kReduceSum,
                1,
                nullptr,
                &globalSize,
                &pcg.localSize,
                0,
                nullptr,
                nullptr
            ),
            "reduce_sum_partial"
        );

        if (nextCount == 1)
            break;

        count =
            nextCount;

        /*
            Ping-pong scratch arrays.
        */

        std::swap(
            input,
            scratchOutput
        );
    }
	
    // Queue ordering supplies dependencies; synchronize only when reading flags.
}



scalar PCGDotwithReturn(
    const OpenCLRuntime& runtime,
    PCGOpenCL& pcg,
	SparseMatrixOpenCL& mat,
    cl_mem a,
    cl_mem b,
    cl_mem dResult)
{
	
    // ========================================================
    // First dot-product stage
    // ========================================================

	scalar result = 0.0;
	PCGDot(runtime, pcg, mat, a,b,dResult);
    	checkOpenCLError(
    	    clEnqueueReadBuffer(
    	        runtime.queue,
				dResult,
    	        CL_TRUE,
    	        0,
    	        sizeof(scalar),
				&result,
    	        0,
    	        nullptr,
    	        nullptr
    	    ),
    	    "Copy Dot Result to host"
    	);

	return result;
}



void UpdatePCGSystem(
    PCGOpenCL& pcg,
	SparseMatrixOpenCL&,
	const OpenCLRuntime& runtime,

 //   const std::vector<scalar>& values,
//  const std::vector<scalar>& b)
//  values correspondings to incr.dKvalues, b correspondings to incr.dResidual
   ResidualIncrementOpenCL&

		)
{
   // if (
   //     values.size()
   //     !=
   //     static_cast<size_t>(mat.nnz)
   // )
   // {
   //     throw std::runtime_error(
   //         "PCG values size does not match fixed CSR topology."
   //     );
   // }

 //   if (
 //       b.size()
 //       !=
 //       static_cast<size_t>(mat.n)
 //   )
 //   {
 //       throw std::runtime_error(
 //           "PCG RHS size mismatch."
 //       );
 //   }

    // ========================================================
    // New tangent matrix values
    // ========================================================

//    checkOpenCLError(
//        clEnqueueWriteBuffer(
//            runtime.queue,
//            mat.dKvalues,
//            CL_FALSE,
//            0,
//
//            static_cast<size_t>(
//                mat.nnz
//            )
//            *
//            sizeof(scalar),
//
//            values.data(),
//
//            0,
//            nullptr,
//            nullptr
//        ),
//        "Upload PCG matrix values"
//    );
//
//    // ========================================================
//    // New RHS
//    // ========================================================
//
//    checkOpenCLError(
//        clEnqueueWriteBuffer(
//            runtime.queue,
//            pcg.dB,
//            CL_FALSE,
//            0,
//
//            static_cast<size_t>(
//                mat.n
//            )
//            *
//            sizeof(scalar),
//
//            b.data(),
//
//            0,
//            nullptr,
//            nullptr
//        ),
//        "Upload PCG RHS"
//    );

    // ========================================================
    // Rebuild Jacobi preconditioner
    //
    // Matrix changed, therefore diagonal changed. ========================================================

    checkOpenCLError(
        clEnqueueNDRangeKernel(
            runtime.queue,
            pcg.kBuildInvDiag,
            1,
            nullptr,
            &pcg.globalSize,
            &pcg.localSize,
            0,
            nullptr,
            nullptr
        ),
        "build_inverse_diagonal"
    );
}

void SetPCGInitialGuess(PCGOpenCL&,
		SparseMatrixOpenCL& mat, 
		const OpenCLRuntime& runtime, 
		ResidualIncrementOpenCL& incr)
{

	scalar zero_pattern = (scalar) 0.0;
	checkOpenCLError( 
		clEnqueueFillBuffer(
		    runtime.queue, 
		    incr.ddeltaU, 
		    &zero_pattern, 
		    sizeof(scalar),
		    0,            
		    static_cast<size_t>(mat.n) * sizeof(scalar),
		    0, nullptr, nullptr 
		), "Set ddeltaU initial guess to 0 with clEnqueueFillBuffer" );

}


// ------------------------------------------------------------
// Round global work size upward
// ------------------------------------------------------------

size_t roundUp(size_t value, size_t multiple)
{
    return ((value + multiple - 1) / multiple) * multiple;
}

// ------------------------------------------------------------
// Choose power-of-two workgroup size for reduction
// ------------------------------------------------------------

size_t chooseLocalSize(cl_device_id device)
{
    if (min_work_group_size < 2)
        throw std::invalid_argument("min_work_group_size must be at least 2 for reductions.");

    size_t maxWorkGroupSize = 0;

    cl_int err = clGetDeviceInfo(
        device,
        CL_DEVICE_MAX_WORK_GROUP_SIZE,
        sizeof(size_t),
        &maxWorkGroupSize,
        nullptr);




    checkOpenCLError(
        err,
        "clGetDeviceInfo(CL_DEVICE_MAX_WORK_GROUP_SIZE)");

    const size_t target = std::min<size_t>(min_work_group_size, maxWorkGroupSize);
    if (target < 2)
        throw std::runtime_error("The device must support work-groups of at least 2 for reductions.");

    /*
        Reduction kernel wants a power of 2.
    */
    size_t result = 1;

    while ((result << 1) <= target)
        result <<= 1;

    return result;
}

//Global Work Items
//Work Groups
//Local Size (Work Group Size) (Work items per work group)
//
//

// ------------------------------------------------------------
// PCG solver
// ------------------------------------------------------------

PCGFlag CheckPCGConvergence(PCGOpenCL& pcg, const OpenCLRuntime& runtime)
{
    auto& handler = pcg.flagHandler;
    if (handler.num_pcg_flags != 1)
        throw std::logic_error("PCG convergence produces exactly one flag.");
    const size_t one = 1;
    const size_t bytes = sizeof(PCGFlag);
    cl_event kernelEvent = nullptr;
    cl_event transferEvent = nullptr;
    checkOpenCLError(clEnqueueNDRangeKernel(runtime.queue, pcg.kSetFlags, 1, nullptr,
                        &one, &one, 0, nullptr, &kernelEvent), "Set PCG convergence flag");

    // Deferred transfer arguments are rebound here so event addresses are valid
    // even when a PCGOpenCL object was returned/moved after initialization.
    std::visit([&](auto& function) {
        using T = std::decay_t<decltype(function)>;
        if constexpr (std::is_same_v<T, std::monostate>) {
            throw std::logic_error("PCG flag transfer has not been configured.");
        } else {
            if constexpr (std::is_same_v<T, MakeDeferredStore<decltype(&clEnqueueSVMMap)>>) {
                function.SetArguments(runtime.queue, handler.blocking, CL_MAP_READ,
                    std::get<PCGFlag*>(handler.host_flag_ptr), bytes,
                    1, &kernelEvent, &transferEvent);
            } else if constexpr (std::is_same_v<T, MakeDeferredStore<decltype(&clEnqueueReadBuffer)>>) {
                function.SetArguments(runtime.queue, std::get<cl_mem>(handler.device_flag_ptr),
                    handler.blocking, 0, bytes, std::get<PCGFlag*>(handler.host_flag_ptr),
                    1, &kernelEvent, &transferEvent);
            } else if constexpr (std::is_same_v<T, MakeDeferredStore<decltype(&clWaitForEvents)>>) {
                function.SetArguments(1, &kernelEvent);
            } else {
                function.SetArguments(runtime.queue);
            }
            checkOpenCLError(function.execute(), "Transfer PCG convergence flag to host");
        }
    }, handler.deviceToHostFunction);

    if (transferEvent) {
        checkOpenCLError(clWaitForEvents(1, &transferEvent), "Wait for PCG flag transfer");
        clReleaseEvent(transferEvent);
    }
    clReleaseEvent(kernelEvent);
    const PCGFlag result = std::visit([](auto* pointer) -> PCGFlag {
        if constexpr (std::is_same_v<decltype(pointer), AtomicPCGFlag*>)
            return pointer[0].load(std::memory_order_acquire);
        else return pointer[0];
    }, handler.host_flag_ptr);

    std::visit([&](auto& function) {
        using T = std::decay_t<decltype(function)>;
        if constexpr (std::is_same_v<T, MakeDeferredStore<decltype(&clEnqueueSVMUnmap)>>) {
            function.SetArguments(runtime.queue, std::get<PCGFlag*>(handler.host_flag_ptr),
                                  0, nullptr, nullptr);
            checkOpenCLError(function.execute(), "Return PCG flag ownership to device");
        } else if constexpr (!std::is_same_v<T, std::monostate>) {
            function.execute();
        }
    }, handler.hostToDeviceFunction);
    return result;
}

void DestroyPCGFlags(const OpenCLRuntime& runtime, PCGFlagCallBackHandler& handler)
{
    // Includes any pending coarse-grained unmap or device access to system SVM.
    if (runtime.queue) checkOpenCLError(clFinish(runtime.queue), "Finish before freeing PCG flags");
    if (!handler.usingSVM) {
        if (auto buffer = std::get<cl_mem>(handler.device_flag_ptr)) clReleaseMemObject(buffer);
        delete[] std::get<PCGFlag*>(handler.host_flag_ptr);
    } else if (handler.selectedSVM == SVMType::FINE_GRAIN_SYSTEM) {
        delete[] std::get<PCGFlag*>(handler.host_flag_ptr);
    } else if (handler.selectedSVM == SVMType::FINE_GRAIN_SYSTEM_ATOMICS) {
        delete[] std::get<AtomicPCGFlag*>(handler.host_flag_ptr);
    } else {
        std::visit([&](auto* pointer) {
            if constexpr (std::is_same_v<decltype(pointer), AtomicPCGFlag*>) {
                for (index_t i = 0; i < handler.num_pcg_flags; ++i)
                    pointer[i].~AtomicPCGFlag();
            }
            if (pointer) clSVMFree(runtime.context, pointer);
        }, handler.host_flag_ptr);
    }
    handler = PCGFlagCallBackHandler{};
}

void pcg_step(
	PCGOpenCL& pcg,
	SparseMatrixOpenCL& mat,
	const OpenCLRuntime& runtime
){
	const size_t computeAlphaWorkItems = 1;

        PCGSpMV(
            pcg,
			runtime,
            pcg.dP,
            pcg.dQ
        );

        // ----------------------------------------------------
        // pAp = p^T A p
        // ----------------------------------------------------

        //scalar pAp =
            PCGDot(
				runtime,
                pcg,
				mat,
                pcg.dP,
                pcg.dQ,
				pcg.dPAP
            );

   //     if (
   //         pAp
   //         <=
   //         static_cast<scalar>(0)
   //         ||
   //         !std::isfinite(pAp)
   //     )
   //     {
   //         std::cerr
   //             << "PCG breakdown: pAp = "
   //             << pAp
   //             << '\n';

   //         break;
   //     }

 //       scalar alpha = rho / pAp;

        checkOpenCLError(
            clEnqueueNDRangeKernel(
                runtime.queue,
                pcg.kComputeAlpha,
                1,
                nullptr,
                &computeAlphaWorkItems,
                &computeAlphaWorkItems,
                0,
                nullptr,
                nullptr
            ),
            "compute_alpha"
        );


        // ====================================================
        // x += alpha*p
        // r -= alpha*q
        // ====================================================
		// 


//    const index_t n,
// //   const scalar alpha, Previous
//    __global scalar* x,
//    __global scalar* r,
//    __global const scalar* p,
//    __global const scalar* q,
//	__global const scalar* rho,
//	__global const scalar* pAp

		//args 0 - 6 set in Configure

        checkOpenCLError(
            clEnqueueNDRangeKernel(
                runtime.queue,
                pcg.kUpdateXR,
                1,
                nullptr,
                &pcg.globalSize,
                &pcg.localSize,
                0,
                nullptr,
                nullptr
            ),
            "update_x_r"
        );

        // ====================================================
        // Check convergence
        // ====================================================

      // scalar rNormSquared =
            PCGDot(
				runtime,
                pcg,
				mat,
                pcg.dR,
                pcg.dR,
				pcg.dRNormSquared
            );

//        scalar rNorm =
//            std::sqrt(
//                std::max(
//                    rNormSquared,
//                    static_cast<scalar>(0)
//                )
//            );
//
//        scalar relativeResidual =
//            rNorm / normalization;
//
//        if (
//            relativeResidual
//            <
//            tolerance
//			//PCGFlag relativeResidualConverged 
//        )
//        {
//            converged = true;
//            break;
//        }

        // ====================================================
        // z = M^-1 r
        // ====================================================

        checkOpenCLError(
            clEnqueueNDRangeKernel(
                runtime.queue,
                pcg.kJacobi,
                1,
                nullptr,
                &pcg.globalSize,
                &pcg.localSize,
                0,
                nullptr,
                nullptr
            ),
            "apply_jacobi"
        );

        // ====================================================
        // rhoNew = r^T z
        // ====================================================

 //       scalar rhoNew =
            PCGDot(
				runtime,
                pcg,
				mat,
                pcg.dR,
                pcg.dZ,
				pcg.dRhoNew	
            );
//
//        if (
//            std::abs(rho)
//            <
//            static_cast<scalar>(1e-30)
//			//PCGFlag rhoFailed
//        )
//        {
//            std::cerr
//                << "PCG breakdown: rho ~= 0\n";
//
//            break;
//        }

        //scalar beta =
          //  rhoNew / rho;

        // ====================================================
        // p = z + beta*p
        // ====================================================
		//update P kernel args set in config

		
        checkOpenCLError(
            clEnqueueNDRangeKernel(
                runtime.queue,
                pcg.kComputeBeta,
                1,
                nullptr,
                &computeAlphaWorkItems,
                &computeAlphaWorkItems,
                0,
                nullptr,
                nullptr
            ),
            "compute_beta"
        );



        checkOpenCLError(
            clEnqueueNDRangeKernel(
                runtime.queue,
                pcg.kUpdateP,
                1,
                nullptr,
                &pcg.globalSize,
                &pcg.localSize,
                0,
                nullptr,
                nullptr
            ),
            "update_p"
        );
		

        //rho =
        //    rhoNew;

        checkOpenCLError(
            clEnqueueNDRangeKernel(
                runtime.queue,
                pcg.kSetRhoRhoNew,
                1,
                nullptr,
                &computeAlphaWorkItems,
                &computeAlphaWorkItems,
                0,
                nullptr,
                nullptr
            ),
            "rho_rho_new"
        );

};


bool solvePCGOpenCL(
    PCGOpenCL& pcg,
	SparseMatrixOpenCL& mat,
	const OpenCLRuntime& runtime,
//   const std::vector<scalar>& values,
 //   const std::vector<scalar>& b,
//   std::vector<scalar>& x,
// values should be incr.dKvalues, b should be incr.dResidual, x should incr.ddeltaU
	ResidualIncrementOpenCL& incr,
    index_t maxIterations,
	index_t checkEvery,
    scalar tolerance)
{
    if (maxIterations < 0 || checkEvery <= 0 || !std::isfinite(tolerance) || tolerance <= 0)
        throw std::invalid_argument("Invalid PCG iteration limits or tolerance.");
    pcg.maxIterations = maxIterations;
    pcg.checkEvery = checkEvery;
    // Tolerances may change between Newton solves.
    ConfigurePersistentPCGKernelArguments(pcg, mat, incr, tolerance);
   // if (
   //     x.size()
   //     !=
   //     static_cast<size_t>(mat.n)
   // )
   // {
   //     x.assign(
   //         mat.n,
   //         static_cast<scalar>(0)
   //     );
   // }

    // ========================================================
    // Upload the changing system
    // ========================================================

    UpdatePCGSystem(
        pcg,
		mat,
		runtime,
		incr
        //values,
        //b
    );

    SetPCGInitialGuess(
        pcg,
		mat,
		runtime, incr
    );

    // ========================================================
    // r0 = b - A*x0
    // ========================================================

    PCGSpMV(
        pcg,
		runtime,
        incr.ddeltaU,
        pcg.dAx
    );

    checkOpenCLError(
        clEnqueueNDRangeKernel(
            runtime.queue,
            pcg.kResidual,
            1,
            nullptr,
            &pcg.globalSize,
            &pcg.localSize,
            0,
            nullptr,
            nullptr
        ),
        "calculate_residual"
    );

    // ========================================================
    // z0 = M^-1 r0
    // ========================================================

    checkOpenCLError(
        clEnqueueNDRangeKernel(
            runtime.queue,
            pcg.kJacobi,
            1,
            nullptr,
            &pcg.globalSize,
            &pcg.localSize,
            0,
            nullptr,
            nullptr
        ),
        "apply_jacobi"
    );

    // ========================================================
    // p0 = z0
    // ========================================================

    checkOpenCLError(
        clEnqueueNDRangeKernel(
            runtime.queue,
            pcg.kCopy,
            1,
            nullptr,
            &pcg.globalSize,
            &pcg.localSize,
            0,
            nullptr,
            nullptr
        ),
        "copy_vector"
    );

    // ========================================================
    // rho = r^T z
    // ========================================================

   // scalar rho =
        PCGDot(
    		runtime,
            pcg,
    		mat,
            pcg.dR,
            pcg.dZ,
    		pcg.dRho	
        );



    // ========================================================
    // ||b||
    // ========================================================
	

    //scalar bNormSquared =
        PCGDot(
			runtime,
            pcg,
			mat,
            incr.dResidual,
			incr.dResidual,
			pcg.dBNormSquared	
        );



    PCGDot(runtime, pcg, mat, pcg.dR, pcg.dR, pcg.dRNormSquared);
    const scalar initialPAP = 1;
    const PCGFlag initialFlags = PCG_VALUE_SET;
    checkOpenCLError(clEnqueueFillBuffer(runtime.queue, pcg.dPAP, &initialPAP,
                        sizeof(scalar), 0, sizeof(scalar), 0, nullptr, nullptr), "Initialize PCG pAp");
    checkOpenCLError(clEnqueueFillBuffer(runtime.queue, pcg.dIterationFlags, &initialFlags,
                        sizeof(PCGFlag), 0, sizeof(PCGFlag), 0, nullptr, nullptr), "Reset PCG state");

    auto finished = [](PCGFlag flag) {
        if (!(flag & PCG_VALUE_SET)) throw std::runtime_error("PCG convergence flag was not set.");
        return (flag & (PCG_RELATIVE_RESIDUAL_CONVERGED | PCG_PAP_FAILED | PCG_RHO_FAILED)) != 0;
    };
    PCGFlag flag = CheckPCGConvergence(pcg, runtime);
    if (finished(flag)) return (flag & PCG_RELATIVE_RESIDUAL_CONVERGED) != 0;

    // ========================================================
    // PCG iteration
    // ========================================================


    for (index_t iteration = 0; iteration < maxIterations;) {
        const index_t batchSize = std::min(checkEvery, maxIterations - iteration);
        for (index_t block = 0; block < batchSize; ++block)
            pcg_step(pcg, mat, runtime);
        iteration += batchSize;
        flag = CheckPCGConvergence(pcg, runtime);
        if (finished(flag)) return (flag & PCG_RELATIVE_RESIDUAL_CONVERGED) != 0;
    }

    // ========================================================
    // Only result we need back
    // ========================================================

    //checkOpenCLError(
    //    clEnqueueReadBuffer(
    //        runtime.queue,
    //        pcg.dX,
    //        CL_TRUE,
    //        0,

    //        static_cast<size_t>(
    //            mat.n
    //        )
    //        *
    //        sizeof(scalar),

    //        x.data(),

    //        0,
    //        nullptr,
    //        nullptr
    //    ),
    //    "Read PCG solution"
    //);

    return false;
}



//        // ----------------------------------------------------
//        // q = A*p
//        // ----------------------------------------------------
//
//        PCGSpMV(
//            pcg,
//			runtime,
//            pcg.dP,
//            pcg.dQ
//        );
//
//        // ----------------------------------------------------
//        // pAp = p^T A p
//        // ----------------------------------------------------
//
//        scalar pAp =
//            PCGDot(
//				runtime,
//                pcg,
//				mat,
//                pcg.dP,
//                pcg.dQ,
//				pcg.dPAP
//            );
//
//        if (
//            pAp
//            <=
//            static_cast<scalar>(0)
//            ||
//            !std::isfinite(pAp)
//        )
//        {
//            std::cerr
//                << "PCG breakdown: pAp = "
//                << pAp
//                << '\n';
//
//            break;
//        }
//
//        scalar alpha =
//            rho / pAp;
//
//        // ====================================================
//        // x += alpha*p
//        // r -= alpha*q
//        // ====================================================
//		// 
//
//
////    const index_t n,
//// //   const scalar alpha, Previous
////    __global scalar* x,
////    __global scalar* r,
////    __global const scalar* p,
////    __global const scalar* q,
////	__global const scalar* rho,
////	__global const scalar* pAp
//
//		//args 0 - 6 set in Configure
//
//        checkOpenCLError(
//            clEnqueueNDRangeKernel(
//                runtime.queue,
//                pcg.kUpdateXR,
//                1,
//                nullptr,
//                &pcg.globalSize,
//                &pcg.localSize,
//                0,
//                nullptr,
//                nullptr
//            ),
//            "update_x_r"
//        );
//
//        // ====================================================
//        // Check convergence
//        // ====================================================
//
//        scalar rNormSquared =
//            PCGDot(
//				runtime,
//                pcg,
//				mat,
//                pcg.dR,
//                pcg.dR,
//				pcg.dRNormSquared
//            );
//
//        scalar rNorm =
//            std::sqrt(
//                std::max(
//                    rNormSquared,
//                    static_cast<scalar>(0)
//                )
//            );
//
//        scalar relativeResidual =
//            rNorm / normalization;
//
//        if (
//            relativeResidual
//            <
//            tolerance
//			//PCGFlag relativeResidualConverged 
//        )
//        {
//            converged = true;
//            break;
//        }
//
//        // ====================================================
//        // z = M^-1 r
//        // ====================================================
//
//        checkOpenCLError(
//            clEnqueueNDRangeKernel(
//                runtime.queue,
//                pcg.kJacobi,
//                1,
//                nullptr,
//                &pcg.globalSize,
//                &pcg.localSize,
//                0,
//                nullptr,
//                nullptr
//            ),
//            "apply_jacobi"
//        );
//
//        // ====================================================
//        // rhoNew = r^T z
//        // ====================================================
//
//        scalar rhoNew =
//            PCGDot(
//				runtime,
//                pcg,
//				mat,
//                pcg.dR,
//                pcg.dZ,
//				pcg.dRhoNew	
//            );
//
//        if (
//            std::abs(rho)
//            <
//            static_cast<scalar>(1e-30)
//			//PCGFlag rhoFailed
//        )
//        {
//            std::cerr
//                << "PCG breakdown: rho ~= 0\n";
//
//            break;
//        }
//
//        //scalar beta =
//          //  rhoNew / rho;
//
//        // ====================================================
//        // p = z + beta*p
//        // ====================================================
//		//update P kernel args set in config
//
//        checkOpenCLError(
//            clEnqueueNDRangeKernel(
//                runtime.queue,
//                pcg.kUpdateP,
//                1,
//                nullptr,
//                &pcg.globalSize,
//                &pcg.localSize,
//                0,
//                nullptr,
//                nullptr
//            ),
//            "update_p"
//        );
//
//        rho =
//            rhoNew;
