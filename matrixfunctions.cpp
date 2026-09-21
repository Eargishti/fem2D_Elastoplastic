#include "matrixfunctions.hpp"
#include "query.hpp"
#include "types.hpp"


//clBuildProgram(program, 1, &device, "-DUSE_DOUBLE", NULL, NULL);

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

	std::cout << "CreateContextDevice chose Platform " << MyPlatFormDeivceObject.Platform << ", Device " << MyPlatFormDeivceObject.Device << std::endl;

    cl_int err;

   CHECK(clGetPlatformIDs(0, NULL, &numPlatforms), "clGetPlatformIDs count");

   cl_platform_id *platforms = (cl_platform_id *)malloc(sizeof(cl_platform_id) * numPlatforms);

	checkOpenCLError(
	    clGetPlatformIDs(numPlatforms, platforms, nullptr),
	    "clGetPlatformIDs list"
	);

    cl_uint numDevices = 0;

	checkOpenCLError(clGetDeviceIDs(platforms[MyPlatFormDeivceObject.Platform],CL_DEVICE_TYPE_ALL,0,NULL,&numDevices), "clGetDeviceIDs in CreateContext");
    cl_device_id *devices = (cl_device_id*) malloc(numDevices * sizeof(cl_device_id));

	checkOpenCLError(clGetDeviceIDs(platforms[MyPlatFormDeivceObject.Platform],CL_DEVICE_TYPE_ALL,numDevices,devices,NULL), "clGetDeviceIDs in CreateContext");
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


OpenCLRuntime InitializeOpenCL(){
    cl_int err;
	ContextDevice cd = CreateContextDevice();
	cl_context context = cd.Context;
	cl_device_id device = cd.Device;
	

	#if CL_TARGET_OPENCL_VERSION >= 200
	cl_command_queue queue = clCreateCommandQueueWithProperties(context, device, nullptr, &err);
	CHECK(err, "cl_command_queue in InitializeOpenCL");
	#else
	cl_command_queue queue = clCreateCommandQueue(context, device, 0, &err);
	#endif
	return {context, device, queue};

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
    R"CLC(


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
__kernel void update_x_r(
    const index_t n,
    const scalar alpha,
    __global scalar* x,
    __global scalar* r,
    __global const scalar* p,
    __global const scalar* q)
{
    size_t i = get_global_id(0);

    if (i >= (size_t) n)
        return;

    x[i] += alpha * p[i];
    r[i] -= alpha * q[i];
}


/*
    p <- z + beta*p
*/
__kernel void update_p(
    const index_t n,
    const scalar beta,
    __global const scalar* z,
    __global scalar* p)
{
    size_t i = get_global_id(0);

    if (i >= (size_t) n)
        return;

    p[i] = z[i] + beta * p[i];
}


/*
    Parallel dot-product reduction.

    Each workgroup produces one partial sum.

    The final reduction of the relatively small array of
    partial sums is performed on the CPU in this implementation.
*/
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

    scalar value = 0.0f;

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

)CLC";


PCGOpenCL InitializePCGOpenCL(
	const OpenCLRuntime& runtime,
	SparseMatrixOpenCL& mat,
    index_t n,
    const std::vector<index_t>& row_ptr,
    const std::vector<index_t>& col_idx
	)
{
    PCGOpenCL pcg{};

    mat.n   = n;
    mat.nnz = static_cast<index_t>(col_idx.size());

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

    err =
        clBuildProgram(
            pcg.program,
            1,
            &runtime.device,
            FEM_OPENCL_BUILD_OPTIONS,
            nullptr,
            nullptr
        );

    if (err != CL_SUCCESS) {

        size_t logSize = 0;

        clGetProgramBuildInfo(
            pcg.program,
            runtime.device,
            CL_PROGRAM_BUILD_LOG,
            0,
            nullptr,
            &logSize
        );

        std::vector<char> log(logSize);

        clGetProgramBuildInfo(
            pcg.program,
            runtime.device,
            CL_PROGRAM_BUILD_LOG,
            logSize,
            log.data(),
            nullptr
        );

        std::cerr
            << "OpenCL build log:\n"
            << log.data()
            << '\n';

        checkOpenCLError(
            err,
            "clBuildProgram"
        );
    }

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
    // Fixed CSR topology
    // ========================================================

    mat.dRowPtr =
        clCreateBuffer(
            runtime.context,
            CL_MEM_READ_ONLY
            |
            CL_MEM_COPY_HOST_PTR,

            row_ptr.size()
            *
            sizeof(index_t),

            const_cast<index_t*>(
                row_ptr.data()
            ),

            &err
        );

    checkOpenCLError(
        err,
        "clCreateBuffer(row_ptr)"
    );

    mat.dColIdx =
        clCreateBuffer(
            runtime.context,
            CL_MEM_READ_ONLY
            |
            CL_MEM_COPY_HOST_PTR,

            col_idx.size()
            *
            sizeof(index_t),

            const_cast<index_t*>(
                col_idx.data()
            ),

            &err
        );

    checkOpenCLError(
        err,
        "clCreateBuffer(col_idx)"
    );

    // ========================================================
    // Matrix values
    // ========================================================

    mat.dValues =
        clCreateBuffer(
            runtime.context,
            CL_MEM_READ_WRITE,

            static_cast<size_t>(mat.nnz)
            *
            sizeof(scalar),

            nullptr,
            &err
        );

    checkOpenCLError(
        err,
        "clCreateBuffer(values)"
    );

    // ========================================================
    // Vector buffers
    // ========================================================

    const size_t vectorBytes =
        static_cast<size_t>(mat.n)
        *
        sizeof(scalar);

    auto CreateVectorBuffer =
        [&](const char* name) -> cl_mem
    {
        cl_mem buffer =
            clCreateBuffer(
                runtime.context,
                CL_MEM_READ_WRITE,
                vectorBytes,
                nullptr,
                &err
            );

        checkOpenCLError(
            err,
            name
        );

        return buffer;
    };

    pcg.dB =
        CreateVectorBuffer(
            "clCreateBuffer(b)"
        );

    pcg.dX =
        CreateVectorBuffer(
            "clCreateBuffer(x)"
        );

    pcg.dR =
        CreateVectorBuffer(
            "clCreateBuffer(r)"
        );

    pcg.dZ =
        CreateVectorBuffer(
            "clCreateBuffer(z)"
        );

    pcg.dP =
        CreateVectorBuffer(
            "clCreateBuffer(p)"
        );

    pcg.dQ =
        CreateVectorBuffer(
            "clCreateBuffer(q)"
        );

    pcg.dAx =
        CreateVectorBuffer(
            "clCreateBuffer(Ax)"
        );

    pcg.dInvDiag =
        CreateVectorBuffer(
            "clCreateBuffer(inv_diag)"
        );

    // ========================================================
    // Reduction buffer
    // ========================================================

    pcg.dPartial =
        clCreateBuffer(
            runtime.context,
            CL_MEM_READ_WRITE,

            pcg.numGroups
            *
            sizeof(scalar),

            nullptr,
            &err
        );

    checkOpenCLError(
        err,
        "clCreateBuffer(partial)"
    );

    pcg.partialHost.resize(
        pcg.numGroups
    );

    return pcg;
}


void ConfigurePersistentPCGKernelArguments(
    PCGOpenCL& pcg, SparseMatrixOpenCL& mat)
{
    // ========================================================
    // SpMV
    // ========================================================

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
            &mat.dValues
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
            &mat.dValues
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
            &pcg.dB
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

    checkOpenCLError(
        clSetKernelArg(
            pcg.kCopy,
            2,
            sizeof(cl_mem),
            &pcg.dP
        ),
        "Copy destination"
    );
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

scalar PCGDot(
    PCGOpenCL& pcg,
	SparseMatrixOpenCL& mat,
	const OpenCLRuntime& runtime,
    cl_mem a,
    cl_mem b)
{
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

    checkOpenCLError(
        clSetKernelArg(
            pcg.kDot,
            3,
            sizeof(cl_mem),
            &pcg.dPartial
        ),
        "Dot partial"
    );

    checkOpenCLError(
        clSetKernelArg(
            pcg.kDot,
            4,
            pcg.localSize
            *
            sizeof(scalar),
            nullptr
        ),
        "Dot local memory"
    );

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

    checkOpenCLError(
        clEnqueueReadBuffer(
            runtime.queue,
            pcg.dPartial,
            CL_TRUE,
            0,
            pcg.numGroups
            *
            sizeof(scalar),
            pcg.partialHost.data(),
            0,
            nullptr,
            nullptr
        ),
        "Read dot partials"
    );

#if FEM_USE_DOUBLE
    scalar sum = static_cast<scalar>(0);
#else
    /*
        Still accumulate float GPU partials in double on CPU.
    */
    double sum = 0.0;
#endif

    for (scalar v :
         pcg.partialHost)
    {
        sum += v;
    }

    return static_cast<scalar>(sum);
}

void UpdatePCGSystem(
    PCGOpenCL& pcg,
	SparseMatrixOpenCL& mat,
	const OpenCLRuntime& runtime,
    const std::vector<scalar>& values,
    const std::vector<scalar>& b)
{
    if (
        values.size()
        !=
        static_cast<size_t>(mat.nnz)
    )
    {
        throw std::runtime_error(
            "PCG values size does not match fixed CSR topology."
        );
    }

    if (
        b.size()
        !=
        static_cast<size_t>(mat.n)
    )
    {
        throw std::runtime_error(
            "PCG RHS size mismatch."
        );
    }

    // ========================================================
    // New tangent matrix values
    // ========================================================

    checkOpenCLError(
        clEnqueueWriteBuffer(
            runtime.queue,
            mat.dValues,
            CL_FALSE,
            0,

            static_cast<size_t>(
                mat.nnz
            )
            *
            sizeof(scalar),

            values.data(),

            0,
            nullptr,
            nullptr
        ),
        "Upload PCG matrix values"
    );

    // ========================================================
    // New RHS
    // ========================================================

    checkOpenCLError(
        clEnqueueWriteBuffer(
            runtime.queue,
            pcg.dB,
            CL_FALSE,
            0,

            static_cast<size_t>(
                mat.n
            )
            *
            sizeof(scalar),

            b.data(),

            0,
            nullptr,
            nullptr
        ),
        "Upload PCG RHS"
    );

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

void SetPCGInitialGuess(PCGOpenCL& pcg, SparseMatrixOpenCL& mat, const OpenCLRuntime& runtime, const std::vector<scalar>& x)
{
    if (
        x.size()
        !=
        static_cast<size_t>(mat.n)
    )
    {
        throw std::runtime_error(
            "PCG initial guess size mismatch."
        );
    }

    checkOpenCLError(
        clEnqueueWriteBuffer(
            runtime.queue,
            pcg.dX,
            CL_FALSE,
            0,

            static_cast<size_t>(
                mat.n
            )
            *
            sizeof(scalar),

            x.data(),

            0,
            nullptr,
            nullptr
        ),
        "Upload PCG initial guess"
    );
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

    size_t target = std::min<size_t>(256, maxWorkGroupSize);

    /*
        Reduction kernel wants a power of 2.
    */
    size_t result = 1;

    while ((result << 1) <= target)
        result <<= 1;

    return result;
}

// ------------------------------------------------------------
// PCG solver
// ------------------------------------------------------------

bool solvePCGOpenCL(
    PCGOpenCL& pcg,
	SparseMatrixOpenCL& mat,
	const OpenCLRuntime& runtime,
    const std::vector<scalar>& values,
    const std::vector<scalar>& b,
    std::vector<scalar>& x,
    index_t maxIterations,
    scalar tolerance)
{
    if (
        x.size()
        !=
        static_cast<size_t>(mat.n)
    )
    {
        x.assign(
            mat.n,
            static_cast<scalar>(0)
        );
    }

    // ========================================================
    // Upload the changing system
    // ========================================================

    UpdatePCGSystem(
        pcg,
		mat,
		runtime,
        values,
        b
    );

    SetPCGInitialGuess(
        pcg,
		mat,
		runtime,
        x
    );

    // ========================================================
    // r0 = b - A*x0
    // ========================================================

    PCGSpMV(
        pcg,
		runtime,
        pcg.dX,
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

    scalar rho =
        PCGDot(
            pcg,
			mat,
			runtime,
            pcg.dR,
            pcg.dZ
        );

    // ========================================================
    // ||b||
    // ========================================================

    scalar bNormSquared =
        PCGDot(
            pcg,
			mat,
			runtime,
            pcg.dB,
            pcg.dB
        );

    scalar bNorm =
        std::sqrt(
            std::max(
                bNormSquared,
                static_cast<scalar>(0)
            )
        );

    scalar normalization =
        (
            bNorm
            >
            static_cast<scalar>(1e-20)
        )
        ?
        bNorm
        :
        static_cast<scalar>(1);

    bool converged =
        false;

    // ========================================================
    // PCG iteration
    // ========================================================

    for (
        index_t iteration = 0;
        iteration < maxIterations;
        ++iteration
    )
    {
        // ----------------------------------------------------
        // q = A*p
        // ----------------------------------------------------

        PCGSpMV(
            pcg,
			runtime,
            pcg.dP,
            pcg.dQ
        );

        // ----------------------------------------------------
        // pAp = p^T A p
        // ----------------------------------------------------

        scalar pAp =
            PCGDot(
                pcg,
				mat,
				runtime,
                pcg.dP,
                pcg.dQ
            );

        if (
            pAp
            <=
            static_cast<scalar>(0)
            ||
            !std::isfinite(pAp)
        )
        {
            std::cerr
                << "PCG breakdown: pAp = "
                << pAp
                << '\n';

            break;
        }

        scalar alpha =
            rho / pAp;

        // ====================================================
        // x += alpha*p
        // r -= alpha*q
        // ====================================================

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
                sizeof(scalar),
                &alpha
            ),
            "updateXR alpha"
        );

        checkOpenCLError(
            clSetKernelArg(
                pcg.kUpdateXR,
                2,
                sizeof(cl_mem),
                &pcg.dX
            ),
            "updateXR x"
        );

        checkOpenCLError(
            clSetKernelArg(
                pcg.kUpdateXR,
                3,
                sizeof(cl_mem),
                &pcg.dR
            ),
            "updateXR r"
        );

        checkOpenCLError(
            clSetKernelArg(
                pcg.kUpdateXR,
                4,
                sizeof(cl_mem),
                &pcg.dP
            ),
            "updateXR p"
        );

        checkOpenCLError(
            clSetKernelArg(
                pcg.kUpdateXR,
                5,
                sizeof(cl_mem),
                &pcg.dQ
            ),
            "updateXR q"
        );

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

        scalar rNormSquared =
            PCGDot(
                pcg,
				mat,
				runtime,
                pcg.dR,
                pcg.dR
            );

        scalar rNorm =
            std::sqrt(
                std::max(
                    rNormSquared,
                    static_cast<scalar>(0)
                )
            );

        scalar relativeResidual =
            rNorm / normalization;

        if (
            relativeResidual
            <
            tolerance
        )
        {
            converged = true;
            break;
        }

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

        scalar rhoNew =
            PCGDot(
                pcg,
				mat,
				runtime,
                pcg.dR,
                pcg.dZ
            );

        if (
            std::abs(rho)
            <
            static_cast<scalar>(1e-30)
        )
        {
            std::cerr
                << "PCG breakdown: rho ~= 0\n";

            break;
        }

        scalar beta =
            rhoNew / rho;

        // ====================================================
        // p = z + beta*p
        // ====================================================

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
                sizeof(scalar),
                &beta
            ),
            "updateP beta"
        );

        checkOpenCLError(
            clSetKernelArg(
                pcg.kUpdateP,
                2,
                sizeof(cl_mem),
                &pcg.dZ
            ),
            "updateP z"
        );

        checkOpenCLError(
            clSetKernelArg(
                pcg.kUpdateP,
                3,
                sizeof(cl_mem),
                &pcg.dP
            ),
            "updateP p"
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

        rho =
            rhoNew;
    }

    // ========================================================
    // Only result we need back
    // ========================================================

    checkOpenCLError(
        clEnqueueReadBuffer(
            runtime.queue,
            pcg.dX,
            CL_TRUE,
            0,

            static_cast<size_t>(
                mat.n
            )
            *
            sizeof(scalar),

            x.data(),

            0,
            nullptr,
            nullptr
        ),
        "Read PCG solution"
    );

    return converged;
}


