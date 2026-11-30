#include "sparse_solver.hpp"
#include "matrixfunctions.hpp"
#include <charconv>
#include <fstream>
#include <limits>
#include <string_view>

#ifndef FEM_ENABLE_VIENNACL
#define FEM_ENABLE_VIENNACL 0
#endif

#if FEM_ENABLE_VIENNACL
#define VIENNACL_WITH_OPENCL
#include <viennacl/compressed_matrix.hpp>
#include <viennacl/linalg/cg.hpp>
#include <viennacl/linalg/jacobi_precond.hpp>
#include <viennacl/linalg/maxmin.hpp>
#endif

bool ViennaCLAvailable() { return FEM_ENABLE_VIENNACL != 0; }

const char* LinearSolverName(LinearSolverBackend backend)
{
    switch (backend) {
    case LinearSolverBackend::CustomPCG: return "custom PCG";
    case LinearSolverBackend::ViennaCLCG: return "ViennaCL CG/Jacobi";
    }
    throw std::invalid_argument("Unknown linear solver backend.");
}

namespace {

LinearSolverBackend ParseSolverValue(std::string_view value)
{
    if (value == "custom") return LinearSolverBackend::CustomPCG;
    if (value == "viennacl") {
        if (!ViennaCLAvailable())
            throw std::runtime_error("ViennaCL is disabled; rebuild with WITH_VIENNACL=1 (see README.md).");
        return LinearSolverBackend::ViennaCLCG;
    }
    throw std::invalid_argument("Invalid --solver value '" + std::string(value) +
                                "'; expected custom or viennacl.");
}

template<typename T>
T ParseNumericValue(std::string_view option, std::string_view value)
{
    T result{};
    const auto parsed = std::from_chars(value.data(), value.data() + value.size(), result);
    if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size())
        throw std::invalid_argument("Invalid numeric value for " + std::string(option) +
                                    ": '" + std::string(value) + "'.");
    return result;
}

index_t ParseIntegerValue(std::string_view option, std::string_view value, index_t minimum)
{
    const index_t result = ParseNumericValue<index_t>(option, value);
    if (result < minimum)
        throw std::invalid_argument(std::string(option) + " must be at least " +
                                    std::to_string(minimum) + ".");
    return result;
}

} // namespace

std::tuple<bool, SVMType> ParseSVMOption(std::string_view option, std::string_view value)
{
    if (value == "none") return {false, SVMType::UNINITIALIZED};
    if (value == "COARSE_GRAIN_BUFFER") return {true, SVMType::COARSE_GRAIN_BUFFER};
    if (value == "FINE_GRAIN_BUFFER") return {true, SVMType::FINE_GRAIN_BUFFER};
    if (value == "FINE_GRAIN_BUFFER_ATOMICS") return {true, SVMType::FINE_GRAIN_BUFFER_ATOMICS};
    if (value == "FINE_GRAIN_SYSTEM") return {true, SVMType::FINE_GRAIN_SYSTEM};
    if (value == "FINE_GRAIN_SYSTEM_ATOMICS") return {true, SVMType::FINE_GRAIN_SYSTEM_ATOMICS};
    throw std::invalid_argument("Invalid " + std::string(option) + " value '" + std::string(value) +
                                "'; expected none, COARSE_GRAIN_BUFFER, FINE_GRAIN_BUFFER, "
                                "FINE_GRAIN_BUFFER_ATOMICS, FINE_GRAIN_SYSTEM, or FINE_GRAIN_SYSTEM_ATOMICS.");
}


LinearSolverBackend ParseLinearSolverBackend(int argc, char** argv)
{
    if (argc == 1) return LinearSolverBackend::CustomPCG;
    if (argc == 2) {
        const std::string_view option(argv[1]);
        if (option.substr(0, 9) == "--solver=")
            return ParseSolverValue(option.substr(9));
    }
    throw std::invalid_argument("Usage: executable [--solver=custom|--solver=viennacl]");
}

MainArguments_t ParseMainArguments(int argc, char** argv)
{
    MainArguments_t args;
    for (int i = 1; i < argc; ++i) {
        const std::string_view argument(argv[i]);
        const auto equals = argument.find('=');
        if (argument.substr(0, 2) != "--" || equals == std::string_view::npos ||
            equals + 1 == argument.size())
            throw std::invalid_argument("Expected --name=value, got '" + std::string(argument) + "'.");

        const auto option = argument.substr(0, equals);
        const auto value = argument.substr(equals + 1);
        if (option == "--solver") {
            args.linearSolver = ParseSolverValue(value);
        } else if (option == "--nel") {
            args.nel = ParseIntegerValue(option, value, 1);
        } else if (option == "--TractionOverYieldStress" || option == "--TractioinOverYieldStress") {
            args.tractionOverYieldStress = ParseNumericValue<scalar>(option, value);
            if (!std::isfinite(args.tractionOverYieldStress))
                throw std::invalid_argument(std::string(option) + " must be finite.");
        } else if (option == "--LoadIncrements") {
            args.loadIncrements = ParseIntegerValue(option, value, 1);
        } else if (option == "--maxNewtonIter") {
            args.maxNewtonIter = ParseIntegerValue(option, value, 1);
        } else if (option == "--maxPCGIter") {
            args.maxPCGIter = ParseIntegerValue(option, value, 0);
        } else if (option == "--svmType") {
            args.svmProtocol = ParseSVMOption(option, value);
        } else if (option == "--checkEvery") {
            args.checkEvery = ParseIntegerValue(option, value, 1);
        } else if (option == "--min_work_group_size") {
            args.minWorkGroupSize = ParseIntegerValue(option, value, 2);
        } else {
            throw std::invalid_argument("Unknown verification option '" + std::string(option) + "'.");
        }
    }
    return args;
}

#if FEM_ENABLE_VIENNACL

// A single wrapper context per runtime is important: ViennaCL caches compiled
// kernels by cl_context. Recreating the wrapper each Newton solve loses that
// cache. Explicit contexts also avoid selecting ViennaCL's default device.
struct ViennaCLContextState {
    viennacl::ocl::context context;
    cl_context sourceContext;
    cl_device_id sourceDevice;
    cl_command_queue sourceQueue;

    explicit ViennaCLContextState(const OpenCLRuntime& runtime)
        : sourceContext(runtime.context), sourceDevice(runtime.device), sourceQueue(runtime.queue)
    {
        cl_context queueContext = nullptr;
        cl_device_id queueDevice = nullptr;
        cl_command_queue_properties properties = 0;
        checkOpenCLError(clGetCommandQueueInfo(runtime.queue, CL_QUEUE_CONTEXT,
                            sizeof(queueContext), &queueContext, nullptr), "ViennaCL queue context");
        checkOpenCLError(clGetCommandQueueInfo(runtime.queue, CL_QUEUE_DEVICE,
                            sizeof(queueDevice), &queueDevice, nullptr), "ViennaCL queue device");
        checkOpenCLError(clGetCommandQueueInfo(runtime.queue, CL_QUEUE_PROPERTIES,
                            sizeof(properties), &properties, nullptr), "ViennaCL queue properties");
        if (queueContext != runtime.context || queueDevice != runtime.device ||
            (properties & CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE))
            throw std::invalid_argument("ViennaCL requires the runtime's in-order context/device queue.");
        context.add_device(runtime.device);
        context.init(runtime.context);
        context.add_queue(runtime.device, runtime.queue);
    }
};

namespace {

void ValidateBuffer(const OpenCLRuntime& runtime, cl_mem buffer, size_t required)
{
    cl_context context = nullptr;
    size_t bytes = 0;
    checkOpenCLError(clGetMemObjectInfo(buffer, CL_MEM_CONTEXT, sizeof(context), &context, nullptr),
                     "ViennaCL buffer context");
    checkOpenCLError(clGetMemObjectInfo(buffer, CL_MEM_SIZE, sizeof(bytes), &bytes, nullptr),
                     "ViennaCL buffer size");
    if (context != runtime.context || bytes < required)
        throw std::invalid_argument("ViennaCL buffers must have matching dimensions and context.");
}

std::shared_ptr<ViennaCLContextState> LibraryContext(
    const OpenCLRuntime& runtime, const SparseMatrixOpenCL& mat,
    const ResidualIncrementOpenCL& incr)
{
    static_assert(sizeof(index_t) == sizeof(cl_uint), "ViennaCL CSR requires 32-bit indices.");
    if (mat.n <= 0 || mat.nnz <= 0)
        throw std::invalid_argument("ViennaCL requires a nonempty CSR system.");
    ValidateBuffer(runtime, mat.dRowPtr, (static_cast<size_t>(mat.n) + 1) * sizeof(index_t));
    ValidateBuffer(runtime, mat.dColIdx, static_cast<size_t>(mat.nnz) * sizeof(index_t));
    ValidateBuffer(runtime, mat.dKvalues, static_cast<size_t>(mat.nnz) * sizeof(scalar));
    ValidateBuffer(runtime, incr.dResidual, static_cast<size_t>(mat.n) * sizeof(scalar));
    ValidateBuffer(runtime, incr.ddeltaU, static_cast<size_t>(mat.n) * sizeof(scalar));
    if (incr.dResidual == incr.ddeltaU)
        throw std::invalid_argument("ViennaCL RHS and output buffers must be distinct.");
    if (!runtime.viennaCLContext)
        runtime.viennaCLContext = std::make_shared<ViennaCLContextState>(runtime);
    else if (runtime.viennaCLContext->sourceContext != runtime.context ||
             runtime.viennaCLContext->sourceDevice != runtime.device ||
             runtime.viennaCLContext->sourceQueue != runtime.queue)
        throw std::invalid_argument("The OpenCL runtime changed after initializing ViennaCL.");
    return runtime.viennaCLContext;
}

} // namespace

struct ViennaCLSolver::Impl {
    using Matrix = viennacl::compressed_matrix<scalar>;
    using Vector = viennacl::vector<scalar>;
    using Preconditioner = viennacl::linalg::jacobi_precond<Matrix>;
    static_assert(std::is_constructible<Matrix, cl_mem, cl_mem, cl_mem,
                      viennacl::vcl_size_t, viennacl::vcl_size_t, viennacl::vcl_size_t,
                      viennacl::context>::value,
                  "Context-aware ViennaCL headers required; run make fetch-viennacl (see README.md).");

    // Keep the context alive until all matrix/vector handles have been released.
    std::shared_ptr<ViennaCLContextState> state;
    Matrix matrix;
    viennacl::vector_base<scalar> rhsView;
    viennacl::vector_base<scalar> outputView;
    Vector rhs;
    std::unique_ptr<Preconditioner> preconditioner;

    Impl(const OpenCLRuntime& runtime, const SparseMatrixOpenCL& mat,
         const ResidualIncrementOpenCL& incr)
        : state(LibraryContext(runtime, mat, incr)),
          matrix(mat.dRowPtr, mat.dColIdx, mat.dKvalues, mat.n, mat.n, mat.nnz,
                 viennacl::context(state->context)),
          rhsView(incr.dResidual, mat.n, 0, 1, viennacl::context(state->context)),
          outputView(incr.ddeltaU, mat.n, 0, 1, viennacl::context(state->context)),
          rhs(mat.n, viennacl::context(state->context))
    {
        // The matrix constructor retains buffers and builds small CSR-adaptive
        // row-block metadata once. It does not copy the matrix values/columns.
    }

    SparseSolveResult Solve(index_t maxIterations, scalar tolerance)
    {
        if (maxIterations < 0 || !std::isfinite(tolerance) || tolerance <= 0)
            throw std::invalid_argument("Invalid ViennaCL iteration limit or tolerance.");
        SparseSolveResult result;
        result.relativeResidual = std::numeric_limits<scalar>::infinity();
        outputView.clear(); // same zero-initial-guess contract as custom PCG
        const scalar rhsNorm = viennacl::linalg::norm_2(rhsView);
        if (!std::isfinite(rhsNorm)) return result;
        const scalar normalization = rhsNorm > static_cast<scalar>(1e-20) ? rhsNorm : scalar(1);
        const scalar target = tolerance * normalization;
        result.relativeResidual = rhsNorm / normalization;
        if (rhsNorm <= target) {
            result.converged = true;
            return result;
        }
        if (maxIterations == 0) return result;

        // Validate the Jacobi diagonal and translate the Euclidean tolerance to
        // ViennaCL's preconditioned-residual norm. For positive D:
        // ||r||/||b|| <= sqrt(dmax/dmin) * sqrt((r'D^-1 r)/(b'D^-1 b)).
        // Reuse rhs as scratch, avoiding another persistent full-size vector.
        viennacl::linalg::detail::row_info(matrix, rhs, viennacl::linalg::detail::SPARSE_ROW_DIAGONAL);
        const scalar diagonalNorm = viennacl::linalg::norm_2(rhs);
        const scalar minimum = viennacl::linalg::min(rhs);
        const scalar maximum = viennacl::linalg::max(rhs);
        if (!std::isfinite(diagonalNorm) || !std::isfinite(minimum) ||
            !std::isfinite(maximum) || minimum <= 0 || maximum <= 0)
            return result;

        if (!preconditioner)
            preconditioner = std::make_unique<Preconditioner>(matrix, viennacl::linalg::jacobi_tag());
        else
            preconditioner->init(matrix); // the tangent changes every Newton step

        rhs = rhsView; // device-to-device copy; no host-sized RHS staging
        const double relativeTolerance = static_cast<double>(target) / rhsNorm
            * std::sqrt(static_cast<double>(minimum) / maximum);
        viennacl::linalg::cg_tag tag(relativeTolerance, static_cast<unsigned int>(maxIterations));
        tag.iters(0);
        tag.error(1);
        viennacl::linalg::cg_solver<Vector> solver(tag);
        solver.set_monitor([](const Vector&, scalar error, void*) { return !std::isfinite(error); }, nullptr);
        outputView = solver(matrix, rhs, *preconditioner);
        result.iterations = static_cast<index_t>(solver.tag().iters());

        // Accept only the true, unpreconditioned residual of the returned
        // solution, not the library's recurrence/weighted error estimate.
        rhs = viennacl::linalg::prod(matrix, outputView);
        rhs -= rhsView;
        const scalar residualNorm = viennacl::linalg::norm_2(rhs);
        result.relativeResidual = residualNorm / normalization;
        result.converged = std::isfinite(residualNorm) && residualNorm <= target;
        return result;
    }
};

#else

struct ViennaCLSolver::Impl {};

#endif

ViennaCLSolver::ViennaCLSolver(const OpenCLRuntime& runtime, const SparseMatrixOpenCL& mat,
                             const ResidualIncrementOpenCL& incr)
{
#if FEM_ENABLE_VIENNACL
    impl_ = std::make_unique<Impl>(runtime, mat, incr);
#else
    (void)runtime;
    (void)mat;
    (void)incr;
    throw std::runtime_error("ViennaCL is disabled; rebuild with WITH_VIENNACL=1 (see README.md).");
#endif
}

ViennaCLSolver::~ViennaCLSolver() = default;

SparseSolveResult ViennaCLSolver::Solve(index_t maxIterations, scalar tolerance)
{
#if FEM_ENABLE_VIENNACL
    return impl_->Solve(maxIterations, tolerance);
#else
    (void)maxIterations;
    (void)tolerance;
    throw std::runtime_error("ViennaCL support was not compiled in.");
#endif
}
