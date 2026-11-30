#include "femhelpers.hpp"
#include <limits>

namespace {

void Require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

void Near(scalar actual, scalar expected, const char* message)
{
    Require(std::isfinite(actual) &&
            std::abs(actual - expected) <= 1e-10 * std::max<scalar>(1, std::abs(expected)),
            message);
}

template<typename T>
void Write(const OpenCLRuntime& runtime, cl_mem buffer, const std::vector<T>& values)
{
    checkOpenCLError(clEnqueueWriteBuffer(runtime.queue, buffer, CL_TRUE, 0,
                        values.size() * sizeof(T), values.data(), 0, nullptr, nullptr), "Test upload");
}

template<typename T>
T Read(const OpenCLRuntime& runtime, cl_mem buffer)
{
    T value{};
    checkOpenCLError(clEnqueueReadBuffer(runtime.queue, buffer, CL_TRUE, 0,
                        sizeof(T), &value, 0, nullptr, nullptr), "Test readback");
    return value;
}

void TestMainArguments()
{
    const auto parse = [](std::initializer_list<const char*> options) {
        std::vector<std::string> storage{"verification2Dquad"};
        for (const char* option : options) storage.emplace_back(option);
        std::vector<char*> argv;
        for (auto& argument : storage) argv.push_back(argument.data());
        return ParseMainArguments(static_cast<int>(argv.size()), argv.data());
    };

    const auto defaults = parse({});
    Require(defaults.linearSolver == LinearSolverBackend::CustomPCG && defaults.nel == 20000 &&
            defaults.loadIncrements == 50 && defaults.maxNewtonIter == 55 &&
            defaults.maxPCGIter == 15000 && defaults.checkEvery == 72 &&
            defaults.minWorkGroupSize == 256, "Verification argument defaults changed");
    Near(defaults.tractionOverYieldStress, 1.2, "Wrong default traction ratio");

    // The requested invocation, including its original spelling of traction.
    const auto example = parse({"--solver=custom", "--nel=20000", "--TractioinOverYieldStress=1.2",
                                "--LoadIncrements=50", "--maxNewtonIter=55", "--maxPCGIter=15000",
                                "--checkEvery=90", "--min_work_group_size=256"});
    Require(example.linearSolver == LinearSolverBackend::CustomPCG && example.nel == 20000 &&
            example.loadIncrements == 50 && example.maxNewtonIter == 55 &&
            example.maxPCGIter == 15000 && example.checkEvery == 90 &&
            example.minWorkGroupSize == 256, "Requested verification invocation was parsed incorrectly");
    Near(example.tractionOverYieldStress, 1.2, "Traction spelling alias was not accepted");

    const int previousWorkGroupSize = min_work_group_size;
    const auto changed = parse({"--min_work_group_size=64", "--checkEvery=7", "--maxPCGIter=321",
                                "--maxNewtonIter=9", "--LoadIncrements=3",
                                "--TractionOverYieldStress=8.5e-1", "--nel=18", "--solver=custom"});
    Require(changed.linearSolver == LinearSolverBackend::CustomPCG && changed.nel == 18 &&
            changed.loadIncrements == 3 && changed.maxNewtonIter == 9 && changed.maxPCGIter == 321 &&
            changed.checkEvery == 7 && changed.minWorkGroupSize == 64,
            "Verification options depend on order or failed to override defaults");
    Near(changed.tractionOverYieldStress, 0.85, "Scientific-notation traction ratio was parsed incorrectly");
    Require(min_work_group_size == previousWorkGroupSize, "Parsing unexpectedly changed the runtime");

    const auto partial = parse({"--nel=8"});
    Require(partial.nel == 8 && partial.checkEvery == defaults.checkEvery &&
            partial.minWorkGroupSize == defaults.minWorkGroupSize, "Omitted options lost their defaults");
    Require(parse({"--maxPCGIter=0"}).maxPCGIter == 0, "Zero PCG iteration limit was rejected");
    Require(parse({"--min_work_group_size=300"}).minWorkGroupSize == 300,
            "The requested work-group cap was modified during parsing");
    Near(parse({"--TractionOverYieldStress=0"}).tractionOverYieldStress, 0, "Zero traction was rejected");
    Near(parse({"--TractionOverYieldStress=-0.5"}).tractionOverYieldStress, -0.5,
         "Signed traction was rejected");

    for (const char* option : {"--solver=unknown", "--nel=0", "--nel=-8", "--nel=8.5", "--nel=8x",
                              "--nel=99999999999999999999999", "--LoadIncrements=0", "--LoadIncrements=-1",
                              "--maxNewtonIter=0", "--maxPCGIter=-1", "--checkEvery=0",
                              "--min_work_group_size=0", "--min_work_group_size=1", "--min_work_group_size=-1",
                              "--min_work_group_size=64x", "--TractionOverYieldStress=nan",
                              "--TractionOverYieldStress=inf", "--TractionOverYieldStress=1e999",
                              "--TractioinOverYieldStress=1.2x", "--unknown=1", "--nel", "--nel=", "nel=8"}) {
        bool rejected = false;
        try { parse({option}); } catch (const std::invalid_argument&) { rejected = true; }
        Require(rejected, "Malformed or out-of-range verification option was accepted");
    }
    if (ViennaCLAvailable()) {
        Require(parse({"--nel=8", "--solver=viennacl"}).linearSolver == LinearSolverBackend::ViennaCLCG,
                "ViennaCL could not be selected alongside verification options");
    } else {
        bool rejected = false;
        try { parse({"--solver=viennacl"}); } catch (const std::runtime_error&) { rejected = true; }
        Require(rejected, "Unavailable ViennaCL backend was accepted by the main argument parser");
    }
}

struct Solver {
    const OpenCLRuntime& runtime;
    SparseMatrixOpenCL mat{};
    ResidualIncrementOpenCL incr{};
    PCGOpenCL pcg{};

    Solver(const OpenCLRuntime& runtime, bool svm, SVMType type, cl_bool blocking)
        : runtime(runtime)
    {
        const CSRTopologyRectangle csr{3, {0, 2, 5, 7}, {0, 1, 0, 1, 2, 1, 2}};
        std::array<SVMType, 5> order;
        order.fill(type); // Exercise this exact type, or the no-capability fallback.
        pcg = InitializePCGOpenCL(runtime, mat, incr, csr, 7, 4, blocking, svm, order);
        Require(pcg.flagHandler.usingSVM == (svm && type != SVMType::UNINITIALIZED),
                "Unexpected SVM fallback");
        if (pcg.flagHandler.usingSVM)
            Require(pcg.flagHandler.selectedSVM == type, "Wrong SVM type selected");
    }

    ~Solver()
    {
        DestroyPCGOpenCL(pcg, runtime);
        DestroyResidualIncrement(incr);
        DestroySparseMatrix(mat);
        // Explicit cleanup is also safe on already-empty objects.
        DestroyPCGOpenCL(pcg, runtime);
        DestroyResidualIncrement(incr);
        DestroySparseMatrix(mat);
    }

    bool Solve(index_t iterations, index_t checkEvery)
    {
        return solvePCGOpenCL(pcg, mat, runtime, incr, iterations, checkEvery, 1e-10);
    }

    std::vector<scalar> Solution()
    {
        std::vector<scalar> result(3);
        checkOpenCLError(clEnqueueReadBuffer(runtime.queue, incr.ddeltaU, CL_TRUE, 0,
                            result.size() * sizeof(scalar), result.data(), 0, nullptr, nullptr),
                         "Read test solution");
        for (scalar value : result) Require(std::isfinite(value), "Nonfinite PCG solution");
        return result;
    }
};

void TestSolver(const OpenCLRuntime& runtime, bool svm, SVMType type, cl_bool blocking)
{
    Solver solver(runtime, svm, type, blocking);
    const std::vector<scalar> matrix{4, 1, 1, 3, 1, 1, 2};
    const std::vector<scalar> rhs{6, 10, 8}; // A * [1, 2, 3]
    Write(runtime, solver.mat.dKvalues, matrix);
    Write(runtime, solver.incr.dResidual, rhs);
    Require(solver.Solve(7, 4), "SPD solve failed");
    auto x = solver.Solution();
    for (index_t i = 0; i < 3; ++i) Near(x[i], i + 1, "Wrong SPD solution");
    Near(4*x[0] + x[1], rhs[0], "True residual row 0");
    Near(x[0] + 3*x[1] + x[2], rhs[1], "True residual row 1");
    Near(x[1] + 2*x[2], rhs[2], "True residual row 2");

    // The iteration cap must win over a larger host-check interval.
    Require(!solver.Solve(1, 8), "PCG exceeded maxIterations");
    solver.Solution();
    Require(!solver.Solve(0, 4), "Nonzero RHS converged without an iteration");
    for (scalar value : solver.Solution()) Near(value, 0, "Initial guess was not reset");
    Require(solver.Solve(3, 2), "Final short batch was not checked");

    // Exact convergence on iteration one must survive the rest of the batch.
    Write(runtime, solver.mat.dKvalues, std::vector<scalar>{1, 0, 0, 1, 0, 0, 1});
    Require(solver.Solve(7, 7), "Exact early convergence was lost");
    x = solver.Solution();
    for (index_t i = 0; i < 3; ++i) Near(x[i], rhs[i], "Queued iterations changed converged x");

    Write(runtime, solver.incr.dResidual, std::vector<scalar>(3, 0));
    Require(solver.Solve(0, 7), "Zero RHS did not converge initially");
    for (scalar value : solver.Solution()) Near(value, 0, "Zero RHS solution was not zero");

    // Positive diagonal, but a negative-curvature direction: p^T A p < 0.
    Write(runtime, solver.mat.dKvalues, std::vector<scalar>{1, 2, 2, 1, 2, 2, 1});
    Write(runtime, solver.incr.dResidual, std::vector<scalar>{1, -1, 0});
    Require(!solver.Solve(7, 7), "Indefinite system reported convergence");
    Require(CheckPCGConvergence(solver.pcg, runtime) & PCG_PAP_FAILED, "Missing pAp failure flag");
    for (scalar value : solver.Solution()) Near(value, 0, "Breakdown advanced x");

    Write(runtime, solver.mat.dKvalues, std::vector<scalar>(7, 0));
    Require(!solver.Solve(7, 7), "Zero preconditioner reported convergence");
    Require(CheckPCGConvergence(solver.pcg, runtime) & PCG_RHO_FAILED, "Missing rho failure flag");

    bool rejected = false;
    try { solver.Solve(7, 0); } catch (const std::invalid_argument&) { rejected = true; }
    Require(rejected, "Zero check interval was accepted");

    // Exercise identical criteria in the ordinary and atomic flag kernels.
    ConfigurePersistentPCGKernelArguments(solver.pcg, solver.mat, solver.incr, 0.5);
    const auto flags = [&](scalar pap, scalar r2, scalar b2, scalar rho) {
        Write(runtime, solver.pcg.dPAP, std::vector<scalar>{pap});
        Write(runtime, solver.pcg.dRNormSquared, std::vector<scalar>{r2});
        Write(runtime, solver.pcg.dBNormSquared, std::vector<scalar>{b2});
        Write(runtime, solver.pcg.dRho, std::vector<scalar>{rho});
        Write(runtime, solver.pcg.dIterationFlags, std::vector<PCGFlag>{PCG_VALUE_SET});
        const PCGFlag flag = CheckPCGConvergence(solver.pcg, runtime);
        Require(flag & PCG_VALUE_SET, "Flag publication missing value-set bit");
        return flag;
    };
    Require(flags(1, 1, 4, 1) == (PCG_VALUE_SET | PCG_RELATIVE_RESIDUAL_CONVERGED),
            "Squared residual threshold is inconsistent");
    Require(flags(0, 0, 0, 0) == (PCG_VALUE_SET | PCG_RELATIVE_RESIDUAL_CONVERGED),
            "Zero residual must take precedence over breakdown");
    Require(flags(1, 1, 4, -1) & PCG_RELATIVE_RESIDUAL_CONVERGED,
            "Convergence should take precedence over zero/invalid rho");
    Require(flags(1, 4, 4, -1) & PCG_RHO_FAILED, "Negative rho was accepted");
    Require(flags(1, 4, 4, 1e-31) & PCG_RHO_FAILED, "Tiny rho was accepted");
    const scalar nan = std::numeric_limits<scalar>::quiet_NaN();
    const scalar inf = std::numeric_limits<scalar>::infinity();
    Require(flags(nan, 4, 4, 1) & PCG_PAP_FAILED, "NaN pAp was accepted");
    Require(flags(inf, 4, 4, 1) & PCG_PAP_FAILED, "Infinite pAp was accepted");
    Require(flags(1, nan, 4, 1) == (PCG_VALUE_SET | PCG_RHO_FAILED), "NaN residual converged");
    Require(flags(1, 4, inf, 1) == (PCG_VALUE_SET | PCG_RHO_FAILED), "Infinite RHS norm converged");
    Require(flags(1, 4, 4, nan) & PCG_RHO_FAILED, "NaN rho was accepted");
    Require(flags(1, 4, 4, inf) & PCG_RHO_FAILED, "Infinite rho was accepted");
}

void TestReductions(const OpenCLRuntime& runtime, index_t count)
{
    ReductionOpenCL reduction(runtime, count);
    NormResidualScalars norms(runtime, reduction);
    std::vector<scalar> values(count), doubled(count);
    long double sum = 0;
    scalar maximum = 0;
    for (index_t i = 0; i < count; ++i) {
        values[i] = static_cast<scalar>((i % 101) - 50) / 7;
        if (i == count - 1) values[i] = -12345;
        doubled[i] = 2 * values[i];
        sum += static_cast<long double>(values[i]) * values[i];
        maximum = std::max(maximum, std::abs(values[i]));
    }
    cl_int err;
    cl_mem input = clCreateBuffer(runtime.context, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                                  values.size() * sizeof(scalar), values.data(), &err);
    checkOpenCLError(err, "Create reduction test input");
    cl_mem other = clCreateBuffer(runtime.context, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                                  doubled.size() * sizeof(scalar), doubled.data(), &err);
    checkOpenCLError(err, "Create reduction test denominator");
    scalar norm = 0, maxValue = 0;
    reduction.DeviceL2Norm(runtime, input, &norm, norms.dresidualNorm);
    Near(norm, static_cast<scalar>(std::sqrt(sum)), "Device L2 norm differs from CPU reference");
    reduction.DeviceMaxAbs(runtime, input, &maxValue, norms.dMaxDisplacement);
    Near(maxValue, maximum, "Device maximum differs from CPU reference");
    norms.RelativeIncrementNorm(runtime, input, other, norms.dDisplacementCorrection);
    Near(Read<scalar>(runtime, norms.dDisplacementCorrection), 0.5, "Relative increment norm is wrong");

    Write(runtime, other, std::vector<scalar>(count, 0));
    norms.RelativeIncrementNorm(runtime, input, other, norms.dDisplacementCorrection);
    Near(Read<scalar>(runtime, norms.dDisplacementCorrection), norm / 1e-12, "Zero denominator not clamped");
    Write(runtime, input, std::vector<scalar>(count, 0));
    norms.RelativeIncrementNorm(runtime, input, other, norms.dDisplacementCorrection);
    Near(Read<scalar>(runtime, norms.dDisplacementCorrection), 0, "Zero increment norm is not zero");
    reduction.DeviceMaxAbs(runtime, input, &maxValue, norms.dMaxDisplacement);
    Near(maxValue, 0, "Zero displacement maximum is not zero");
    clReleaseMemObject(input);
    clReleaseMemObject(other);
}

struct SharedSystem {
    SparseMatrixOpenCL mat{};
    ResidualIncrementOpenCL incr{};
    ~SharedSystem() {
        DestroyResidualIncrement(incr);
        DestroySparseMatrix(mat);
    }
};

void TestFEMColorAssembly(const OpenCLRuntime& runtime, index_t nx, index_t ny)
{
    SharedSystem system;
    FEMOpenCL fem{};
    try {
        Mesh mesh = CreateRectangularMesh(nx, ny, 1);
        const auto csr = CreateStructuredCSRTopologyRectangle(mesh);
        Material material = steel_mpaunits;
        material.E = 2100;
        material.thickness = 0.7;

        std::vector<scalar> displacement(mesh.numDofs);
        for (index_t node = 0; node < mesh.numNodes; ++node) {
            const scalar x = mesh.nodes[node].x;
            const scalar y = mesh.nodes[node].y;
            displacement[2 * node] = 1e-5 * (x + 0.1 * y + 0.02 * x * y / (ny + 1));
            displacement[2 * node + 1] = 1e-5 * (-0.2 * y + 0.03 * x * x / (nx + 1));
        }

        // Independent elastic reference: full B^T C B quadrature on the CPU,
        // followed by serial assembly in mesh order, with no color indexing.
        const scalar modulus = material.E / (1 - material.nu * material.nu);
        const scalar C[3][3] = {
            {modulus, modulus * material.nu, 0},
            {modulus * material.nu, modulus, 0},
            {0, 0, material.E / (2 * (1 + material.nu))}
        };
        const scalar sx[4] = {-1, 1, 1, -1};
        const scalar sy[4] = {-1, -1, 1, 1};
        const scalar g = 1 / std::sqrt(static_cast<scalar>(3));
        scalar elementK[8][8]{};
        for (scalar xi : {-g, g}) {
            for (scalar eta : {-g, g}) {
                scalar B[3][8]{};
                for (index_t a = 0; a < 4; ++a) {
                    const scalar dx = sx[a] * (1 + sy[a] * eta) / (2 * mesh.h);
                    const scalar dy = sy[a] * (1 + sx[a] * xi) / (2 * mesh.h);
                    B[0][2*a] = B[2][2*a+1] = dx;
                    B[1][2*a+1] = B[2][2*a] = dy;
                }
                const scalar weight = mesh.h * mesh.h * material.thickness / 4;
                for (index_t i = 0; i < 8; ++i)
                    for (index_t j = 0; j < 8; ++j)
                        for (index_t a = 0; a < 3; ++a)
                            for (index_t b = 0; b < 3; ++b)
                                elementK[i][j] += weight * B[a][i] * C[a][b] * B[b][j];
            }
        }
        std::vector<scalar> expectedK(csr.colIdx.size(), 0), expectedF(mesh.numDofs, 0);
        for (const auto& element : mesh.elements) {
            for (index_t i = 0; i < 8; ++i) {
                const index_t row = element.dof[i];
                const auto begin = csr.colIdx.begin() + csr.rowPtr[row];
                const auto end = csr.colIdx.begin() + csr.rowPtr[row + 1];
                for (index_t j = 0; j < 8; ++j) {
                    const index_t col = element.dof[j];
                    const auto entry = std::lower_bound(begin, end, col);
                    Require(entry != end && *entry == col, "Reference assembly entry is missing");
                    expectedK[entry - csr.colIdx.begin()] += elementK[i][j];
                    expectedF[row] += elementK[i][j] * displacement[col];
                }
            }
        }

        InitializeSparseSystemOpenCL(runtime, system.mat, system.incr, csr);
        fem = InitializeFEMOpenCL(runtime, system.mat, system.incr,
                                 std::vector<scalar>(mesh.numDofs, 0), {}, mesh, material);
        Write(runtime, fem.dU, displacement);
        const scalar poison = std::numeric_limits<scalar>::quiet_NaN();
        const size_t gaussPoints = static_cast<size_t>(fem.numGaussPoints);
        Write(runtime, system.mat.dKvalues, std::vector<scalar>(expectedK.size(), poison));
        Write(runtime, fem.dFint, std::vector<scalar>(expectedF.size(), poison));
        Write(runtime, fem.dEpTrial, std::vector<scalar>(6 * gaussPoints, poison));
        Write(runtime, fem.dAlphaTrial, std::vector<scalar>(gaussPoints, poison));

        EvaluateFEMSystem(runtime, system.mat, fem, mesh, material, system.incr);
        const auto compare = [&](cl_mem buffer, const std::vector<scalar>& expected, const char* message) {
            std::vector<scalar> actual(expected.size());
            checkOpenCLError(clEnqueueReadBuffer(runtime.queue, buffer, CL_TRUE, 0,
                                actual.size() * sizeof(scalar), actual.data(), 0, nullptr, nullptr),
                             "Read color assembly test output");
            for (size_t i = 0; i < actual.size(); ++i) Near(actual[i], expected[i], message);
        };
        compare(system.mat.dKvalues, expectedK, "Colored stiffness differs from serial CPU assembly");
        compare(fem.dFint, expectedF, "Colored internal force differs from serial CPU assembly");
        // Poisoning detects any skipped element/Gauss point, including empty
        // colors, odd grid dimensions, and padded multi-workgroup launches.
        compare(fem.dEpTrial, std::vector<scalar>(6 * gaussPoints, 0), "Elastic trial strain is wrong");
        compare(fem.dAlphaTrial, std::vector<scalar>(gaussPoints, 0), "Elastic trial hardening is wrong");
        DestroyFEMOpenCL(fem);
    } catch (...) {
        DestroyFEMOpenCL(fem);
        throw;
    }
}

void TestViennaCL(const OpenCLRuntime& runtime)
{
    SharedSystem system;
    {
        // Padded vectors and multiple CSR-adaptive blocks, with no retained host
        // topology. A tridiagonal SPD matrix has the known solution x_i = 1.
        constexpr index_t n = 257;
        CSRTopologyRectangle csr{n, {0}, {}};
        for (index_t row = 0; row < n; ++row) {
            for (index_t col = std::max(0, row - 1); col <= std::min(n - 1, row + 1); ++col)
                csr.colIdx.push_back(col);
            csr.rowPtr.push_back(static_cast<index_t>(csr.colIdx.size()));
        }
        InitializeSparseSystemOpenCL(runtime, system.mat, system.incr, csr);
    }
    const index_t n = system.mat.n;
    std::vector<scalar> values, rhs(n, 2);
    for (index_t row = 0; row < n; ++row) {
        if (row > 0) values.push_back(-1);
        values.push_back(4);
        if (row + 1 < n) values.push_back(-1);
    }
    rhs.front() = rhs.back() = 3;
    Write(runtime, system.mat.dKvalues, values);
    Write(runtime, system.incr.dResidual, rhs);
    {
        ViennaCLSolver solver(runtime, system.mat, system.incr);
        auto result = solver.Solve(100, 1e-11);
        Require(result.converged && result.iterations > 0 && result.iterations <= 100,
                "ViennaCL SPD solve failed");
        std::vector<scalar> x(n);
        const auto readSolution = [&] {
            checkOpenCLError(clEnqueueReadBuffer(runtime.queue, system.incr.ddeltaU, CL_TRUE, 0,
                                x.size() * sizeof(scalar), x.data(), 0, nullptr, nullptr),
                             "ViennaCL test solution");
        };
        readSolution();
        for (scalar value : x) Near(value, 1, "Wrong ViennaCL SPD solution");
        long double residual2 = 0, rhs2 = 0;
        for (index_t i = 0; i < n; ++i) {
            scalar residual = 4*x[i] - rhs[i];
            if (i > 0) residual -= x[i-1];
            if (i + 1 < n) residual -= x[i+1];
            residual2 += residual * residual;
            rhs2 += rhs[i] * rhs[i];
        }
        Require(std::sqrt(residual2 / rhs2) <= 1e-11, "ViennaCL true residual exceeds tolerance");
        result = solver.Solve(1, 1e-11);
        Require(!result.converged && result.iterations == 1, "ViennaCL exceeded iteration cap");
        Require(!solver.Solve(0, 1e-11).converged, "ViennaCL nonzero RHS converged without iterations");
        readSolution();
        for (scalar value : x) Near(value, 0, "ViennaCL did not reset the initial guess");

        // Change both the tangent and its diagonal after constructing the
        // wrapper: all data must be live, and Jacobi must be rebuilt.
        values.clear();
        for (index_t row = 0; row < n; ++row) {
            if (row > 0) values.push_back(0);
            const scalar diagonal = row % 2 ? 1e-3 : 1e3;
            values.push_back(diagonal);
            rhs[row] = diagonal * (row + 1);
            if (row + 1 < n) values.push_back(0);
        }
        Write(runtime, system.mat.dKvalues, values);
        Write(runtime, system.incr.dResidual, rhs);
        Require(solver.Solve(5, 1e-10).converged, "ViennaCL reused a stale matrix/preconditioner");
        readSolution();
        for (index_t i = 0; i < n; ++i) Near(x[i], i + 1, "Wrong updated ViennaCL solution");

        Write(runtime, system.incr.dResidual, std::vector<scalar>(n, 0));
        result = solver.Solve(0, 1e-10);
        Require(result.converged && result.iterations == 0, "ViennaCL zero RHS failed");
        readSolution();
        for (scalar value : x) Near(value, 0, "ViennaCL zero RHS returned nonzero x");
        Write(runtime, system.incr.dResidual, std::vector<scalar>(n, 1e-25));
        Require(solver.Solve(0, 1e-10).converged, "ViennaCL small-RHS absolute tolerance differs");

        Write(runtime, system.incr.dResidual, std::vector<scalar>(n, 1));
        Write(runtime, system.mat.dKvalues, std::vector<scalar>(values.size(), 0));
        Require(!solver.Solve(5, 1e-10).converged, "ViennaCL accepted a zero diagonal");
        rhs[0] = std::numeric_limits<scalar>::quiet_NaN();
        Write(runtime, system.incr.dResidual, rhs);
        Require(!solver.Solve(5, 1e-10).converged, "ViennaCL accepted a nonfinite RHS");
        bool rejected = false;
        try { solver.Solve(-1, 1e-10); } catch (const std::invalid_argument&) { rejected = true; }
        Require(rejected, "ViennaCL accepted a negative iteration limit");
    }
    // Destroying a wrapper must leave application-owned buffers usable, and a
    // second wrapper must reuse the runtime's program cache correctly.
    Write(runtime, system.mat.dKvalues, values);
    Write(runtime, system.incr.dResidual, std::vector<scalar>(n, 0));
    ViennaCLSolver second(runtime, system.mat, system.incr);
    Require(second.Solve(0, 1e-10).converged, "ViennaCL wrapper lifetime corrupted shared buffers");
}

std::vector<scalar> TestFEMHostLifetimes(const OpenCLRuntime& runtime, LinearSolverBackend backend)
{
    SharedSystem system;
    FEMOpenCL fem{};
    PCGOpenCL pcg{};
    const auto cleanup = [&] {
        DestroyPCGOpenCL(pcg, runtime);
        DestroyFEMOpenCL(fem);
    };
    try {
        Mesh mesh = CreateRectangularMesh(0.5, 1, 0.25); // eight elements
        {
            const auto csr = CreateStructuredCSRTopologyRectangle(mesh);
            InitializeSparseSystemOpenCL(runtime, system.mat, system.incr, csr);
        }
        Material material = steel_mpaunits;
        material.E = 2100;
        {
            const auto force = CreateExternalForce(mesh, 20, VerticalBoundary::Right);
            const auto fixed = CreateDirichletDofsVerification(mesh);
            fem = InitializeFEMOpenCL(runtime, system.mat, system.incr, force, fixed, mesh, material);
        }
        Require(mesh.elements.empty() && mesh.elements.capacity() == 0,
                "Uploaded element storage was retained");
        Require(mesh.nodes.size() == static_cast<size_t>(mesh.numNodes), "Node coordinates were lost");
        std::vector<scalar> expected, solution;
        AnalyticalSolveRectangle(mesh, material, 20, expected);
        if (backend == LinearSolverBackend::CustomPCG) {
            // Omitting the option exercises the default backend.
            SolveNonlinearProblem(runtime, system.mat, fem, pcg, mesh, material, solution,
                                  system.incr, 2, 8, 1e-9, 1e-11, 300, 8);
            Require(pcg.program != nullptr, "Default backend did not initialize custom PCG");
        } else {
            SolveNonlinearProblem(runtime, system.mat, fem, pcg, mesh, material, solution,
                                  system.incr, 2, 8, 1e-9, 1e-11, 300, 8, backend);
            Require(pcg.program == nullptr && pcg.dR == nullptr,
                    "ViennaCL path allocated unused custom PCG workspace");
        }
        for (size_t i = 0; i < solution.size(); ++i)
            Near(solution[i], expected[i], "FEM solution differs from the analytical field");
        cleanup();
        return solution;
    } catch (...) {
        cleanup();
        throw;
    }
}

} // namespace

int main()
{
    OpenCLRuntime runtime{};
    try {
        TestMainArguments();
        std::cout << "PASS: verification options, defaults, aliases, and invalid inputs\n";
        runtime = InitializeOpenCL();
        cl_device_svm_capabilities capabilities = 0;
        cl_int status = clGetDeviceInfo(runtime.device, CL_DEVICE_SVM_CAPABILITIES,
                                        sizeof(capabilities), &capabilities, nullptr);
        if (status != CL_INVALID_VALUE) checkOpenCLError(status, "Test SVM capabilities");
        for (cl_bool blocking : {CL_FALSE, CL_TRUE}) {
            TestSolver(runtime, false, SVMType::UNINITIALIZED, blocking);
            TestSolver(runtime, true, SVMType::UNINITIALIZED, blocking);
            std::cout << "PASS: ordinary buffers and SVM fallback, blocking=" << blocking << '\n';
            for (SVMType type : DefaultSVMOrder) {
                auto required = static_cast<cl_device_svm_capabilities>(type);
                if ((capabilities & required) != required) {
                    std::cout << "SKIP: unsupported SVM capabilities " << required << '\n';
                    continue;
                }
                TestSolver(runtime, true, type, blocking);
                std::cout << "PASS: SVM capabilities " << required << ", blocking=" << blocking << '\n';
            }
        }
        const index_t local = static_cast<index_t>(chooseLocalSize(runtime.device));
        for (index_t count : {1, local + 1, local * local + 3}) TestReductions(runtime, count);
        std::cout << "PASS: single-element, padded, and multilevel device reductions\n";
        for (const auto& shape : {std::pair<index_t, index_t>{1, 1}, {1, 5}, {5, 1},
                                  {3, 5}, {4, 5}, {5, 4}, {33, 17}}) {
            TestFEMColorAssembly(runtime, shape.first, shape.second);
            std::cout << "PASS: " << shape.first << 'x' << shape.second
                      << " colored assembly against serial CPU reference\n";
        }
        const auto customSolution = TestFEMHostLifetimes(runtime, LinearSolverBackend::CustomPCG);
        std::cout << "PASS: default PCG FEM solve after host topology/element deallocation\n";
        if (ViennaCLAvailable()) {
            TestViennaCL(runtime);
            const auto librarySolution = TestFEMHostLifetimes(runtime, LinearSolverBackend::ViennaCLCG);
            for (size_t i = 0; i < customSolution.size(); ++i)
                Near(librarySolution[i], customSolution[i], "FEM solver backends disagree");
            std::cout << "PASS: ViennaCL live CSR buffers, tolerances, iteration limits, and FEM integration\n";

            // An independently owned context on the selected device catches
            // accidental use of a global/default ViennaCL context or queue.
            OpenCLRuntime other{};
            try {
                cl_int err;
                other.device = runtime.device;
                other.context = clCreateContext(nullptr, 1, &other.device, nullptr, nullptr, &err);
                checkOpenCLError(err, "Create independent test context");
                other.queue = clCreateCommandQueueWithProperties(other.context, other.device, nullptr, &err);
                checkOpenCLError(err, "Create independent test queue");
                TestViennaCL(other);
                DestroyOpenCL(other);
            } catch (...) {
                DestroyOpenCL(other);
                throw;
            }
            std::cout << "PASS: ViennaCL independent context/queue\n";
        } else {
            bool rejected = false;
            try { ViennaCLSolver unavailable(runtime, {}, {}); }
            catch (const std::runtime_error&) { rejected = true; }
            Require(rejected, "Disabled ViennaCL backend did not report its missing dependency");
            std::cout << "PASS: explicit error for disabled ViennaCL backend\n";
        }
        DestroyOpenCL(runtime);
        std::cout << "All OpenCL regression tests passed.\n";
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        DestroyOpenCL(runtime);
        std::cerr << "Test failure: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
