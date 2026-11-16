#pragma once

#include "matrixfunctions.hpp"

enum class LinearSolverBackend {
    CustomPCG,
    ViennaCLCG
};

bool ViennaCLAvailable();
const char* LinearSolverName(LinearSolverBackend backend);
LinearSolverBackend ParseLinearSolverBackend(int argc, char** argv);

struct SparseSolveResult {
    bool converged = false;
    index_t iterations = 0;
    scalar relativeResidual = 0;
};

// CG with Jacobi preconditioning for an SPD matrix. Wraps the existing device
// CSR and output buffers. The sparsity pattern and buffer handles must stay
// fixed; values/RHS may change between solves. No host matrix is required.
class ViennaCLSolver {
public:
    ViennaCLSolver(const OpenCLRuntime& runtime, const SparseMatrixOpenCL& mat,
                  const ResidualIncrementOpenCL& incr);
    ~ViennaCLSolver();
    ViennaCLSolver(const ViennaCLSolver&) = delete;
    ViennaCLSolver& operator=(const ViennaCLSolver&) = delete;

    SparseSolveResult Solve(index_t maxIterations, scalar tolerance);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
