#include "mesh.hpp"


struct FEMOpenCL {

    cl_program program = nullptr;

    cl_kernel kIntegrateAssemble = nullptr;
    cl_kernel kZero              = nullptr;
    cl_kernel kCommit            = nullptr;

    // Mesh topology
    cl_mem dElementDofs   = nullptr;
    cl_mem dElementColors = nullptr;

    cl_mem dU = nullptr;

    // Plasticity state
    cl_mem dEpCommitted    = nullptr;
    cl_mem dAlphaCommitted = nullptr;

    cl_mem dEpTrial        = nullptr;
    cl_mem dAlphaTrial     = nullptr;

    // Global system
    cl_mem dKvalues = nullptr;
    cl_mem dFint    = nullptr;

    index_t numElements    = 0;
    index_t numDofs        = 0;
    index_t numGaussPoints = 0;

    size_t elementLocalSize  = 0;
    size_t elementGlobalSize = 0;

    size_t systemLocalSize   = 0;
    size_t systemGlobalSize  = 0;
};





std::vector<index_t> FlattenElementDofs(const Mesh& mesh);


std::vector<index_t> FlattenElementColors(const Mesh& mesh);


FEMOpenCL InitializeFEMOpenCL(
    const OpenCLRuntime& runtime,
	SparseMatrixOpenCL& mat,
    const Mesh& mesh,
    const CSRTopologyRectangle& csr);

void ApplyDirichletBC(const CSRTopologyRectangle& csr,const std::vector<index_t>& fixedDofs,std::vector<scalar>& values,std::vector<scalar>& residual);




void UploadFEMDisplacement(
    const OpenCLRuntime& runtime,
    FEMOpenCL& fem,
    const std::vector<scalar>& U);

void IntegrateElementsAssembleColor(
    const OpenCLRuntime& runtime,
	SparseMatrixOpenCL& mat,
    FEMOpenCL& fem,
    const Mesh& mesh,
    const Material& material);

void ZeroFEMGlobalSystem(
    const OpenCLRuntime& runtime,
	SparseMatrixOpenCL& mat,
    FEMOpenCL& fem);


void ReadFEMGlobalSystem(
    const OpenCLRuntime& runtime,
	SparseMatrixOpenCL& mat,
    FEMOpenCL& fem,
    std::vector<scalar>& Kvalues,
    std::vector<scalar>& Fint);

scalar L2Norm(const std::vector<scalar>& x);

scalar L2NormScalar(const std::vector<scalar>& x);


scalar RelativeIncrementNorm(
    const std::vector<scalar>& dU,
    const std::vector<scalar>& U);

void BuildResidual(
    const std::vector<scalar>& externalForce,
    const std::vector<scalar>& internalForce,
    scalar loadFactor,
    std::vector<scalar>& residual);



void EvaluateFEMSystem(
    const OpenCLRuntime& runtime,
	SparseMatrixOpenCL& mat,
    FEMOpenCL& fem,
    const Mesh& mesh,
    const Material& material,
    const std::vector<scalar>& U,
    std::vector<scalar>& Kvalues,
    std::vector<scalar>& Fint);

void CommitFEMState(
    const OpenCLRuntime& runtime,
    FEMOpenCL& fem);

void SolveNonlinearProblem(
    const OpenCLRuntime& runtime,
	SparseMatrixOpenCL& mat,
    FEMOpenCL& fem,
    PCGOpenCL& pcg,

    const Mesh& mesh,
    const CSRTopologyRectangle& csr,
    const Material& material,

    const std::vector<scalar>& externalForce,
    const std::vector<index_t>& fixedDofs,

    std::vector<scalar>& U,

    index_t numLoadSteps,
    index_t maxNewtonIterations,

    scalar newtonTolerance,
    scalar pcgTolerance,

    index_t maxPCGIterations);

void AnalyticalSolve(const Mesh& mesh, const CSRTopologyRectangle& csr, const Material& material,
    const std::vector<scalar>& externalForce,
    const std::vector<index_t>& fixedDofs,
    std::vector<scalar>& U);

void DestroyFEMOpenCL(FEMOpenCL& fem);


void DestroyPCGOpenCL(
    PCGOpenCL& pcg);

void DestroyOpenCL(OpenCLRuntime& runtime);


void SaveSolution(std::vector<scalar>& U, const Mesh& mesh, std::ofstream& outfile);

