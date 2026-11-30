#pragma once

#include "matrixfunctions.hpp"
#include "mesh.hpp"
#include "sparse_solver.hpp"
#include "types.hpp"
#include <initializer_list>



struct FEMOpenCL {

    cl_program program = nullptr;

    cl_kernel kIntegrateAssemble = nullptr;
    cl_kernel kZero              = nullptr;
    cl_kernel kCommit            = nullptr;
    cl_kernel kBuildResidual     = nullptr;
	cl_kernel kApplyMatrixBC	 = nullptr;
	cl_kernel kApplyResidualBC	 = nullptr;
	cl_kernel kUpdateDisplacement = nullptr;

	

    // Mesh topology
    cl_mem dElementDofs   = nullptr;


    cl_mem dU = nullptr;
	//NEW ONES v
	cl_mem dFext = nullptr;
	cl_mem dFixedMask = nullptr;
    cl_mem dFint    = nullptr;
	//NEW ONES^

    // Plasticity state
    cl_mem dEpCommitted    = nullptr;
    cl_mem dAlphaCommitted = nullptr;

    cl_mem dEpTrial        = nullptr;
    cl_mem dAlphaTrial     = nullptr;


    //cl_mem dKvalues = nullptr;

    index_t numElements    = 0;
    index_t numDofs        = 0;
    index_t numGaussPoints = 0;

    size_t elementLocalSize  = 0;

    size_t systemLocalSize   = 0;
    size_t systemGlobalSize  = 0;

	size_t rightHandVectorGlobalSize = 0;

};


struct NonlinearProblem_t {
    const OpenCLRuntime& runtime;
	SparseMatrixOpenCL& mat;
    FEMOpenCL& fem;
    PCGOpenCL& pcg;

    const Mesh& mesh;
    const Material& material;

	std::vector<scalar>& solution;
	ResidualIncrementOpenCL& incr;

    index_t numLoadSteps;
    index_t maxNewtonIterations;

    scalar newtonTolerance;
    scalar pcgTolerance;

    index_t maxPCGIterations;
	index_t checkEveryPCGIteration;
    LinearSolverBackend linearSolver = LinearSolverBackend::CustomPCG;

	NonlinearProblem_t( 
	    const OpenCLRuntime& runtime,
		SparseMatrixOpenCL& mat,
	    FEMOpenCL& fem,
	    PCGOpenCL& pcg,
	
	    const Mesh& mesh,
	    const Material& material,
	
		std::vector<scalar>& solution,
		ResidualIncrementOpenCL& incr,
	
	    index_t numLoadSteps,
	    index_t maxNewtonIterations,
	
	    scalar newtonTolerance,
	    scalar pcgTolerance,
	
	    index_t maxPCGIterations,
		index_t checkEveryPCGIteration,
	    LinearSolverBackend linearSolver = LinearSolverBackend::CustomPCG
			) : 
	    		runtime(runtime),
				mat(mat),
	    		fem(fem),
	    		pcg(pcg),
	
	    		mesh(mesh),
	    		material(material),
	
				solution(solution),
				incr(incr),
	
	    		numLoadSteps(numLoadSteps),
	    		maxNewtonIterations(maxNewtonIterations),
	
	    		newtonTolerance(newtonTolerance),
	    		pcgTolerance(pcgTolerance),
	
	    		maxPCGIterations(maxPCGIterations),
				checkEveryPCGIteration(checkEveryPCGIteration),
	    		linearSolver(linearSolver)
			{};
};


std::vector<index_t> FlattenElementDofs(const Mesh& mesh);


// Consumes mesh.elements after uploading its DOFs. Assembly uses implicit
// checkerboard colors on the row-major rectangular grid. Mesh dimensions and
// nodes remain available for analytical solutions and output.
FEMOpenCL InitializeFEMOpenCL(
    const OpenCLRuntime& runtime,
	SparseMatrixOpenCL& mat,
	ResidualIncrementOpenCL& incr,
	const std::vector<scalar>& externalForce,
	const std::vector<index_t>& fixedDofs,
    Mesh& mesh,
	const Material& material);

void ApplyDirichletBC(
    const OpenCLRuntime& runtime,
    FEMOpenCL& fem,
    SparseMatrixOpenCL& sparse);




//void UploadFEMDisplacement(
//    const OpenCLRuntime& runtime,
//    FEMOpenCL& fem,
//    const std::vector<scalar>& U);

void IntegrateElementsAssembleColor(
    const OpenCLRuntime& runtime,
	SparseMatrixOpenCL& mat,
	ResidualIncrementOpenCL& incr,
    FEMOpenCL& fem,
    const Mesh& mesh,
    const Material& material);

void ZeroFEMGlobalSystem(
    const OpenCLRuntime& runtime,
	SparseMatrixOpenCL& mat,
	ResidualIncrementOpenCL& incr,
    FEMOpenCL& fem);


void ReadFEMGlobalSystem(
    const OpenCLRuntime& runtime,
	SparseMatrixOpenCL& mat,
    FEMOpenCL& fem,
    std::vector<scalar>& Kvalues,
    std::vector<scalar>& Fint);



//scalar RelativeIncrementNorm(
//    const std::vector<scalar>& dU,
//    const std::vector<scalar>& U);

void BuildResidual(
    const OpenCLRuntime& runtime,
    FEMOpenCL& fem,
    scalar loadFactor);

//wrapper

void EvaluateFEMSystem(
    const OpenCLRuntime& runtime,
	SparseMatrixOpenCL& mat,
    FEMOpenCL& fem,
    const Mesh& mesh,
    const Material& material,
	ResidualIncrementOpenCL incr);


void CommitFEMState(
    const OpenCLRuntime& runtime,
    FEMOpenCL& fem);

void UpdateFEMDisplacement(
	    const OpenCLRuntime& runtime,
	    FEMOpenCL& fem,
	    cl_mem dDeltaU);

void SolveNonlinearProblem(
    const OpenCLRuntime& runtime,
	SparseMatrixOpenCL& mat,
    FEMOpenCL& fem,
    PCGOpenCL& pcg,

    const Mesh& mesh,
    const Material& material,

    //const std::vector<scalar>& externalForce,
    //const std::vector<index_t>& fixedDofs,

    //std::vector<scalar>& U,
	std::vector<scalar>& solution,
	ResidualIncrementOpenCL& incr,

    index_t numLoadSteps,
    index_t maxNewtonIterations,

    scalar newtonTolerance,
    scalar pcgTolerance,

    index_t maxPCGIterations,
	index_t checkEveryPCGIteration,
    LinearSolverBackend linearSolver = LinearSolverBackend::CustomPCG, bool SVMDesired = true, const std::array<SVMType, 5> OrderOfDesiredSVM = DefaultSVMOrder);

void DestroyFEMOpenCL(FEMOpenCL& fem);

void DestroyResidualIncrement(ResidualIncrementOpenCL& incr);


void DestroyPCGOpenCL(
    PCGOpenCL& pcg, const OpenCLRuntime& runtime);

void DestroySparseMatrix(SparseMatrixOpenCL& mat);

void DestroyOpenCL(OpenCLRuntime& runtime);

class BenchMarkSingleton_t{
	public:
	NonlinearProblem_t nonlinearproblem;

	decltype(&SolveNonlinearProblem) SolveFunc = SolveNonlinearProblem;
	BenchMarkSingleton_t(NonlinearProblem_t& nonlinearproblem) : nonlinearproblem(nonlinearproblem) {
		
	};



};
