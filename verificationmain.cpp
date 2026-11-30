#include "femhelpers.hpp"
#include "sparse_solver.hpp"
#include <chrono>


int main(int argc, char** argv)
{
    OpenCLRuntime runtime{};
    SparseMatrixOpenCL mat{};
    ResidualIncrementOpenCL incr{};
    PCGOpenCL pcg{};
    FEMOpenCL fem{};
    const auto cleanup = [&] {
        DestroyPCGOpenCL(pcg, runtime);
        DestroyFEMOpenCL(fem);
        DestroyResidualIncrement(incr);
        DestroySparseMatrix(mat);
        DestroyOpenCL(runtime);
    };
    try {
        const MainArguments_t args = ParseMainArguments(argc, argv);
        min_work_group_size = args.minWorkGroupSize;
        const auto [SVMDesired, preferredSVM] = args.svmProtocol;
        std::array<SVMType, 5> DesiredSVMOrder = DefaultSVMOrder;
        if (SVMDesired)
            DesiredSVMOrder[0] = preferredSVM;

        // ====================================================
        // Mesh
        // ====================================================

		//Multiply by 1e3:

		std::cout << "Running verification main \n";
        std::cout << "Options: solver=" << LinearSolverName(args.linearSolver)
                  << ", nel=" << args.nel
                  << ", traction/yield=" << args.tractionOverYieldStress
                  << ", load increments=" << args.loadIncrements
                  << ", max Newton iterations=" << args.maxNewtonIter
                  << ", max PCG iterations=" << args.maxPCGIter
                  << ", checkEvery=" << args.checkEvery
                  << ", min_work_group_size=" << args.minWorkGroupSize
                  << ", SVM=" << (SVMDesired ? "enabled" : "disabled") << '\n';
        const scalar L =
            static_cast<scalar>(.50);

        const scalar H =
            static_cast<scalar>(1.00);

        //const scalar h =  static_cast<scalar>(0.005);

		//(1.00 / h) * ( .5 / h) = nel;
		const scalar h = std::sqrt(L * H / args.nel);

		
        Mesh mesh =
            CreateRectangularMesh(
                L,
                H,
                h
            );

		std::cout << "Succesfully Created Rectangular mesh with " << mesh.numElements << " elements. " << std::endl;

        Material SelectedMaterial = steel_mpaunits;

        //.E = 210.0e3,
        //.nu = 0.30,
        //.yieldStress = 200.0,
        //.hardening = 1.0e3,
        //.thickness = 1.0
		
	//	SelectedMaterial.E = 210e1;
	
        //SelectedMaterial.hardening = 1.0e1;

        std::vector<index_t>
            fixedDofs = CreateDirichletDofsVerification(mesh);

		std::cout << "Succesfully Applied DirichletDofs"  << std::endl;

        // ====================================================
        // Applied line traction at x = 0
        // ====================================================

        const scalar traction =
            SelectedMaterial.yieldStress * args.tractionOverYieldStress;

  		std::vector<scalar> externalForce =
            CreateExternalForce(
                mesh,
                traction,
                VerticalBoundary::Right
            );

		std::vector<scalar> analyticalU;


 		  AnalyticalSolveRectangle(
 	           mesh,
 	           SelectedMaterial,
 	           traction,
 	           analyticalU
 	       );

        // ====================================================
        // Shared OpenCL runtime
        // ====================================================


        runtime =
            InitializeOpenCL();

		std::cout << "Succesfully Initialized OpenCLRuntime"  << std::endl;

        // ====================================================
        // Persistent FEM resources
        // ====================================================

        {
            const auto csr = CreateStructuredCSRTopologyRectangle(mesh);
            InitializeSparseSystemOpenCL(runtime, mat, incr, csr);
        } // All host CSR storage is released before allocating FEM resources.
        fem =
            InitializeFEMOpenCL(
                runtime,
				mat,
                incr,
                externalForce,
                fixedDofs,
                mesh,
                SelectedMaterial
            );
        std::cout << "Successfully initialized FEMOpenCL with " << fem.numDofs
                  << " dofs; element local size=" << fem.elementLocalSize
                  << ", system local size=" << fem.systemLocalSize << '\n';

   		// index_t numDofs        = 0;
   		// index_t nnz            = 0;

        // ====================================================
        // Persistent PCG resources
        // ====================================================

        // Solver workspace is initialized on demand by SolveNonlinearProblem.

        // ====================================================
        // Solution
        // ====================================================

        std::vector<scalar> U;
		auto t1 = std::chrono::steady_clock::now();

        SolveNonlinearProblem(
            runtime,
			mat,
            fem,
            pcg,

            mesh,
            SelectedMaterial,

            U,
            incr,

            args.loadIncrements,
            args.maxNewtonIter,

            static_cast<scalar>(
                1e-5
            ),

            static_cast<scalar>(
                1e-7
            ),

            args.maxPCGIter,
            args.checkEvery,
            args.linearSolver,
            SVMDesired,
            DesiredSVMOrder
        );
		auto t2 = std::chrono::steady_clock::now();

		auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(t2 - t1);
		std::cout << "Elapsed time: " << duration.count() << " ms\n";

        // ====================================================
        // Print final nodal solution
        // ====================================================

 	    std::ofstream numericalFile(
            "Numerical.dat"
        );
		std::ofstream analyticalFile("Analytical.dat");
		SaveSolution(
            analyticalFile,
            mesh,
            analyticalU, "analytical"
        );

//void SaveSolution(std::ofstream& File, const Mesh& mesh, std::vector<scalar> &U, std::string SolutionName);
		SaveSolution(
            numericalFile,
            mesh,
            U, "numerical"
        );

        cleanup();
    }

    catch (
        const std::exception& e
    )
    {
        cleanup();
        std::cerr
            << "\nFatal error: "
            << e.what()
            << '\n';

        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}
