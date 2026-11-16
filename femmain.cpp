#include "femhelpers.hpp"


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
        const auto linearSolver = ParseLinearSolverBackend(argc, argv);

        // ====================================================
        // Mesh
        // ====================================================

		//Multiply by 1e3:
        const scalar L =
            static_cast<scalar>(.50e3);

        const scalar H =
            static_cast<scalar>(1.00e3);

        const scalar h =
            static_cast<scalar>(0.005e3);

		
        Mesh mesh =
            CreateRectangularMesh(
                L,
                H,
                h
            );

		std::cout << "Succesfully Created Rectangular mesh with " << mesh.numElements << " elements. " << std::endl;

        Material SelectedMaterial = steel_mpaunits;


        std::vector<index_t>
            fixedDofs = CreateDirichletDofs(mesh);

		std::cout << "Succesfully Applied DirichletDofs"  << std::endl;

        // ====================================================
        // Applied line traction at x = 0
        // ====================================================

        const scalar traction =
            static_cast<scalar>(
                -50.0
            );

        std::vector<scalar>
            externalForce =
                CreateExternalForce(
                    mesh,
                    traction,
                    VerticalBoundary::Left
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
        } // Upload-only CSR arrays are freed before FEM initialization.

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
		std::cout << "Succesfully Initialized FEMOpenCL with " << fem.numDofs << " dofs  and " << std::endl;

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

        SolveNonlinearProblem(
            runtime,
			mat,
            fem,
            pcg,

            mesh,
            SelectedMaterial,

            U,
            incr,

            20,          // load increments
            55,          // max Newton iterations

            static_cast<scalar>(
                1e-5
            ),

            static_cast<scalar>(
                1e-7
            ),

            5000,        // max PCG iterations
            72,          // custom PCG host convergence check interval
            linearSolver
        );

        // ====================================================
        // Print final nodal solution
        // ====================================================

        std::cout
            << "\nFinal nodal displacement:\n";

        for (
            index_t node = 0;
            node < mesh.numNodes;
            ++node
        )
        {
            std::cout
                << "node "
                << node
                << " : ux = "
                << U[2*node]
                << ", uy = "
                << U[2*node + 1]
                << '\n';
        }

        // ====================================================
        // Cleanup
        // ====================================================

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
