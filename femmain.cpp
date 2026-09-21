#include "femhelpers.hpp"


int main()
{
    try {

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


        CSRTopologyRectangle csr =
            CreateStructuredCSRTopologyRectangle(
                mesh
            );

		std::cout << "Succesfully Created CSR topology map" << std::endl;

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
                    traction
                );

        // ====================================================
        // Shared OpenCL runtime
        // ====================================================

        OpenCLRuntime runtime =
            InitializeOpenCL();

		std::cout << "Succesfully Initialized OpenCLRuntime"  << std::endl;

        // ====================================================
        // Persistent FEM resources
        // ====================================================

		SparseMatrixOpenCL mat{};
        FEMOpenCL fem =
            InitializeFEMOpenCL(
                runtime,
				mat,
                mesh,
                csr
            );
		std::cout << "Succesfully Initialized FEMOpenCL with " << fem.numDofs << " dofs  and " << std::endl;

   		// index_t numDofs        = 0;
   		// index_t nnz            = 0;

        // ====================================================
        // Persistent PCG resources
        // ====================================================

        PCGOpenCL pcg =
            InitializePCGOpenCL(
                runtime,
				mat,
                csr.n,
                csr.rowPtr,
                csr.colIdx
            );

		std::cout << "Succesfully Initialized PCGOpenCL"  << std::endl;

        ConfigurePersistentPCGKernelArguments(
            pcg, mat
        );

		std::cout << "Succesfully Configured Perisistent PCG kernel arguments"  << std::endl;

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
            csr,
            SelectedMaterial,

            externalForce,
            fixedDofs,

            U,

            20,          // load increments
            55,          // max Newton iterations

            static_cast<scalar>(
                1e-5
            ),

            static_cast<scalar>(
                1e-7
            ),

            5000         // max PCG iterations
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

        DestroyFEMOpenCL(
            fem
        );

        DestroyPCGOpenCL(
            pcg
        );

        DestroyOpenCL(
            runtime
        );
    }

    catch (
        const std::exception& e
    )
    {
        std::cerr
            << "\nFatal error: "
            << e.what()
            << '\n';

        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}
