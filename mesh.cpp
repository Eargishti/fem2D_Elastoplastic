#include "mesh.hpp"


Mesh CreateRectangularMesh(scalar L,scalar H,scalar h){
    Mesh mesh{};

    mesh.L = L;
    mesh.H = H;
    mesh.h = h;

    mesh.Nx = static_cast<index_t>(std::round(L / h)) + 1;

    mesh.Ny = static_cast<index_t>(std::round(H / h)) + 1;

    mesh.numNodes = mesh.Nx * mesh.Ny;

    mesh.numElements = (mesh.Nx - 1) * (mesh.Ny - 1);

    mesh.numDofs = 2 * mesh.numNodes;

    mesh.nodes.resize(mesh.numNodes);

	//Here, its better to have row-major ordering if H > L
    for (index_t j = 0; j < mesh.Ny; ++j) {
        for (index_t i = 0; i < mesh.Nx; ++i) {

            index_t node = j * mesh.Nx + i;

            mesh.nodes[node].x = i * h;

            mesh.nodes[node].y = j * h;
        }
    }

    // Elements
    mesh.elements.resize(mesh.numElements);

    index_t e = 0;

    for (index_t ey = 0; ey < mesh.Ny - 1; ++ey)
    {
        for (index_t ex = 0; ex < mesh.Nx - 1; ++ex)
        {
            Q4Element& elem = mesh.elements[e];

            index_t n0 = ey * mesh.Nx + ex;

            index_t n1 = n0 + 1;

            index_t n3 = n0 + mesh.Nx;

            index_t n2 = n3 + 1;

            elem.node[0] = n0;
            elem.node[1] = n1;
            elem.node[2] = n2;
            elem.node[3] = n3;

            for (index_t a = 0; a < 4; ++a) {

                elem.dof[2*a] = 2 * elem.node[a];

                elem.dof[2*a + 1] = 2 * elem.node[a] + 1;
            }

            /*
                4-color checkerboard.

                Elements having the same color cannot
                share a node.

                Therefore they cannot write to the same
                stiffness/residual DOFs during assembly.
            */

            elem.color = (ex & 1) + 2 * (ey & 1);

            ++e;
        }
    }

    return mesh;
}

std::vector<index_t>
CreateDirichletDofs(const Mesh& mesh)
{
    std::vector<index_t> fixed;

	//fixed at y = 0, y = H
    for (index_t node = 0; node < mesh.numNodes; ++node)
    {
        index_t row = node / mesh.Nx;

        bool bottom = (row == 0);

        bool top = (row == mesh.Ny - 1);

        if (bottom || top) {

    		fixed.push_back(2 * node);

            fixed.push_back(2 * node + 1);
        }
    }

    return fixed;
}

//std::vector<index_t>
//CreateDirichletDofsVerification(const Mesh& mesh)
//{
//    std::vector<index_t> fixed;
//	//fixing U_X at x = 0
//
//    for (index_t node = 0; node < mesh.numNodes; ++node)
//    {
//		index_t column = node % mesh.Nx;
//
//		bool left = (column == 0);
//
//        if (left) {
//    		fixed.push_back(2 * node);
//        }
//    }
//
//    return fixed;
//}

std::vector<index_t>
CreateDirichletDofsVerification(
    const Mesh& mesh)
{
    std::vector<index_t> fixedDofs;

    fixedDofs.reserve(
        static_cast<size_t>(mesh.Ny) + 1
    );

    for (index_t j = 0;
         j < mesh.Ny;
         ++j)
    {
        const index_t node =
            j * mesh.Nx;

        const index_t ux =
            2 * node;

        fixedDofs.push_back(ux);
    }

//bottom left constraintment
    const index_t bottomLeftNode =
        0;

    const index_t uy =
        2 * bottomLeftNode + 1;

    fixedDofs.push_back(uy);

    return fixedDofs;
}






CSRTopologyRectangle CreateStructuredCSRTopologyRectangle(
    const Mesh& mesh)
{
    CSRTopologyRectangle csr{};

    csr.n =
        mesh.numDofs;

    const index_t Nx =
        mesh.Nx;

    const index_t Ny =
        mesh.Ny;

    const index_t numNodes =
        mesh.numNodes;

    const index_t numDofs =
        mesh.numDofs;

    // ========================================================
    // Pass 1:
    //
    // Determine number of entries in every scalar row.
    //
    // Each node sees:
    //
    //   corner   -> 4 nodes
    //   edge     -> 6 nodes
    //   interior -> 9 nodes
    //
    // Each neighboring node contributes its 2 DOFs.
    //
    // Therefore each scalar row has:
    //
    //   corner   -> 8 entries
    //   edge     -> 12 entries
    //   interior -> 18 entries
    // ========================================================

    csr.rowPtr.resize(
        static_cast<size_t>(numDofs) + 1
    );

    csr.rowPtr[0] = 0;

    index_t row = 0;

    for (index_t node = 0;
         node < numNodes;
         ++node)
    {
        const index_t i =
            node % Nx;

        const index_t j =
            node / Nx;

        const index_t xmin =
            (i == 0) ? 0 : i - 1;

        const index_t xmax =
            (i == Nx - 1) ? Nx - 1 : i + 1;

        const index_t ymin =
            (j == 0) ? 0 : j - 1;

        const index_t ymax =
            (j == Ny - 1) ? Ny - 1 : j + 1;

        const index_t neighborNodes =
            (xmax - xmin + 1)
            *
            (ymax - ymin + 1);

        const index_t entriesPerRow =
            2 * neighborNodes;

        /*
            ux row
        */

        ++row;

        csr.rowPtr[row] =
            csr.rowPtr[row - 1]
            +
            entriesPerRow;

        /*
            uy row
        */

        ++row;

        csr.rowPtr[row] =
            csr.rowPtr[row - 1]
            +
            entriesPerRow;
    }

    const size_t nnz =
        static_cast<size_t>(
            csr.rowPtr.back()
        );

    csr.colIdx.resize(nnz);

    // ========================================================
    // Pass 2:
    //
    // Fill columns in ascending order.
    //
    // Neighboring nodes are visited row-major.
    // Since every node contributes:
    //
    //     2*n
    //     2*n+1
    //
    // colIdx remains sorted automatically.
    // ========================================================

    for (index_t node = 0;
         node < numNodes;
         ++node)
    {
        const index_t i =
            node % Nx;

        const index_t j =
            node / Nx;

        const index_t xmin =
            (i == 0) ? 0 : i - 1;

        const index_t xmax =
            (i == Nx - 1) ? Nx - 1 : i + 1;

        const index_t ymin =
            (j == 0) ? 0 : j - 1;

        const index_t ymax =
            (j == Ny - 1) ? Ny - 1 : j + 1;

        for (index_t component = 0;
             component < 2;
             ++component)
        {
            const index_t globalRow =
                2 * node + component;

            index_t pos =
                csr.rowPtr[globalRow];

            for (index_t ny = ymin;
                 ny <= ymax;
                 ++ny)
            {
                for (index_t nx = xmin;
                     nx <= xmax;
                     ++nx)
                {
                    const index_t neighbor =
                        ny * Nx + nx;

                    csr.colIdx[pos++] =
                        2 * neighbor;

                    csr.colIdx[pos++] =
                        2 * neighbor + 1;
                }
            }
        }
    }

    std::cout
        << "Successfully Created Structured CSR topology with "
        << csr.colIdx.size()
        << " nonzeros.\n";

    return csr;
}


std::vector<scalar>
CreateExternalForce(
    const Mesh& mesh,
    scalar traction,
    VerticalBoundary boundary)
{
    std::vector<scalar> F(
        mesh.numDofs,
        static_cast<scalar>(0)
    );

    const index_t column =
        (
            boundary
            ==
            VerticalBoundary::Left
        )
        ?
        0
        :
        mesh.Nx - 1;

    for (index_t j = 0;
         j < mesh.Ny - 1;
         ++j)
    {
        const index_t n0 =
            j * mesh.Nx
            +
            column;

        const index_t n1 =
            (j + 1) * mesh.Nx
            +
            column;

        const scalar f =
            traction
            *
            mesh.h
            *
            static_cast<scalar>(0.5);

        F[2*n0] += f;
        F[2*n1] += f;
    }

    return F;
}


void AnalyticalSolveRectangle(
    const Mesh& mesh,
    const Material& material,
    const scalar traction,
    std::vector<scalar>& solvedU)
{
    solvedU.assign(
        mesh.numDofs,
        static_cast<scalar>(0)
    );

    const scalar E =
        material.E;

    const scalar nu =
        material.nu;

    const scalar sigmaY =
        material.yieldStress;

    const scalar H =
        material.hardening;

    scalar eps_x;
    scalar eps_y;

    // ========================================================
    // Elastic regime
    // ========================================================

    if (std::abs(traction) <= sigmaY)
    {
        eps_x =
            traction / E;

        eps_y =
            -nu
            *
            traction
            /
            E;
    }

    // ========================================================
    // Monotonic elastoplastic regime
    //
    // Assume positive uniaxial tension for the initial test.
    // ========================================================

    else
    {
        if (traction < static_cast<scalar>(0))
        {
            throw std::runtime_error(
                "Initial analytical verification routine "
                "assumes monotonic positive tension."
            );
        }

        if (H <= static_cast<scalar>(0))
        {
            throw std::runtime_error(
                "Analytical hardening test requires H > 0."
            );
        }

        const scalar alpha =
            (
                traction
                -
                sigmaY
            )
            /
            H;

        // elastic + plastic axial strain
        eps_x =
            traction / E
            +
            alpha;

        // elastic Poisson strain
        // +
        // J2 plastic incompressibility
        eps_y =
            -nu
            *
            traction
            /
            E
            -
            static_cast<scalar>(0.5)
            *
            alpha;
    }

    // ========================================================
    // Generate exact nodal field
    // ========================================================

    for (index_t node = 0;
         node < mesh.numNodes;
         ++node)
    {
        const scalar x =
            mesh.nodes[node].x;

        const scalar y =
            mesh.nodes[node].y;

        solvedU[2*node] =
            eps_x * x;

        solvedU[2*node + 1] =
            eps_y * y;
    }
}



void SaveSolution(std::ofstream& File, const Mesh& mesh, std::vector<scalar> &U, std::string SolutionName){
 	if (!File.is_open()){
		std::cout << "SaveSolution File not open\n";
		std::exit(1);
 	}

	File << "L = " << mesh.L << "\n" << "H = " << mesh.H << "\n" << "Nx = " << mesh.Nx << "\nNy = " << mesh.Ny << "\n";
        for (index_t node = 0;node < mesh.numNodes;++node)
        {
            File << U[2*node] << "\t" << U[2*node + 1] << '\n';
    }

};


