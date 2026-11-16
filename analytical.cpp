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
 	    File.open(SolutionName);
 	}

	File << "L = " << mesh.L << "\n" << "H = " << mesh.H << "\n";
        for (index_t node = 0;node < mesh.numNodes;++node)
        {
            File << node << ": ux = " << U[2*node] << ", uy = " << U[2*node + 1] << '\n';
    }

};


