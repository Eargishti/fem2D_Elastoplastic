#include "matrixfunctions.hpp"
#include <set>

struct Node {
    scalar x;
    scalar y;
};

enum class VerticalBoundary {
	Left,
	Right
};
 

struct Q4Element {
    index_t node[4];

    // [u1,v1,u2,v2,u3,v3,u4,v4]
    index_t dof[8];

    // Element coloring:
    //
    // 0,1,2,3
    index_t color;
};

struct Mesh {
    scalar L;
    scalar H;
    scalar h;

    index_t Nx;
    index_t Ny;

    index_t numNodes;
    index_t numElements;
    index_t numDofs;

    std::vector<Node> nodes;
    std::vector<Q4Element> elements;
};

struct Material {
    scalar E;
    scalar nu;

    scalar yieldStress;

    // Linear isotropic hardening:
    // sigma_y(alpha) = sigma_y0 + H*alpha
    scalar hardening;

    scalar thickness;

};

const Material steel =  {
        .E =
            static_cast<scalar>(
                210.0e9
            ),
        .nu =
            static_cast<scalar>(
                0.30
            ),
        .yieldStress =
            static_cast<scalar>(
                250.0e6
            ),

        .hardening =
            static_cast<scalar>(
                1.0e9
            ),

        .thickness =
            static_cast<scalar>(
                1.0
            ),
}; 

const Material steel_mpaunits2 =  {
        .E =
            static_cast<scalar>(
                210.0e3
            ),
        .nu =
            static_cast<scalar>(
                0.30
            ),
        .yieldStress =
            static_cast<scalar>(
                250.0
            ),

        .hardening =
            static_cast<scalar>(
                1.0e3
            ),

        .thickness =
            static_cast<scalar>(
                1.0
            ),
}; 


const Material steel_mpaunits =  {
        .E = 210.0e3,
        .nu = 0.30,
        .yieldStress = 250.0,
        .hardening = 1.0e3,
        .thickness = 1.0
}; 


struct PlasticState {
    /*
        3-D symmetric plastic strain tensor stored as:

        [xx, yy, zz, xy, yz, xz]

        xy is tensorial shear strain, NOT engineering gamma.
    */
    scalar ep[6];

    /*
        Equivalent plastic strain.
    */
    scalar alpha;
};

Mesh CreateRectangularMesh(
    scalar L,
    scalar H,
    scalar h);

std::vector<index_t> CreateDirichletDofs(const Mesh& mesh);

std::vector<index_t>
CreateDirichletDofsVerification(
    const Mesh& mesh);

CSRTopologyRectangle CreateStructuredCSRTopologyRectangle(const Mesh& mesh);
//CSRTopologyRectangle CreateCSRTopologyRectangle(const Mesh& mesh);


std::vector<scalar>CreateExternalForce( const Mesh& mesh, scalar tractionPerLength, VerticalBoundary boundary);


void AnalyticalSolveRectangle(
    const Mesh& mesh,
    const Material& material,
    const scalar traction,
    std::vector<scalar>& solvedU);

void SaveSolution(std::ofstream& File, const Mesh& mesh, std::vector<scalar> &U, std::string SolutionName);




