#include "femhelpers.hpp"

static const char* FEMKernelSource = R"CLC(

	
	#ifdef USE_DOUBLE
	#pragma OPENCL EXTENSION cl_khr_fp64 : enable

	typedef double scalar;
	#define SCALAR_C(x) x
	#else
	typedef float scalar;
	#define SCALAR_C(x) x##f
	#endif
    )CLC" 
    KERNEL_TYPES 
    R"CLC(

#define SQRT3 SCALAR_C(1.7320508075688772)

// ============================================================
// Small helpers
// ============================================================

inline scalar sqr(scalar x)
{
    return x*x;
}


// ============================================================
// J2 equivalent stress
//
// Stress storage:
//
// [xx, yy, zz, xy, yz, xz]
//
// Shear entries are actual stress components.
// ============================================================

inline scalar von_mises(const scalar s[6])
{
    scalar mean = (s[0] + s[1] + s[2]) / SCALAR_C(3.0);

    scalar sx = s[0] - mean;

    scalar sy = s[1] - mean;

    scalar sz = s[2] - mean;

    scalar sxy = s[3];
    scalar syz = s[4];
    scalar sxz = s[5];

    scalar ss = sx*sx + sy*sy + sz*sz + SCALAR_C(2.0) *
          (sxy*sxy + syz*syz + sxz*sxz);

    return sqrt(SCALAR_C(1.5) * ss
    );
}


// ============================================================
// 3-D isotropic elastic response.
//
// eps[] contains tensor strain components:
//
// [xx, yy, zz, xy, yz, xz]
//
// NOT engineering shear.
// ============================================================

inline void elastic_stress(scalar E,scalar nu,const scalar eps[6],const scalar ep[6],scalar sigma[6])
{
    scalar G = E /(SCALAR_C(2.0)*(SCALAR_C(1.0) + nu));

    scalar lambda = E * nu / ((SCALAR_C(1.0) + nu)*(SCALAR_C(1.0) - SCALAR_C(2.0)*nu));

    scalar ee[6];

    for (index_t i = 0; i < 6; ++i)
    {
        ee[i] = eps[i] - ep[i];
    }

    scalar tr =ee[0]+ee[1]+ee[2];

    sigma[0] =lambda*tr+SCALAR_C(2.0)*G*ee[0];

    sigma[1] =lambda*tr+SCALAR_C(2.0)*G*ee[1];

    sigma[2] =lambda*tr+SCALAR_C(2.0)*G*ee[2];

    sigma[3] = SCALAR_C(2.0)*G*ee[3];

    sigma[4] = SCALAR_C(2.0)*G*ee[4];

    sigma[5] = SCALAR_C(2.0)*G*ee[5];
}


// ============================================================
// 3-D J2 radial return with linear isotropic hardening.
//
// alpha = equivalent plastic strain.
//
// Yield:
//
// q - [sigma_y0 + H alpha] = 0
//
// With:
//
// Delta alpha = Delta lambda
//
// q_new = q_trial - 3G Delta lambda
//
// Therefore:
//
// Delta lambda = f_trial / (3G + H)
// ============================================================

inline void radial_return_3d(
    scalar E,
    scalar nu,
    scalar sigmaY0,
    scalar Hiso,
    const scalar eps[6],

    const scalar epOld[6],
    scalar alphaOld,

    scalar sigma[6],
    scalar epNew[6],
    scalar* alphaNew)
{
    scalar G = E /(SCALAR_C(2.0)*(SCALAR_C(1.0) + nu));

    scalar trial[6];

    elastic_stress(E,nu,eps,epOld,trial);

    scalar qTrial = von_mises(trial);

    scalar currentYield = sigmaY0 + Hiso*alphaOld;

    scalar fTrial =
        qTrial
        -
        currentYield;

    // --------------------------------------------------------
    // Elastic
    // --------------------------------------------------------

    if (fTrial <= SCALAR_C(0.0)) {

        for (index_t i = 0;
             i < 6;
             ++i)
        {
            sigma[i] =
                trial[i];

            epNew[i] =
                epOld[i];
        }

        *alphaNew =
            alphaOld;

        return;
    }

    // --------------------------------------------------------
    // Plastic
    // --------------------------------------------------------

    scalar dlambda =
        fTrial
        /
        (
            SCALAR_C(3.0)*G
            +
            Hiso
        );

    scalar mean =
        (
            trial[0]
            +
            trial[1]
            +
            trial[2]
        )
        /
        SCALAR_C(3.0);

    scalar dev[6];

    dev[0] =
        trial[0] - mean;

    dev[1] =
        trial[1] - mean;

    dev[2] =
        trial[2] - mean;

    dev[3] =
        trial[3];

    dev[4] =
        trial[4];

    dev[5] =
        trial[5];

    /*
        Plastic flow direction:

            N = 3/2 s/q

        tensor shear convention is being used.
    */

    scalar N[6];

    scalar factor =
        SCALAR_C(1.5) / qTrial;

    for (index_t i = 0;
         i < 6;
         ++i)
    {
        N[i] =
            factor * dev[i];
    }

    /*
        Correct plastic strain.
    */

    for (index_t i = 0;
         i < 6;
         ++i)
    {
        epNew[i] =
            epOld[i]
            +
            dlambda*N[i];
    }

    *alphaNew =
        alphaOld
        +
        dlambda;

    /*
        Recalculate stress from corrected plastic strain.
    */

    elastic_stress(
        E,
        nu,
        eps,
        epNew,
        sigma
    );
}


// ============================================================
// Plane stress J2 return.
//
// Given:
//
// epsxx
// epsyy
// gamma_xy
//
// determine epszz such that
//
// sigma_zz = 0.
//
// This wraps the 3-D return mapping.
//
// gamma_xy is engineering strain:
//
// eps_xy_tensor = gamma_xy/2.
// ============================================================

inline void plane_stress_return(
    scalar E,
    scalar nu,
    scalar sigmaY0,
    scalar Hiso,

    scalar exx,
    scalar eyy,
    scalar gxy,

    const scalar epOld[6],
    scalar alphaOld,

    scalar sigma2D[3],

    scalar epNew[6],
    scalar* alphaNew)
{
    scalar eps[6];

    eps[0] = exx;
    eps[1] = eyy;

    /*
        Initial elastic plane-stress estimate.
    */

    eps[2] =
        -nu
        /
        (SCALAR_C(1.0) - nu)
        *
        (
            exx
            +
            eyy
        );

    eps[3] =
        SCALAR_C(0.5)*gxy;

    eps[4] = SCALAR_C(0.0);
    eps[5] = SCALAR_C(0.0);

    scalar sigma[6];
    scalar epTemp[6];
    scalar alphaTemp;

    /*
        Local scalar Newton solve for eps_zz.

        Requirement:

            sigma_zz(eps_zz) = 0
    */

    for (index_t iteration = 0;
         iteration < 15;
         ++iteration)
    {
        radial_return_3d(
            E,
            nu,
            sigmaY0,
            Hiso,
            eps,
            epOld,
            alphaOld,
            sigma,
            epTemp,
            &alphaTemp
        );

        scalar r =
            sigma[2];

        if (fabs(r)
            <
            1.0e-4f * sigmaY0)
        {
            break;
        }

        /*
            Numerical derivative:

                d sigma_zz / d eps_zz
        */

        scalar de =
            1.0e-7f;

        scalar epsPert[6];

        for (index_t k = 0;
             k < 6;
             ++k)
        {
            epsPert[k] =
                eps[k];
        }

        epsPert[2] += de;

        scalar sigmaPert[6];
        scalar epPert[6];
        scalar alphaPert;

        radial_return_3d(
            E,
            nu,
            sigmaY0,
            Hiso,
            epsPert,
            epOld,
            alphaOld,
            sigmaPert,
            epPert,
            &alphaPert
        );

        scalar derivative =
            (
                sigmaPert[2]
                -
                sigma[2]
            )
            /
            de;

        if (fabs(derivative)
            <
            1.0e-12f)
        {
            break;
        }

        eps[2] -=
            r / derivative;
    }

    /*
        Final state.
    */

    radial_return_3d(
        E,
        nu,
        sigmaY0,
        Hiso,
        eps,
        epOld,
        alphaOld,
        sigma,
        epNew,
        alphaNew
    );

    sigma2D[0] =
        sigma[0];

    sigma2D[1] =
        sigma[1];

    sigma2D[2] =
        sigma[3];
}


// ============================================================
// Numerically consistent plane-stress tangent.
//
// C_ij = d sigma_i / d epsilon_j
//
// epsilon_j:
//
// [exx, eyy, gamma_xy]
//
// We evaluate the exact same constitutive algorithm used
// for the stress update.
//
// This makes Newton convergence much more reliable than
// simply using the elastic tangent after yielding.
//
// Later, this can be replaced by a closed-form analytic
// algorithmic tangent.
// ============================================================

inline void plane_stress_tangent(
    scalar E,
    scalar nu,
    scalar sigmaY0,
    scalar Hiso,

    scalar exx,
    scalar eyy,
    scalar gxy,

    const scalar epOld[6],
    scalar alphaOld,

    const scalar sigmaBase[3],

    scalar C[9])
{
    scalar epsBase[3];

    epsBase[0] = exx;
    epsBase[1] = eyy;
    epsBase[2] = gxy;

    /*
        Dimensionless perturbation appropriate for strain.
    */

    const scalar de =
        2.0e-6f;

    for (index_t j = 0;
         j < 3;
         ++j)
    {
        scalar epsP[3];

        epsP[0] =
            epsBase[0];

        epsP[1] =
            epsBase[1];

        epsP[2] =
            epsBase[2];

        epsP[j] += de;

        scalar sigmaP[3];

        scalar epDummy[6];
        scalar alphaDummy;

        plane_stress_return(
            E,
            nu,
            sigmaY0,
            Hiso,

            epsP[0],
            epsP[1],
            epsP[2],

            epOld,
            alphaOld,

            sigmaP,

            epDummy,
            &alphaDummy
        );

        for (index_t i = 0;
             i < 3;
             ++i)
        {
            C[i*3 + j] =
                (
                    sigmaP[i]
                    -
                    sigmaBase[i]
                )
                /
                de;
        }
    }

    /*
        Small numerical asymmetry may occur due to
        finite differencing.

        Symmetrize because PCG requires symmetric K.
    */

    scalar c01 =
        SCALAR_C(0.5)
        *
        (
            C[1]
            +
            C[3]
        );

    scalar c02 =
        SCALAR_C(0.5)
        *
        (
            C[2]
            +
            C[6]
        );

    scalar c12 =
        SCALAR_C(0.5)
        *
        (
            C[5]
            +
            C[7]
        );

    C[1] = C[3] = c01;
    C[2] = C[6] = c02;
    C[5] = C[7] = c12;
}


// ============================================================
// B matrix for rectangular Q4.
//
// Node ordering:
//
//       3 -------- 2
//       |          |
//       |          |
//       0 -------- 1
//
// B maps:
//
// [u1,v1,u2,v2,u3,v3,u4,v4]
//
// to:
//
// [eps_xx, eps_yy, gamma_xy]
// ============================================================

inline void make_B(
    scalar xi,
    scalar eta,
    scalar hx,
    scalar hy,
    scalar B[24])
{
    scalar dN_dxi[4];
    scalar dN_deta[4];

    dN_dxi[0] =
        -SCALAR_C(0.25)*(SCALAR_C(1.0) - eta);

    dN_dxi[1] =
         SCALAR_C(0.25)*(SCALAR_C(1.0) - eta);

    dN_dxi[2] =
         SCALAR_C(0.25)*(SCALAR_C(1.0) + eta);

    dN_dxi[3] =
        -SCALAR_C(0.25)*(SCALAR_C(1.0) + eta);

    dN_deta[0] =
        -SCALAR_C(0.25)*(SCALAR_C(1.0) - xi);

    dN_deta[1] =
        -SCALAR_C(0.25)*(SCALAR_C(1.0) + xi);

    dN_deta[2] =
         SCALAR_C(0.25)*(SCALAR_C(1.0) + xi);

    dN_deta[3] =
         SCALAR_C(0.25)*(SCALAR_C(1.0) - xi);

    /*
        Structured rectangle:

        dx/dxi  = hx/2
        dy/deta = hy/2
    */

    scalar dxidx =
        SCALAR_C(2.0) / hx;

    scalar detady =
        SCALAR_C(2.0) / hy;

    for (index_t i = 0;
         i < 24;
         ++i)
    {
        B[i] = SCALAR_C(0.0);
    }

    for (index_t a = 0;
         a < 4;
         ++a)
    {
        scalar dNdx =
            dN_dxi[a]
            *
            dxidx;

        scalar dNdy =
            dN_deta[a]
            *
            detady;

        index_t ux =
            2*a;

        index_t uy =
            2*a + 1;

        B[0*8 + ux] =
            dNdx;

        B[1*8 + uy] =
            dNdy;

        B[2*8 + ux] =
            dNdy;

        B[2*8 + uy] =
            dNdx;
    }
}


// ============================================================
// Element integration kernel
// ============================================================

__kernel void integrate_elements(
    const index_t numElements,

    const scalar hx,
    const scalar hy,

    const scalar E,
    const scalar nu,
    const scalar sigmaY0,
    const scalar Hiso,
    const scalar thickness,

    __global const index_t* elementDofs,

    __global const scalar* U,

    /*
        committed state
    */
    __global const scalar* epCommitted,
    __global const scalar* alphaCommitted,

    /*
        trial output state
    */
    __global scalar* epTrial,
    __global scalar* alphaTrial,

    /*
        element outputs
    */
    __global scalar* KeAll,
    __global scalar* FintAll)
{
    size_t e =
        get_global_id(0);

    if (e >= (size_t) numElements)
        return;

    scalar ue[8];

    for (index_t i = 0;
         i < 8;
         ++i)
    {
        index_t dof =
            elementDofs[
                e*8 + i
            ];

        ue[i] =
            U[dof];
    }

    scalar Ke[64];
    scalar fint[8];

    for (index_t i = 0;
         i < 64;
         ++i)
    {
        Ke[i] = SCALAR_C(0.0);
    }

    for (index_t i = 0;
         i < 8;
         ++i)
    {
        fint[i] = SCALAR_C(0.0);
    }

    const scalar g =
        SCALAR_C(0.5773502691896258);

    scalar gpXi[4] =
    {
        -g,
         g,
         g,
        -g
    };

    scalar gpEta[4] =
    {
        -g,
        -g,
         g,
         g
    };

    scalar detJ =
        hx * hy * SCALAR_C(0.25);

    scalar weight =
        detJ * thickness;

    // --------------------------------------------------------
    // 2x2 Gauss integration
    // --------------------------------------------------------

    for (index_t gp = 0;
         gp < 4;
         ++gp)
    {
        scalar B[24];

        make_B(
            gpXi[gp],
            gpEta[gp],
            hx,
            hy,
            B
        );

        // ----------------------------------------------------
        // epsilon = B*u
        // ----------------------------------------------------

        scalar eps[3] =
        {
            SCALAR_C(0.0),
            SCALAR_C(0.0),
            SCALAR_C(0.0)
        };

        for (index_t i = 0;
             i < 3;
             ++i)
        {
            for (index_t j = 0;
                 j < 8;
                 ++j)
            {
                eps[i] +=
                    B[i*8 + j]
                    *
                    ue[j];
            }
        }

        // ----------------------------------------------------
        // Load committed plastic state
        // ----------------------------------------------------

        index_t state =
            e*4 + gp;

        scalar epOld[6];

        for (index_t k = 0;
             k < 6;
             ++k)
        {
            epOld[k] =
                epCommitted[
                    state*6 + k
                ];
        }

        scalar alphaOld =
            alphaCommitted[state];

        // ----------------------------------------------------
        // Constitutive update
        // ----------------------------------------------------

        scalar sigma[3];

        scalar epNew[6];
        scalar alphaNew;

        plane_stress_return(
            E,
            nu,
            sigmaY0,
            Hiso,

            eps[0],
            eps[1],
            eps[2],

            epOld,
            alphaOld,

            sigma,

            epNew,
            &alphaNew
        );

        for (index_t k = 0;
             k < 6;
             ++k)
        {
            epTrial[
                state*6 + k
            ] =
                epNew[k];
        }

        alphaTrial[state] =
            alphaNew;

        // ----------------------------------------------------
        // Algorithmic tangent
        // ----------------------------------------------------

        scalar C[9];

        plane_stress_tangent(
            E,
            nu,
            sigmaY0,
            Hiso,

            eps[0],
            eps[1],
            eps[2],

            epOld,
            alphaOld,

            sigma,

            C
        );

        // ----------------------------------------------------
        // Internal force:
        //
        // fint += B^T sigma detJ t
        // ----------------------------------------------------

        for (index_t i = 0;
             i < 8;
             ++i)
        {
            scalar temp = SCALAR_C(0.0);

            for (index_t a = 0;
                 a < 3;
                 ++a)
            {
                temp +=
                    B[a*8 + i]
                    *
                    sigma[a];
            }

            fint[i] +=
                temp * weight;
        }

        // ----------------------------------------------------
        // Ke = integral B^T C B dV
        // ----------------------------------------------------

        for (index_t i = 0;
             i < 8;
             ++i)
        {
            for (index_t j = 0;
                 j < 8;
                 ++j)
            {
                scalar kij = SCALAR_C(0.0);

                for (index_t a = 0;
                     a < 3;
                     ++a)
                {
                    for (index_t b = 0;
                         b < 3;
                         ++b)
                    {
                        kij +=
                            B[a*8 + i]
                            *
                            C[a*3 + b]
                            *
                            B[b*8 + j];
                    }
                }

                Ke[i*8 + j] +=
                    kij * weight;
            }
        }
    }

    // --------------------------------------------------------
    // Store element arrays
    // --------------------------------------------------------

    for (index_t i = 0;
         i < 64;
         ++i)
    {
        KeAll[e*64 + i] =
            Ke[i];
    }

    for (index_t i = 0;
         i < 8;
         ++i)
    {
        FintAll[e*8 + i] =
            fint[i];
    }
}


// ============================================================
// Zero assembled arrays before each Newton iteration.
// ============================================================

__kernel void zero_global_system(
    const index_t nnz,
    const index_t ndof,

    __global scalar* values,
    __global scalar* fint)
{
    size_t i =
        get_global_id(0);

    if (i < nnz)
        values[i] = SCALAR_C(0.0);

    if (i < ndof)
        fint[i] = SCALAR_C(0.0);
}


// ============================================================
// Colored assembly.
//
// No atomics required because elements of one color do not
// share nodes.
//
// Launch this kernel four times:
//
// color = 0,1,2,3
//
// and preserve launch ordering on the same in-order queue.
// ============================================================

__kernel void assemble_color(
    const index_t numElements,
    const index_t targetColor,

    __global const index_t* elementColors,
    __global const index_t* elementDofs,
    __global const index_t* elementCSRMap,

    __global const scalar* KeAll,
    __global const scalar* FintAll,

    __global scalar* Kvalues,
    __global scalar* Fint)
{
    size_t e =
        get_global_id(0);

    if (e >= (size_t) numElements)
        return;

    if (elementColors[e]
        != targetColor)
    {
        return;
    }

    // --------------------------------------------------------
    // Internal force
    // --------------------------------------------------------

    for (index_t i = 0;
         i < 8;
         ++i)
    {
        index_t I =
            elementDofs[
                e*8 + i
            ];

        Fint[I] +=
            FintAll[
                e*8 + i
            ];
    }

    // --------------------------------------------------------
    // Stiffness
    // --------------------------------------------------------

    for (index_t i = 0;
         i < 8;
         ++i)
    {
        for (index_t j = 0;
             j < 8;
             ++j)
        {
            index_t csrPosition =
                elementCSRMap[
                    e*64
                    +
                    i*8
                    +
                    j
                ];

            Kvalues[csrPosition] +=
                KeAll[
                    e*64
                    +
                    i*8
                    +
                    j
                ];
        }
    }
}


// ============================================================
// Commit converged Gauss point state.
// ============================================================

__kernel void commit_state(
    const index_t numberGaussPoints,

    __global const scalar* epTrial,
    __global const scalar* alphaTrial,

    __global scalar* epCommitted,
    __global scalar* alphaCommitted)
{
    size_t gp =
        get_global_id(0);

    if (gp >= (size_t) numberGaussPoints)
        return;

    for (index_t i = 0;
         i < 6;
         ++i)
    {
        epCommitted[
            gp*6 + i
        ] =
            epTrial[
                gp*6 + i
            ];
    }

    alphaCommitted[gp] =
        alphaTrial[gp];
}

)CLC";


std::vector<index_t>
FlattenElementDofs(const Mesh& mesh)
{
    std::vector<index_t> out(
        static_cast<size_t>(mesh.numElements) * 8
    );

    for (index_t e = 0;
         e < mesh.numElements;
         ++e)
    {
        for (index_t i = 0;
             i < 8;
             ++i)
        {
            out[
                static_cast<size_t>(e)*8 + i
            ] =
                mesh.elements[e].dof[i];
        }
    }

    return out;
}

std::vector<index_t>
FlattenElementColors(const Mesh& mesh)
{
    std::vector<index_t> out(
        mesh.numElements
    );

    for (index_t e = 0;
         e < mesh.numElements;
         ++e)
    {
        out[e] =
            mesh.elements[e].color;
    }

    return out;
}


void ApplyDirichletBC(
    const CSRTopology& csr,
    const std::vector<index_t>& fixedDofs,
    std::vector<scalar>& values,
    std::vector<scalar>& residual)
{
    std::vector<char>
        isFixed(
            csr.n,
            0
        );

    for (index_t dof :
         fixedDofs)
    {
        isFixed[dof] = 1;
        residual[dof] = 0.0f;
    }

    for (index_t row = 0;
         row < csr.n;
         ++row)
    {
        for (index_t k =
                 csr.rowPtr[row];
             k <
                 csr.rowPtr[row + 1];
             ++k)
        {
            index_t col =
                csr.colIdx[k];

            if (isFixed[row]
                ||
                isFixed[col])
            {
                values[k] = 0.0f;
            }
        }
    }

    for (index_t dof :
         fixedDofs)
    {
        bool found =
            false;

        for (index_t k =
                 csr.rowPtr[dof];
             k <
                 csr.rowPtr[dof + 1];
             ++k)
        {
            if (csr.colIdx[k]
                ==
                dof)
            {
                values[k] =
                    1.0f;

                found =
                    true;

                break;
            }
        }

        if (!found)
            throw std::runtime_error(
                "Missing diagonal CSR entry."
            );
    }
}
FEMOpenCL InitializeFEMOpenCL(
    const OpenCLRuntime& runtime,
    const Mesh& mesh,
    const CSRTopology& csr)
{
    FEMOpenCL fem{};

    fem.numElements =
        mesh.numElements;

    fem.numDofs =
        mesh.numDofs;

    fem.nnz =
        static_cast<index_t>(
            csr.colIdx.size()
        );

    fem.numGaussPoints =
        mesh.numElements * 4;

    cl_int err;

    // ========================================================
    // Program
    // ========================================================

    const char* source =
        FEMKernelSource;

    fem.program =
        clCreateProgramWithSource(
            runtime.context,
            1,
            &source,
            nullptr,
            &err
        );

    checkOpenCLError(
        err,
        "clCreateProgramWithSource(FEM)"
    );

    err =
        clBuildProgram(
            fem.program,
            1,
            &runtime.device,
            FEM_OPENCL_BUILD_OPTIONS,
            nullptr,
            nullptr
        );

    if (err != CL_SUCCESS) {

        size_t logSize = 0;

        clGetProgramBuildInfo(
            fem.program,
            runtime.device,
            CL_PROGRAM_BUILD_LOG,
            0,
            nullptr,
            &logSize
        );

        std::vector<char> log(logSize);

        clGetProgramBuildInfo(
            fem.program,
            runtime.device,
            CL_PROGRAM_BUILD_LOG,
            logSize,
            log.data(),
            nullptr
        );

        std::cerr
            << "\nFEM OpenCL build log:\n"
            << log.data()
            << '\n';

        checkOpenCLError(
            err,
            "clBuildProgram(FEM)"
        );
    }

    // ========================================================
    // Kernels
    // ========================================================

    fem.kIntegrate =
        clCreateKernel(
            fem.program,
            "integrate_elements",
            &err
        );

    checkOpenCLError(
        err,
        "clCreateKernel(integrate_elements)"
    );

    fem.kZero =
        clCreateKernel(
            fem.program,
            "zero_global_system",
            &err
        );

    checkOpenCLError(
        err,
        "clCreateKernel(zero_global_system)"
    );

    fem.kAssemble =
        clCreateKernel(
            fem.program,
            "assemble_color",
            &err
        );

    checkOpenCLError(
        err,
        "clCreateKernel(assemble_color)"
    );

    fem.kCommit =
        clCreateKernel(
            fem.program,
            "commit_state",
            &err
        );

    checkOpenCLError(
        err,
        "clCreateKernel(commit_state)"
    );

    // ========================================================
    // Flatten static mesh data
    // ========================================================

    std::vector<index_t> elementDofs =
        FlattenElementDofs(mesh);

    std::vector<index_t> elementColors =
        FlattenElementColors(mesh);

    // ========================================================
    // Static topology buffers
    // ========================================================

    fem.dElementDofs =
        clCreateBuffer(
            runtime.context,
            CL_MEM_READ_ONLY |
            CL_MEM_COPY_HOST_PTR,

            elementDofs.size()
            *
            sizeof(index_t),

            elementDofs.data(),
            &err
        );

    checkOpenCLError(
        err,
        "clCreateBuffer(elementDofs)"
    );

    fem.dElementColors =
        clCreateBuffer(
            runtime.context,
            CL_MEM_READ_ONLY |
            CL_MEM_COPY_HOST_PTR,

            elementColors.size()
            *
            sizeof(index_t),

            elementColors.data(),
            &err
        );

    checkOpenCLError(
        err,
        "clCreateBuffer(elementColors)"
    );

    fem.dElementMap =
        clCreateBuffer(
            runtime.context,
            CL_MEM_READ_ONLY |
            CL_MEM_COPY_HOST_PTR,

            csr.elementMap.size()
            *
            sizeof(index_t),

            const_cast<index_t*>(
                csr.elementMap.data()
            ),

            &err
        );

    checkOpenCLError(
        err,
        "clCreateBuffer(elementCSRMap)"
    );

    // ========================================================
    // U
    // ========================================================

    fem.dU =
        clCreateBuffer(
            runtime.context,
            CL_MEM_READ_WRITE,

            static_cast<size_t>(
                fem.numDofs
            )
            *
            sizeof(scalar),

            nullptr,
            &err
        );

    checkOpenCLError(
        err,
        "clCreateBuffer(U)"
    );

    // ========================================================
    // Gauss-point states
    // ========================================================

    const size_t epBytes =
        static_cast<size_t>(
            fem.numGaussPoints
        )
        *
        6
        *
        sizeof(scalar);

    const size_t alphaBytes =
        static_cast<size_t>(
            fem.numGaussPoints
        )
        *
        sizeof(scalar);

    std::vector<scalar> zeroEp(
        static_cast<size_t>(
            fem.numGaussPoints
        ) * 6,
        static_cast<scalar>(0)
    );

    std::vector<scalar> zeroAlpha(
        fem.numGaussPoints,
        static_cast<scalar>(0)
    );

    fem.dEpCommitted =
        clCreateBuffer(
            runtime.context,
            CL_MEM_READ_WRITE |
            CL_MEM_COPY_HOST_PTR,

            epBytes,

            zeroEp.data(),

            &err
        );

    checkOpenCLError(
        err,
        "clCreateBuffer(epCommitted)"
    );

    fem.dAlphaCommitted =
        clCreateBuffer(
            runtime.context,
            CL_MEM_READ_WRITE |
            CL_MEM_COPY_HOST_PTR,

            alphaBytes,

            zeroAlpha.data(),

            &err
        );

    checkOpenCLError(
        err,
        "clCreateBuffer(alphaCommitted)"
    );

    fem.dEpTrial =
        clCreateBuffer(
            runtime.context,
            CL_MEM_READ_WRITE,
            epBytes,
            nullptr,
            &err
        );

    checkOpenCLError(
        err,
        "clCreateBuffer(epTrial)"
    );

    fem.dAlphaTrial =
        clCreateBuffer(
            runtime.context,
            CL_MEM_READ_WRITE,
            alphaBytes,
            nullptr,
            &err
        );

    checkOpenCLError(
        err,
        "clCreateBuffer(alphaTrial)"
    );

    // ========================================================
    // Element matrices/vectors
    // ========================================================

    fem.dKe =
        clCreateBuffer(
            runtime.context,
            CL_MEM_READ_WRITE,

            static_cast<size_t>(
                fem.numElements
            )
            *
            64
            *
            sizeof(scalar),

            nullptr,
            &err
        );

    checkOpenCLError(
        err,
        "clCreateBuffer(element Ke)"
    );

    fem.dElementFint =
        clCreateBuffer(
            runtime.context,
            CL_MEM_READ_WRITE,

            static_cast<size_t>(
                fem.numElements
            )
            *
            8
            *
            sizeof(scalar),

            nullptr,
            &err
        );

    checkOpenCLError(
        err,
        "clCreateBuffer(element fint)"
    );

    // ========================================================
    // Global assembled arrays
    // ========================================================

    fem.dKvalues =
        clCreateBuffer(
            runtime.context,
            CL_MEM_READ_WRITE,

            static_cast<size_t>(
                fem.nnz
            )
            *
            sizeof(scalar),

            nullptr,
            &err
        );

    checkOpenCLError(
        err,
        "clCreateBuffer(global Kvalues)"
    );

    fem.dFint =
        clCreateBuffer(
            runtime.context,
            CL_MEM_READ_WRITE,

            static_cast<size_t>(
                fem.numDofs
            )
            *
            sizeof(scalar),

            nullptr,
            &err
        );

    checkOpenCLError(
        err,
        "clCreateBuffer(global Fint)"
    );

    // ========================================================
    // Workgroup sizes
    // ========================================================

    fem.elementLocalSize =
        std::min<size_t>(
            128,
            chooseLocalSize(
                runtime.device
            )
        );

    fem.elementGlobalSize =
        roundUp(
            static_cast<size_t>(
                fem.numElements
            ),
            fem.elementLocalSize
        );

    fem.systemLocalSize =
        std::min<size_t>(
            256,
            chooseLocalSize(
                runtime.device
            )
        );

    size_t systemCount =
        std::max(
            static_cast<size_t>(
                fem.nnz
            ),
            static_cast<size_t>(
                fem.numDofs
            )
        );

    fem.systemGlobalSize =
        roundUp(
            systemCount,
            fem.systemLocalSize
        );

    return fem;
}

void UploadFEMDisplacement(
    const OpenCLRuntime& runtime,
    FEMOpenCL& fem,
    const std::vector<scalar>& U)
{
    if (
        U.size()
        !=
        static_cast<size_t>(
            fem.numDofs
        )
    )
    {
        throw std::runtime_error(
            "U size mismatch."
        );
    }

    checkOpenCLError(
        clEnqueueWriteBuffer(
            runtime.queue,
            fem.dU,
            CL_FALSE,
            0,

            U.size()
            *
            sizeof(scalar),

            U.data(),

            0,
            nullptr,
            nullptr
        ),
        "Upload FEM displacement"
    );
}

void IntegrateElements(
    const OpenCLRuntime& runtime,
    FEMOpenCL& fem,
    const Mesh& mesh,
    const Material& material)
{
    const scalar hx =
        static_cast<scalar>(
            mesh.h
        );

    const scalar hy =
        static_cast<scalar>(
            mesh.h
        );

    const scalar E =
        material.E;

    const scalar nu =
        material.nu;

    const scalar sigmaY0 =
        material.yieldStress;

    const scalar Hiso =
        material.hardening;

    const scalar thickness =
        material.thickness;

    index_t arg = 0;

    checkOpenCLError(
        clSetKernelArg(
            fem.kIntegrate,
            arg++,
            sizeof(index_t),
            &fem.numElements
        ),
        "integrate numElements"
    );

    checkOpenCLError(
        clSetKernelArg(
            fem.kIntegrate,
            arg++,
            sizeof(scalar),
            &hx
        ),
        "integrate hx"
    );

    checkOpenCLError(
        clSetKernelArg(
            fem.kIntegrate,
            arg++,
            sizeof(scalar),
            &hy
        ),
        "integrate hy"
    );

    checkOpenCLError(
        clSetKernelArg(
            fem.kIntegrate,
            arg++,
            sizeof(scalar),
            &E
        ),
        "integrate E"
    );

    checkOpenCLError(
        clSetKernelArg(
            fem.kIntegrate,
            arg++,
            sizeof(scalar),
            &nu
        ),
        "integrate nu"
    );

    checkOpenCLError(
        clSetKernelArg(
            fem.kIntegrate,
            arg++,
            sizeof(scalar),
            &sigmaY0
        ),
        "integrate sigmaY0"
    );

    checkOpenCLError(
        clSetKernelArg(
            fem.kIntegrate,
            arg++,
            sizeof(scalar),
            &Hiso
        ),
        "integrate Hiso"
    );

    checkOpenCLError(
        clSetKernelArg(
            fem.kIntegrate,
            arg++,
            sizeof(scalar),
            &thickness
        ),
        "integrate thickness"
    );

    checkOpenCLError(
        clSetKernelArg(
            fem.kIntegrate,
            arg++,
            sizeof(cl_mem),
            &fem.dElementDofs
        ),
        "integrate elementDofs"
    );

    checkOpenCLError(
        clSetKernelArg(
            fem.kIntegrate,
            arg++,
            sizeof(cl_mem),
            &fem.dU
        ),
        "integrate U"
    );

    checkOpenCLError(
        clSetKernelArg(
            fem.kIntegrate,
            arg++,
            sizeof(cl_mem),
            &fem.dEpCommitted
        ),
        "integrate epCommitted"
    );

    checkOpenCLError(
        clSetKernelArg(
            fem.kIntegrate,
            arg++,
            sizeof(cl_mem),
            &fem.dAlphaCommitted
        ),
        "integrate alphaCommitted"
    );

    checkOpenCLError(
        clSetKernelArg(
            fem.kIntegrate,
            arg++,
            sizeof(cl_mem),
            &fem.dEpTrial
        ),
        "integrate epTrial"
    );

    checkOpenCLError(
        clSetKernelArg(
            fem.kIntegrate,
            arg++,
            sizeof(cl_mem),
            &fem.dAlphaTrial
        ),
        "integrate alphaTrial"
    );

    checkOpenCLError(
        clSetKernelArg(
            fem.kIntegrate,
            arg++,
            sizeof(cl_mem),
            &fem.dKe
        ),
        "integrate Ke"
    );

    checkOpenCLError(
        clSetKernelArg(
            fem.kIntegrate,
            arg++,
            sizeof(cl_mem),
            &fem.dElementFint
        ),
        "integrate element fint"
    );

    checkOpenCLError(
        clEnqueueNDRangeKernel(
            runtime.queue,
            fem.kIntegrate,
            1,
            nullptr,
            &fem.elementGlobalSize,
            &fem.elementLocalSize,
            0,
            nullptr,
            nullptr
        ),
        "integrate_elements"
    );
}

void ZeroFEMGlobalSystem(
    const OpenCLRuntime& runtime,
    FEMOpenCL& fem)
{
    checkOpenCLError(
        clSetKernelArg(
            fem.kZero,
            0,
            sizeof(index_t),
            &fem.nnz
        ),
        "zero nnz"
    );

    checkOpenCLError(
        clSetKernelArg(
            fem.kZero,
            1,
            sizeof(index_t),
            &fem.numDofs
        ),
        "zero ndof"
    );

    checkOpenCLError(
        clSetKernelArg(
            fem.kZero,
            2,
            sizeof(cl_mem),
            &fem.dKvalues
        ),
        "zero Kvalues"
    );

    checkOpenCLError(
        clSetKernelArg(
            fem.kZero,
            3,
            sizeof(cl_mem),
            &fem.dFint
        ),
        "zero Fint"
    );

    checkOpenCLError(
        clEnqueueNDRangeKernel(
            runtime.queue,
            fem.kZero,
            1,
            nullptr,
            &fem.systemGlobalSize,
            &fem.systemLocalSize,
            0,
            nullptr,
            nullptr
        ),
        "zero_global_system"
    );
}

void AssembleFEMSystem(
    const OpenCLRuntime& runtime,
    FEMOpenCL& fem)
{
    checkOpenCLError(
        clSetKernelArg(
            fem.kAssemble,
            0,
            sizeof(index_t),
            &fem.numElements
        ),
        "assemble numElements"
    );

    checkOpenCLError(
        clSetKernelArg(
            fem.kAssemble,
            2,
            sizeof(cl_mem),
            &fem.dElementColors
        ),
        "assemble colors"
    );

    checkOpenCLError(
        clSetKernelArg(
            fem.kAssemble,
            3,
            sizeof(cl_mem),
            &fem.dElementDofs
        ),
        "assemble DOFs"
    );

    checkOpenCLError(
        clSetKernelArg(
            fem.kAssemble,
            4,
            sizeof(cl_mem),
            &fem.dElementMap
        ),
        "assemble map"
    );

    checkOpenCLError(
        clSetKernelArg(
            fem.kAssemble,
            5,
            sizeof(cl_mem),
            &fem.dKe
        ),
        "assemble Ke"
    );

    checkOpenCLError(
        clSetKernelArg(
            fem.kAssemble,
            6,
            sizeof(cl_mem),
            &fem.dElementFint
        ),
        "assemble element Fint"
    );

    checkOpenCLError(
        clSetKernelArg(
            fem.kAssemble,
            7,
            sizeof(cl_mem),
            &fem.dKvalues
        ),
        "assemble global K"
    );

    checkOpenCLError(
        clSetKernelArg(
            fem.kAssemble,
            8,
            sizeof(cl_mem),
            &fem.dFint
        ),
        "assemble global Fint"
    );

    for (
        index_t color = 0;
        color < 4;
        ++color
    )
    {
        checkOpenCLError(
            clSetKernelArg(
                fem.kAssemble,
                1,
                sizeof(index_t),
                &color
            ),
            "assemble color"
        );

        checkOpenCLError(
            clEnqueueNDRangeKernel(
                runtime.queue,
                fem.kAssemble,
                1,
                nullptr,
                &fem.elementGlobalSize,
                &fem.elementLocalSize,
                0,
                nullptr,
                nullptr
            ),
            "assemble_color"
        );
    }
}

void ReadFEMGlobalSystem(
    const OpenCLRuntime& runtime,
    FEMOpenCL& fem,
    std::vector<scalar>& Kvalues,
    std::vector<scalar>& Fint)
{
    Kvalues.resize(
        fem.nnz
    );

    Fint.resize(
        fem.numDofs
    );

    checkOpenCLError(
        clEnqueueReadBuffer(
            runtime.queue,
            fem.dKvalues,
            CL_TRUE,
            0,

            static_cast<size_t>(
                fem.nnz
            )
            *
            sizeof(scalar),

            Kvalues.data(),

            0,
            nullptr,
            nullptr
        ),
        "Read FEM Kvalues"
    );

    checkOpenCLError(
        clEnqueueReadBuffer(
            runtime.queue,
            fem.dFint,
            CL_TRUE,
            0,

            static_cast<size_t>(
                fem.numDofs
            )
            *
            sizeof(scalar),

            Fint.data(),

            0,
            nullptr,
            nullptr
        ),
        "Read FEM Fint"
    );
}

scalar L2Norm(
    const std::vector<scalar>& x)
{
    double s = 0.0;

    for (scalar v : x)
        s +=
            static_cast<double>(v)
            *
            static_cast<double>(v);

    return static_cast<scalar>(
        std::sqrt(s)
    );
}

scalar L2NormScalar(
    const std::vector<scalar>& x)
{
    double sum = 0.0;

    for (scalar v : x) {
        double vd =
            static_cast<double>(v);

        sum += vd * vd;
    }

    return static_cast<scalar>(
        std::sqrt(sum)
    );
}

scalar RelativeIncrementNorm(
    const std::vector<scalar>& dU,
    const std::vector<scalar>& U)
{
    scalar numerator =
        L2NormScalar(dU);

    scalar denominator =
        std::max(
            L2NormScalar(U),
            static_cast<scalar>(1e-12)
        );

    return numerator /
           denominator;
}

void BuildResidual(
    const std::vector<scalar>& externalForce,
    const std::vector<scalar>& internalForce,
    scalar loadFactor,
    std::vector<scalar>& residual)
{
    residual.resize(
        externalForce.size()
    );

    for (
        size_t i = 0;
        i < residual.size();
        ++i
    )
    {
        residual[i] =
            loadFactor
            *
            externalForce[i]
            -
            internalForce[i];
    }
}



void EvaluateFEMSystem(
    const OpenCLRuntime& runtime,
    FEMOpenCL& fem,
    const Mesh& mesh,
    const Material& material,
    const std::vector<scalar>& U,
    std::vector<scalar>& Kvalues,
    std::vector<scalar>& Fint)
{
    UploadFEMDisplacement(
        runtime,
        fem,
        U
    );

    IntegrateElements(
        runtime,
        fem,
        mesh,
        material
    );

    ZeroFEMGlobalSystem(
        runtime,
        fem
    );

    AssembleFEMSystem(
        runtime,
        fem
    );

    ReadFEMGlobalSystem(
        runtime,
        fem,
        Kvalues,
        Fint
    );
}

void CommitFEMState(
    const OpenCLRuntime& runtime,
    FEMOpenCL& fem)
{
    size_t localSize =
        fem.elementLocalSize;

    size_t globalSize =
        roundUp(
            static_cast<size_t>(
                fem.numGaussPoints
            ),
            localSize
        );

    checkOpenCLError(
        clSetKernelArg(
            fem.kCommit,
            0,
            sizeof(index_t),
            &fem.numGaussPoints
        ),
        "commit numGP"
    );

    checkOpenCLError(
        clSetKernelArg(
            fem.kCommit,
            1,
            sizeof(cl_mem),
            &fem.dEpTrial
        ),
        "commit epTrial"
    );

    checkOpenCLError(
        clSetKernelArg(
            fem.kCommit,
            2,
            sizeof(cl_mem),
            &fem.dAlphaTrial
        ),
        "commit alphaTrial"
    );

    checkOpenCLError(
        clSetKernelArg(
            fem.kCommit,
            3,
            sizeof(cl_mem),
            &fem.dEpCommitted
        ),
        "commit epCommitted"
    );

    checkOpenCLError(
        clSetKernelArg(
            fem.kCommit,
            4,
            sizeof(cl_mem),
            &fem.dAlphaCommitted
        ),
        "commit alphaCommitted"
    );

    checkOpenCLError(
        clEnqueueNDRangeKernel(
            runtime.queue,
            fem.kCommit,
            1,
            nullptr,
            &globalSize,
            &localSize,
            0,
            nullptr,
            nullptr
        ),
        "commit_state"
    );
}


void SolveNonlinearProblem(
    const OpenCLRuntime& runtime,
    FEMOpenCL& fem,
    PCGOpenCL& pcg,

    const Mesh& mesh,
    const CSRTopology& csr,
    const Material& material,

    const std::vector<scalar>& externalForce,
    const std::vector<index_t>& fixedDofs,

    std::vector<scalar>& U,

    index_t numLoadSteps,
    index_t maxNewtonIterations,

    scalar newtonTolerance,
    scalar pcgTolerance,

    index_t maxPCGIterations)
{
    const index_t ndof =
        mesh.numDofs;

    if (
        externalForce.size()
        !=
        static_cast<size_t>(ndof)
    )
    {
        throw std::runtime_error(
            "External force vector size mismatch."
        );
    }

    // ========================================================
    // Initial displacement
    // ========================================================

    U.assign(
        ndof,
        static_cast<scalar>(0)
    );

    // ========================================================
    // Persistent host-side work vectors
    // ========================================================

    std::vector<scalar> Kvalues(
        csr.colIdx.size(),
        static_cast<scalar>(0)
    );

    std::vector<scalar> Fint(
        ndof,
        static_cast<scalar>(0)
    );

    std::vector<scalar> residual(
        ndof,
        static_cast<scalar>(0)
    );

    std::vector<scalar> deltaU(
        ndof,
        static_cast<scalar>(0)
    );

    // ========================================================
    // Full-load external-force norm
    // ========================================================

    const scalar fullForceNorm =
        L2NormScalar(
            externalForce
        );

    // ========================================================
    // Load stepping
    // ========================================================

    for (
        index_t loadStep = 1;
        loadStep <= numLoadSteps;
        ++loadStep
    )
    {
        const scalar loadFactor =
            static_cast<scalar>(
                loadStep
            )
            /
            static_cast<scalar>(
                numLoadSteps
            );

        const scalar currentForceNorm =
            loadFactor
            *
            fullForceNorm;

        std::cout
            << "\n========================================\n"
            << "LOAD STEP "
            << loadStep
            << " / "
            << numLoadSteps
            << '\n'
            << "Load factor = "
            << loadFactor
            << '\n'
            << "========================================\n";

        bool newtonConverged =
            false;

        // ====================================================
        // Newton loop
        // ====================================================

        for (
            index_t newtonIteration = 0;
            newtonIteration <
                maxNewtonIterations;
            ++newtonIteration
        )
        {
            // =================================================
            // 1. Evaluate current nonlinear FEM system
            //
            // Important:
            //
            // Gauss-point integration uses the COMMITTED
            // material state as its starting point and produces
            // a TRIAL state.
            // =================================================

            EvaluateFEMSystem(
                runtime,
                fem,
                mesh,
                material,
                U,
                Kvalues,
                Fint
            );

            // =================================================
            // 2. Global equilibrium residual
            //
            // R = lambda Fext - Fint
            // =================================================

            BuildResidual(
                externalForce,
                Fint,
                loadFactor,
                residual
            );

            // =================================================
            // 3. Apply homogeneous essential BCs
            //
            // This modifies both:
            //
            // K
            // R
            //
            // while preserving symmetry.
            // =================================================

            ApplyDirichletBC(
                csr,
                fixedDofs,
                Kvalues,
                residual
            );

            // =================================================
            // 4. Global residual norm
            // =================================================

            scalar residualNorm =
                L2NormScalar(
                    residual
                );

            scalar relativeResidual =
                residualNorm
                /
                std::max(
                    currentForceNorm,
                    static_cast<scalar>(1)
                );

            std::cout
                << "Newton "
                << newtonIteration
                << ": relative residual = "
                << relativeResidual
                << '\n';

            // =================================================
            // 5. Equilibrium reached
            // =================================================

            if (
                relativeResidual
                <
                newtonTolerance
            )
            {
                newtonConverged =
                    true;

                /*
                    VERY IMPORTANT:

                    The trial states currently correspond to
                    the converged U.

                    Only now do we commit them.
                */

                CommitFEMState(
                    runtime,
                    fem
                );

                /*
                    Ensure the commit is finished before the
                    next load increment starts using the state.
                */

                checkOpenCLError(
                    clFinish(
                        runtime.queue
                    ),
                    "clFinish after material state commit"
                );

                std::cout
                    << "Newton converged in "
                    << newtonIteration
                    << " correction(s).\n";

                break;
            }

            // =================================================
            // 6. Solve tangent problem
            //
            // K_T deltaU = R
            //
            // Initial Newton correction guess = zero.
            // =================================================

            std::fill(
                deltaU.begin(),
                deltaU.end(),
                static_cast<scalar>(0)
            );

            bool pcgConverged =
                solvePCGOpenCL(
                    pcg,
					runtime,
                    Kvalues,
                    residual,
                    deltaU,
                    maxPCGIterations,
                    pcgTolerance
                );

            if (!pcgConverged)
            {
                throw std::runtime_error(
                    "PCG failed to converge during "
                    "Newton iteration."
                );
            }

            // =================================================
            // 7. Newton displacement update
            //
            // U_{k+1} = U_k + deltaU
            // =================================================

            for (
                index_t i = 0;
                i < ndof;
                ++i
            )
            {
                U[i] +=
                    deltaU[i];
            }

            // =================================================
            // Enforce exact homogeneous constraints on U too.
            //
            // In exact arithmetic deltaU on these DOFs is zero,
            // but doing this prevents numerical drift.
            // =================================================

            for (
                index_t dof :
                fixedDofs
            )
            {
                U[dof] =
                    static_cast<scalar>(0);
            }

            // =================================================
            // Diagnostic displacement correction
            // =================================================

            scalar displacementCorrection =
                RelativeIncrementNorm(
                    deltaU,
                    U
                );

            std::cout
                << "          relative |dU| = "
                << displacementCorrection
                << '\n';
        }

        // ====================================================
        // Newton failure
        // ====================================================

        if (!newtonConverged)
        {
            std::cerr
                << "\nNewton failed at load step "
                << loadStep
                << ".\n";

            throw std::runtime_error(
                "Newton-Raphson failed to converge."
            );
        }

        // ====================================================
        // Useful load-step diagnostic
        // ====================================================

        scalar maxDisplacement =
            static_cast<scalar>(0);

        for (scalar value : U) {
            maxDisplacement =
                std::max(
                    maxDisplacement,
                    std::abs(value)
                );
        }

        std::cout
            << "Load step complete."
            << " max |U| = "
            << maxDisplacement
            << '\n';
    }
}


void DestroyFEMOpenCL(FEMOpenCL& fem)
{
    if (fem.dElementDofs)
        clReleaseMemObject(
            fem.dElementDofs
        );

    if (fem.dElementColors)
        clReleaseMemObject(
            fem.dElementColors
        );

    if (fem.dElementMap)
        clReleaseMemObject(
            fem.dElementMap
        );

    if (fem.dU)
        clReleaseMemObject(
            fem.dU
        );

    if (fem.dEpCommitted)
        clReleaseMemObject(
            fem.dEpCommitted
        );

    if (fem.dAlphaCommitted)
        clReleaseMemObject(
            fem.dAlphaCommitted
        );

    if (fem.dEpTrial)
        clReleaseMemObject(
            fem.dEpTrial
        );

    if (fem.dAlphaTrial)
        clReleaseMemObject(
            fem.dAlphaTrial
        );

    if (fem.dKe)
        clReleaseMemObject(
            fem.dKe
        );

    if (fem.dElementFint)
        clReleaseMemObject(
            fem.dElementFint
        );

    if (fem.dKvalues)
        clReleaseMemObject(
            fem.dKvalues
        );

    if (fem.dFint)
        clReleaseMemObject(
            fem.dFint
        );

    if (fem.kIntegrate)
        clReleaseKernel(
            fem.kIntegrate
        );

    if (fem.kZero)
        clReleaseKernel(
            fem.kZero
        );

    if (fem.kAssemble)
        clReleaseKernel(
            fem.kAssemble
        );

    if (fem.kCommit)
        clReleaseKernel(
            fem.kCommit
        );

    if (fem.program)
        clReleaseProgram(
            fem.program
        );

    fem = FEMOpenCL{};
}

void DestroyPCGOpenCL(
    PCGOpenCL& pcg)
{
    // ========================================================
    // Buffers
    // ========================================================

    if (pcg.dRowPtr)
        clReleaseMemObject(
            pcg.dRowPtr
        );

    if (pcg.dColIdx)
        clReleaseMemObject(
            pcg.dColIdx
        );

    if (pcg.dValues)
        clReleaseMemObject(
            pcg.dValues
        );

    if (pcg.dB)
        clReleaseMemObject(
            pcg.dB
        );

    if (pcg.dX)
        clReleaseMemObject(
            pcg.dX
        );

    if (pcg.dR)
        clReleaseMemObject(
            pcg.dR
        );

    if (pcg.dZ)
        clReleaseMemObject(
            pcg.dZ
        );

    if (pcg.dP)
        clReleaseMemObject(
            pcg.dP
        );

    if (pcg.dQ)
        clReleaseMemObject(
            pcg.dQ
        );

    if (pcg.dAx)
        clReleaseMemObject(
            pcg.dAx
        );

    if (pcg.dInvDiag)
        clReleaseMemObject(
            pcg.dInvDiag
        );

    if (pcg.dPartial)
        clReleaseMemObject(
            pcg.dPartial
        );

    // ========================================================
    // Kernels
    // ========================================================

    if (pcg.kSpMV)
        clReleaseKernel(
            pcg.kSpMV
        );

    if (pcg.kBuildInvDiag)
        clReleaseKernel(
            pcg.kBuildInvDiag
        );

    if (pcg.kResidual)
        clReleaseKernel(
            pcg.kResidual
        );

    if (pcg.kJacobi)
        clReleaseKernel(
            pcg.kJacobi
        );

    if (pcg.kCopy)
        clReleaseKernel(
            pcg.kCopy
        );

    if (pcg.kUpdateXR)
        clReleaseKernel(
            pcg.kUpdateXR
        );

    if (pcg.kUpdateP)
        clReleaseKernel(
            pcg.kUpdateP
        );

    if (pcg.kDot)
        clReleaseKernel(
            pcg.kDot
        );

    // ========================================================
    // Program / queue / context
    // ========================================================

    if (pcg.program)
        clReleaseProgram(
            pcg.program
        );


    /*
        Since InitializePCGOpenCL called
        CreateContextDevice(), PCG owns this context.
    */


    pcg = PCGOpenCL{};
}

void DestroyOpenCL(
    OpenCLRuntime& runtime)
{
    if (runtime.queue)
        clReleaseCommandQueue(
            runtime.queue
        );

    if (runtime.context)
        clReleaseContext(
            runtime.context
        );

    runtime = OpenCLRuntime{};
}

