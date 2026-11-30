#include "femhelpers.hpp"
#include "matrixfunctions.hpp"
#include <CL/cl.h>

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

typedef struct{
	scalar dNdx[4];
	scalar dNdy[4];
} ShapeGrads;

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

    return sqrt(SCALAR_C(1.5) * ss);

	
}


inline scalar von_mises_with_deviatoric_stress(const scalar s[6], scalar dev[6])
{
    scalar mean = (s[0] + s[1] + s[2]) / SCALAR_C(3.0);

    dev[0] = s[0] - mean;

    dev[1] = s[1] - mean;

    dev[2] = s[2] - mean;

    dev[3] = s[3];
    dev[4] = s[4];
    dev[5] = s[5];

    scalar ss = dev[0] * dev[0] + dev[1]* dev[1] + dev[2] * dev[2] + SCALAR_C(2.0) *
          ( dev[3] * dev[3] + dev[4] * dev[4] + dev[5] * dev[5]);

    return sqrt(SCALAR_C(1.5) * ss);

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

	//we can find the deviatoric stress from this function
	

    scalar dev[6];
    scalar qTrial = von_mises_with_deviatoric_stress(trial, dev);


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


inline void sigma_only_radial_return_3d(
    scalar E,
    scalar nu,
    scalar sigmaY0,
    scalar Hiso,
    const scalar eps[6],

    const scalar epOld[6],
    scalar alphaOld,

    scalar sigma[6])
{
    scalar G = E /(SCALAR_C(2.0)*(SCALAR_C(1.0) + nu));

    scalar trial[6];

    elastic_stress(E,nu,eps,epOld,trial);

	//we can find the deviatoric stress from this function
	

    scalar dev[6];
    scalar qTrial = von_mises_with_deviatoric_stress(trial, dev);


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
        }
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

	scalar epNew[6];
    for (index_t i = 0;
         i < 6;
         ++i)
    {
        epNew[i] =
            epOld[i]
            +
            dlambda*N[i];
    }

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

    /*
        Local scalar Newton solve for eps_zz.

        Requirement:

            sigma_zz(eps_zz) = 0
    */

    for (index_t iteration = 0;
         iteration < 15;
         ++iteration)
    {
        sigma_only_radial_return_3d(
            E,
            nu,
            sigmaY0,
            Hiso,
            eps,
            epOld,
            alphaOld,
            sigma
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

        scalar de = 1.0e-7f;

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

inline void sigma_only_plane_stress_return(
    scalar E,
    scalar nu,
    scalar sigmaY0,
    scalar Hiso,

    scalar exx,
    scalar eyy,
    scalar gxy,

    const scalar epOld[6],
    scalar alphaOld,

    scalar sigma2D[3])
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

    /*
        Local scalar Newton solve for eps_zz.

        Requirement:

            sigma_zz(eps_zz) = 0
    */

    for (index_t iteration = 0;
         iteration < 15;
         ++iteration)
    {
        sigma_only_radial_return_3d(
            E,
            nu,
            sigmaY0,
            Hiso,
            eps,
            epOld,
            alphaOld,
            sigma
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

        scalar de = 1.0e-7f;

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

    sigma_only_radial_return_3d(
        E,
        nu,
        sigmaY0,
        Hiso,
        eps,
        epOld,
        alphaOld,
        sigma);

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

    scalar C[6])
{
    /*
        Dimensionless perturbation appropriate for strain.
    */
    const scalar de = SCALAR_C(2.0e-6);
    const scalar inv_de = SCALAR_C(1.0) / de;

    scalar sigmaP[3];

    // ========================================================
    // Perturb exx (Column 0: C00, C10, C20)
    // ========================================================
    sigma_only_plane_stress_return(
        E, nu, sigmaY0, Hiso,
        exx + de, eyy, gxy,
        epOld, alphaOld,
        sigmaP);

    C[0] = (sigmaP[0] - sigmaBase[0]) * inv_de; // C00
    C[1] = (sigmaP[1] - sigmaBase[1]) * inv_de; // temporarily holds C10
    C[2] = (sigmaP[2] - sigmaBase[2]) * inv_de; // temporarily holds C20

    // ========================================================
    // Perturb eyy (Column 1: C01, C11, C21)
    // ========================================================
    sigma_only_plane_stress_return(
        E, nu, sigmaY0, Hiso,
        exx, eyy + de, gxy,
        epOld, alphaOld,
        sigmaP);

    C[1] = SCALAR_C(0.5) * (C[1] + (sigmaP[0] - sigmaBase[0]) * inv_de); // 0.5*(C10 + C01)
    C[3] = (sigmaP[1] - sigmaBase[1]) * inv_de;                         // C11
    C[4] = (sigmaP[2] - sigmaBase[2]) * inv_de;                         // temporarily holds C21

    // ========================================================
    // Perturb gxy (Column 2: C02, C12, C22)
    // ========================================================
    sigma_only_plane_stress_return(
        E, nu, sigmaY0, Hiso,
        exx, eyy, gxy + de,
        epOld, alphaOld,
        sigmaP);

    C[2] = SCALAR_C(0.5) * (C[2] + (sigmaP[0] - sigmaBase[0]) * inv_de); // 0.5*(C20 + C02)
    C[4] = SCALAR_C(0.5) * (C[4] + (sigmaP[1] - sigmaBase[1]) * inv_de); // 0.5*(C21 + C12)
    C[5] = (sigmaP[2] - sigmaBase[2]) * inv_de;                         //C22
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
//
//
//
// 
// ============================================================


//we can ignore making B altogether


inline void make_dN(
	scalar xi,
	scalar eta,
	scalar hx,
	scalar hy,
	ShapeGrads *g){

	const scalar cx = SCALAR_C(0.5) / hx;
	const scalar cy = SCALAR_C(0.5) / hy;
	//g->
	//scalar dNdx[4];
	//scalar dNdy[4];
	
	const scalar one_m_eta = SCALAR_C(1.0) - eta;
	const scalar one_p_eta = SCALAR_C(1.0) + eta;
	const scalar one_m_xi =  SCALAR_C(1.0) - xi;
	const scalar one_p_xi = SCALAR_C(1.0) + xi;
	g->dNdx[0] = - cx * one_m_eta;
	g->dNdx[1] =   cx * one_m_eta;
	g->dNdx[2] =   cx * one_p_eta;
	g->dNdx[3] = - cx * one_p_eta;

	g->dNdy[0] = - cy * one_m_xi;
	g->dNdy[1] = - cy * one_p_xi;
	g->dNdy[2] =   cy * one_p_xi;
	g->dNdy[3] =   cy * one_m_xi;


};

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

inline void computeFint(
    const ShapeGrads *g,
    const scalar sigma[3],
    const scalar weight,
    scalar fint[8])
{
    const scalar s0 = sigma[0] * weight;
    const scalar s1 = sigma[1] * weight;
    const scalar s2 = sigma[2] * weight;

    for (index_t a = 0; a < 4; ++a)
    {
        const scalar nx = g->dNdx[a];
        const scalar ny = g->dNdy[a];

        fint[2*a]     += nx * s0 + ny * s2;
        fint[2*a + 1] += ny * s1 + nx * s2;
    }
}


inline void computeKe(
    const scalar B[24],
    const scalar C[9],
    const scalar weight,
    scalar Ke[64])
{
    for (index_t i = 0;
         i < 8;
         ++i)
    {
        for (index_t j = 0;
             j < 8;
             ++j)
        {
            scalar kij =
                (scalar)0;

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

inline void computeKe_sym(
		const ShapeGrads *g,
		const scalar C[6],
		const scalar weight,
		scalar Ke[36]){
	const scalar* dNdx = g->dNdx;
	const scalar* dNdy = g->dNdy;
   
	   //Ke[0]  += weight * (C[0]*dNdx[0]*dNdx[0] + C[2]*dNdx[0]*dNdy[0] + C[2]*dNdy[0]*dNdx[0] + C[5]*dNdy[0]*dNdy[0]);
	   //Ke[1]  += weight * (C[1]*dNdx[0]*dNdy[0] + C[2]*dNdx[0]*dNdx[0] + C[4]*dNdy[0]*dNdy[0] + C[5]*dNdy[0]*dNdx[0]);
	   //Ke[2]  += weight * (C[0]*dNdx[0]*dNdx[1] + C[2]*dNdx[0]*dNdy[1] + C[2]*dNdy[0]*dNdx[1] + C[5]*dNdy[0]*dNdy[1]);
	   //Ke[3]  += weight * (C[1]*dNdx[0]*dNdy[1] + C[2]*dNdx[0]*dNdx[1] + C[4]*dNdy[0]*dNdy[1] + C[5]*dNdy[0]*dNdx[1]);
	   //Ke[4]  += weight * (C[0]*dNdx[0]*dNdx[2] + C[2]*dNdx[0]*dNdy[2] + C[2]*dNdy[0]*dNdx[2] + C[5]*dNdy[0]*dNdy[2]);
	   //Ke[5]  += weight * (C[1]*dNdx[0]*dNdy[2] + C[2]*dNdx[0]*dNdx[2] + C[4]*dNdy[0]*dNdy[2] + C[5]*dNdy[0]*dNdx[2]);
	   //Ke[6]  += weight * (C[0]*dNdx[0]*dNdx[3] + C[2]*dNdx[0]*dNdy[3] + C[2]*dNdy[0]*dNdx[3] + C[5]*dNdy[0]*dNdy[3]);
	   //Ke[7]  += weight * (C[1]*dNdx[0]*dNdy[3] + C[2]*dNdx[0]*dNdx[3] + C[4]*dNdy[0]*dNdy[3] + C[5]*dNdy[0]*dNdx[3]);
	   //
	   //Ke[8]  += weight * (C[3]*dNdy[0]*dNdy[0] + C[4]*dNdy[0]*dNdx[0] + C[4]*dNdx[0]*dNdy[0] + C[5]*dNdx[0]*dNdx[0]);
	   //Ke[9]  += weight * (C[1]*dNdy[0]*dNdx[1] + C[4]*dNdy[0]*dNdy[1] + C[2]*dNdx[0]*dNdx[1] + C[5]*dNdx[0]*dNdy[1]);
	   //Ke[10] += weight * (C[3]*dNdy[0]*dNdy[1] + C[4]*dNdy[0]*dNdx[1] + C[4]*dNdx[0]*dNdy[1] + C[5]*dNdx[0]*dNdx[1]);
	   //Ke[11] += weight * (C[1]*dNdy[0]*dNdx[2] + C[4]*dNdy[0]*dNdy[2] + C[2]*dNdx[0]*dNdx[2] + C[5]*dNdx[0]*dNdy[2]);
	   //Ke[12] += weight * (C[3]*dNdy[0]*dNdy[2] + C[4]*dNdy[0]*dNdx[2] + C[4]*dNdx[0]*dNdy[2] + C[5]*dNdx[0]*dNdx[2]);
	   //Ke[13] += weight * (C[1]*dNdy[0]*dNdx[3] + C[4]*dNdy[0]*dNdy[3] + C[2]*dNdx[0]*dNdx[3] + C[5]*dNdx[0]*dNdy[3]);
	   //Ke[14] += weight * (C[3]*dNdy[0]*dNdy[3] + C[4]*dNdy[0]*dNdx[3] + C[4]*dNdx[0]*dNdy[3] + C[5]*dNdx[0]*dNdx[3]);
	   //
	   //
	   //Ke[15] += weight * (C[0]*dNdx[1]*dNdx[1] + C[2]*dNdx[1]*dNdy[1] + C[2]*dNdy[1]*dNdx[1] + C[5]*dNdy[1]*dNdy[1]);
	   //Ke[16] += weight * (C[1]*dNdx[1]*dNdy[1] + C[2]*dNdx[1]*dNdx[1] + C[4]*dNdy[1]*dNdy[1] + C[5]*dNdy[1]*dNdx[1]);
	   //Ke[17] += weight * (C[0]*dNdx[1]*dNdx[2] + C[2]*dNdx[1]*dNdy[2] + C[2]*dNdy[1]*dNdx[2] + C[5]*dNdy[1]*dNdy[2]);
	   //Ke[18] += weight * (C[1]*dNdx[1]*dNdy[2] + C[2]*dNdx[1]*dNdx[2] + C[4]*dNdy[1]*dNdy[2] + C[5]*dNdy[1]*dNdx[2]);
	   //Ke[19] += weight * (C[0]*dNdx[1]*dNdx[3] + C[2]*dNdx[1]*dNdy[3] + C[2]*dNdy[1]*dNdx[3] + C[5]*dNdy[1]*dNdy[3]);
	   //Ke[20] += weight * (C[1]*dNdx[1]*dNdy[3] + C[2]*dNdx[1]*dNdx[3] + C[4]*dNdy[1]*dNdy[3] + C[5]*dNdy[1]*dNdx[3]);
	   //
	   //Ke[21] += weight * (C[3]*dNdy[1]*dNdy[1] + C[4]*dNdy[1]*dNdx[1] + C[4]*dNdx[1]*dNdy[1] + C[5]*dNdx[1]*dNdx[1]);
	   //Ke[22] += weight * (C[1]*dNdy[1]*dNdx[2] + C[4]*dNdy[1]*dNdy[2] + C[2]*dNdx[1]*dNdx[2] + C[5]*dNdx[1]*dNdy[2]);
	   //Ke[23] += weight * (C[3]*dNdy[1]*dNdy[2] + C[4]*dNdy[1]*dNdx[2] + C[4]*dNdx[1]*dNdy[2] + C[5]*dNdx[1]*dNdx[2]);
	   //Ke[24] += weight * (C[1]*dNdy[1]*dNdx[3] + C[4]*dNdy[1]*dNdy[3] + C[2]*dNdx[1]*dNdx[3] + C[5]*dNdx[1]*dNdy[3]);
	   //Ke[25] += weight * (C[3]*dNdy[1]*dNdy[3] + C[4]*dNdy[1]*dNdx[3] + C[4]*dNdx[1]*dNdy[3] + C[5]*dNdx[1]*dNdx[3]);
	   //
	   //
	   //Ke[26] += weight * (C[0]*dNdx[2]*dNdx[2] + C[2]*dNdx[2]*dNdy[2] + C[2]*dNdy[2]*dNdx[2] + C[5]*dNdy[2]*dNdy[2]);
	   //Ke[27] += weight * (C[1]*dNdx[2]*dNdy[2] + C[2]*dNdx[2]*dNdx[2] + C[4]*dNdy[2]*dNdy[2] + C[5]*dNdy[2]*dNdx[2]);
	   //Ke[28] += weight * (C[0]*dNdx[2]*dNdx[3] + C[2]*dNdx[2]*dNdy[3] + C[2]*dNdy[2]*dNdx[3] + C[5]*dNdy[2]*dNdy[3]);
	   //Ke[29] += weight * (C[1]*dNdx[2]*dNdy[3] + C[2]*dNdx[2]*dNdx[3] + C[4]*dNdy[2]*dNdy[3] + C[5]*dNdy[2]*dNdx[3]);
	   //
	   //Ke[30] += weight * (C[3]*dNdy[2]*dNdy[2] + C[4]*dNdy[2]*dNdx[2] + C[4]*dNdx[2]*dNdy[2] + C[5]*dNdx[2]*dNdx[2]);
	   //Ke[31] += weight * (C[1]*dNdy[2]*dNdx[3] + C[4]*dNdy[2]*dNdy[3] + C[2]*dNdx[2]*dNdx[3] + C[5]*dNdx[2]*dNdy[3]);
	   //Ke[32] += weight * (C[3]*dNdy[2]*dNdy[3] + C[4]*dNdy[2]*dNdx[3] + C[4]*dNdx[2]*dNdy[3] + C[5]*dNdx[2]*dNdx[3]);
	   //
	   //Ke[33] += weight * (C[0]*dNdx[3]*dNdx[3] + C[2]*dNdx[3]*dNdy[3] + C[2]*dNdy[3]*dNdx[3] + C[5]*dNdy[3]*dNdy[3]);
	   //Ke[34] += weight * (C[1]*dNdx[3]*dNdy[3] + C[2]*dNdx[3]*dNdx[3] + C[4]*dNdy[3]*dNdy[3] + C[5]*dNdy[3]*dNdx[3]);
	   //
	   //Ke[35] += weight * (C[3]*dNdy[3]*dNdy[3] + C[4]*dNdy[3]*dNdx[3] + C[4]*dNdx[3]*dNdy[3] + C[5]*dNdx[3]*dNdx[3]);
   
    const scalar wC0 = weight * C[0];
    const scalar wC1 = weight * C[1];
    const scalar wC2 = weight * C[2];
    const scalar wC3 = weight * C[3];
    const scalar wC4 = weight * C[4];
    const scalar wC5 = weight * C[5];
   
   	index_t idx = 0;

    for (index_t a = 0; a < 4; ++a)
       {
           const scalar ax = dNdx[a];
           const scalar ay = dNdy[a];
   
           for (index_t b = a; b < 4; ++b)
           {
               const scalar bx = dNdx[b];
               const scalar by = dNdy[b];
   
               Ke[idx++] += wC0*ax*bx + wC2*(ax*by + ay*bx) + wC5*ay*by;
   
               Ke[idx++] += wC1*ax*by + wC2*ax*bx + wC4*ay*by + wC5*ay*bx;
           }
   
           Ke[idx++] += wC3*ay*ay + SCALAR_C(2.0)*wC4*ax*ay + wC5*ax*ax;
   
           for (index_t b = a + 1; b < 4; ++b)
           {
               const scalar bx = dNdx[b];
               const scalar by = dNdy[b];
   
               Ke[idx++] += wC1*ay*bx + wC2*ax*bx + wC4*ay*by + wC5*ax*by;
   
               Ke[idx++] += wC3*ay*by + wC4*(ay*bx + ax*by) + wC5*ax*bx;
           }
      }

};




// =============================================
// CSR Fixed RectangleMap
// =============================================
	inline index_t FindCSRPosition(
	    index_t row,
	    index_t col,
	    __global const index_t* row_ptr,
	    __global const index_t* col_idx)
	{
	    for (
	        index_t k = row_ptr[row];
	        k < row_ptr[row + 1];
	        ++k
	    )
	    {
	        if (col_idx[k] == col)
	            return k;
	    }
	
	    return -1;
}

inline void Assemble(
    const index_t elementDofs[8],

    const scalar Ke[36],
    const scalar fint[8],

    __global const index_t* row_ptr,
    __global const index_t* col_idx,

    __global scalar* Kvalues,
    __global scalar* Fint)
{
    // ========================================================
    // Internal force
    // ========================================================

    for (index_t i = 0;
         i < 8;
         ++i)
    {
        const index_t I =
            elementDofs[i];

        Fint[I] +=
            fint[i];
    }

    // ========================================================
    // Tangent stiffness
    // ========================================================

	 index_t idx = 0;
	
	for (index_t i = 0; i < 8; ++i)
	{
	    const index_t I = elementDofs[i];
	
	    const scalar diag_val = Ke[idx++];
	    const index_t pos_diag = FindCSRPosition(I, I, row_ptr, col_idx);
	
	    if (pos_diag >= 0)
	    {
	        Kvalues[pos_diag] += diag_val;
	    }
	
	    // 2. Strictly upper-triangular entries (j > i) -> scatter to (I, J) and (J, I)
	    for (index_t j = i + 1; j < 8; ++j)
	    {
	        const scalar val = Ke[idx++];
	        const index_t J = elementDofs[j];
	
	        const index_t pos_ij = FindCSRPosition(I, J, row_ptr, col_idx);
	        if (pos_diag >= 0 && pos_ij >= 0) // or simply: if (pos_ij >= 0)
	        {
	            Kvalues[pos_ij] += val;
	        }
	
	        const index_t pos_ji = FindCSRPosition(J, I, row_ptr, col_idx);
	        if (pos_ji >= 0)
	        {
	            Kvalues[pos_ji] += val;
	        }
	    }
	}


}

//=======================
//BuildResidual
//=======================
__kernel void build_residual(
    const index_t n,
    const scalar loadFactor,

    __global const scalar* Fext,
    __global const scalar* Fint,

    __global scalar* R)
{
    const index_t i =
        get_global_id(0);

    if (i >= n)
        return;

    R[i] =
        loadFactor * Fext[i]
        -
        Fint[i];
}


//====
//Apply matrix bc
//===

__kernel void apply_matrix_bc(
    const index_t n,

    __global const index_t* row_ptr,
    __global const index_t* col_idx,

    __global scalar* values,

    __global const uchar* fixedMask)
{
    const index_t row =
        get_global_id(0);

    if (row >= n)
        return;

    for (index_t k = row_ptr[row];
         k < row_ptr[row + 1];
         ++k)
    {
        const index_t col =
            col_idx[k];

        if (fixedMask[row] ||
            fixedMask[col])
        {
            values[k] =
                (scalar)0;

            if (row == col &&
                fixedMask[row])
            {
                values[k] =
                    (scalar)1;
            }
        }
    }
}

//======================
//Apply residual BC
//======================

__kernel void apply_residual_bc(
    const index_t n,

    __global scalar* R,

    __global const uchar* fixedMask)
{
    const index_t i =
        get_global_id(0);

    if (i >= n)
        return;

    if (fixedMask[i])
        R[i] = (scalar)0;
}
//=======================
//Update displacements
//=======================

__kernel void update_displacement(
    const index_t n,

    __global scalar* U,
    __global const scalar* dU,

    __global const uchar* fixedMask)
{
    const index_t i =
        get_global_id(0);

    if (i >= n)
        return;

    if (fixedMask[i])
    {
        U[i] =
            (scalar)0;
    }
    else
    {
        U[i] +=
            dU[i];
    }
}



// ============================================================
// Element integration kernel
// ============================================================


__kernel void integrate_assemble_color(
    const index_t numElements,
    const index_t targetColor,

    const scalar hx,
    const scalar hy,

    const scalar E,
    const scalar nu,
    const scalar sigmaY0,
    const scalar Hiso,
    const scalar thickness,

    const index_t elementsPerRow,
    __global const index_t* elementDofs,

    __global const scalar* U,

    // committed material state
    __global const scalar* epCommitted,
    __global const scalar* alphaCommitted,

    // trial material state
    __global scalar* epTrial,
    __global scalar* alphaTrial,

    // CSR topology
    __global const index_t* row_ptr,
    __global const index_t* col_idx,

    // assembled global system
    __global scalar* Kvalues,
    __global scalar* Fint)
{
    // Compact checkerboard indexing for the row-major rectangular mesh.
    const index_t nx = elementsPerRow;
    const index_t ny = numElements / nx;
    const index_t parityX = targetColor & 1;
    const index_t parityY = (targetColor >> 1) & 1;
    const index_t colorNx = (nx + 1 - parityX) / 2;
    const index_t colorNy = (ny + 1 - parityY) / 2;
    const size_t colorCount = (size_t)colorNx * (size_t)colorNy;
    const size_t i = get_global_id(0);

    // Only work-group padding is inactive; the guard also handles empty colors.
    if (i >= colorCount)
        return;

    const index_t ex = 2 * (index_t)(i % (size_t)colorNx) + parityX;
    const index_t ey = 2 * (index_t)(i / (size_t)colorNx) + parityY;
    const index_t e = ey * nx + ex;

    // ========================================================
    // Gather element DOFs and displacement
    // ========================================================

    index_t dofs[8];
    scalar ue[8];

    for (index_t i = 0;
         i < 8;
         ++i)
    {
        dofs[i] =
            elementDofs[
                e*8 + i
            ];

        ue[i] =
            U[dofs[i]];
    }

    // ========================================================
    // Element-local storage
    //
    // PRIVATE MEMORY
    // ========================================================

	//was 64
    scalar Ke[36] = {0};
    scalar fint[8] = {0};


    // ========================================================
    // 2x2 Gauss quadrature
    // ========================================================

    const scalar g =
        (scalar)0.5773502691896257645;

    const scalar gpXi[4] =
    {
        -g,
         g,
         g,
        -g
    };

    const scalar gpEta[4] =
    {
        -g,
        -g,
         g,
         g
    };

    /*
        For rectangular Q4:

            detJ = hx*hy/4

        Gauss weights are all 1.
    */

    const scalar integrationWeight =
        ((scalar)0.25)
        *
        hx
        *
        hy
        *
        thickness;

    // ========================================================
    // Gauss point loop
    // ========================================================

    for (index_t gp = 0;
         gp < 4;
         ++gp)
    {
        // ----------------------------------------------------
        // B matrix
        // ----------------------------------------------------
		// We'll eventually need to get rid of it

        //scalar B[24];
		ShapeGrads Grads[1];

        //make_B(
        //    gpXi[gp],
        //    gpEta[gp],
        //    hx,
        //    hy,
        //    B
        //);

		
		make_dN(
			  gpXi[gp],
			  gpEta[gp],
			  hx,
			  hy,
			  Grads
			  );



        // ----------------------------------------------------
        // epsilon = B * ue
        //
        // [eps_xx, eps_yy, gamma_xy]
        // ----------------------------------------------------

        scalar eps[3] =
        {
            (scalar)0,
            (scalar)0,
            (scalar)0
        };

		for (index_t a = 0; a < 4; ++a)
		{
		    const scalar dNdx = Grads[0].dNdx[a];
		    const scalar dNdy = Grads[0].dNdy[a];
		
		    const scalar ux = ue[2*a];
		    const scalar uy = ue[2*a + 1];
		
		    eps[0] += dNdx * ux;                 // exx
		    eps[1] += dNdy * uy;                 // eyy
		    eps[2] += dNdy * ux + dNdx * uy;     // gxy
		}

        // ----------------------------------------------------
        // Retrieve committed material state
        // ----------------------------------------------------

        const index_t state =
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

        const scalar alphaOld =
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

        // ----------------------------------------------------
        // Write trial state
        //
        // Each element appears in exactly one color launch,
        // so every Gauss point is written exactly once.
        // ----------------------------------------------------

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
        // Consistent tangent
        // ----------------------------------------------------

        //scalar C[9];
		scalar C[6];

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
        // Element internal force contribution
        // ----------------------------------------------------

        computeFint(
            Grads,
            sigma,
            integrationWeight,
            fint
        );

        // ----------------------------------------------------
        // Element tangent stiffness contribution
        // ----------------------------------------------------

        computeKe_sym(
            Grads,
            C,
            integrationWeight,
            Ke
        );
    }

    // ========================================================
    // IMMEDIATE ASSEMBLY
    //
    // No dKe.
    // No dElementFint.
    // No elementMap.
    // ========================================================

    Assemble(
        dofs,
        Ke,
        fint,

        row_ptr,
        col_idx,

        Kvalues,
        Fint
    );
}

// ============================================================
// Zero assembled arrays before each Newton iteration.
// ============================================================


__kernel void zero_global_system(
    const index_t nnz,
    const index_t ndof,

    __global scalar* Kvalues,
    __global scalar* Fint)
{
    const index_t i =
        get_global_id(0);

    if (i < nnz)
        Kvalues[i] =
            (scalar)0;

    if (i < ndof)
        Fint[i] =
            (scalar)0;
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

void ApplyDirichletBC(
    const OpenCLRuntime& runtime,
    FEMOpenCL& fem,
    SparseMatrixOpenCL& sparse)
{
    // ========================================================
    // Modify matrix
    //
    // Fixed row/column -> 0
    // Fixed diagonal   -> 1
    // ========================================================

    size_t matrixGlobalSize =
        roundUp(
            static_cast<size_t>(
                sparse.n
            ),
            fem.systemLocalSize
        );

    checkOpenCLError(
        clEnqueueNDRangeKernel(
            runtime.queue,
            fem.kApplyMatrixBC,
            1,
            nullptr,
            &matrixGlobalSize,
            &fem.systemLocalSize,
            0,
            nullptr,
            nullptr
        ),
        "apply_matrix_bc"
    );

    // ========================================================
    // Modify residual
    //
    // Fixed DOF -> R_i = 0
    // ========================================================

    size_t residualGlobalSize =
        roundUp(
            static_cast<size_t>(
                fem.numDofs
            ),
            fem.systemLocalSize
        );

    checkOpenCLError(
        clEnqueueNDRangeKernel(
            runtime.queue,
            fem.kApplyResidualBC,
            1,
            nullptr,
            &residualGlobalSize,
            &fem.systemLocalSize,
            0,
            nullptr,
            nullptr
        ),
        "apply_residual_bc"
    );
}


FEMOpenCL InitializeFEMOpenCL(
    const OpenCLRuntime& runtime,
	SparseMatrixOpenCL& mat,
	ResidualIncrementOpenCL& incr,
	const std::vector<scalar>& externalForce,
	const std::vector<index_t>& fixedDofs,
    Mesh& mesh,
	const Material& material)
{
    FEMOpenCL fem{};
    // Shared CSR/residual/increment buffers are uploaded before FEM binds them.
    if (!mat.dRowPtr || !mat.dColIdx || !mat.dKvalues || !incr.dResidual || !incr.ddeltaU ||
        mat.n != mesh.numDofs || externalForce.size() != static_cast<size_t>(mesh.numDofs))
        throw std::invalid_argument("Initialize shared system buffers before FEM; dimensions must match.");
    if (mesh.elements.size() != static_cast<size_t>(mesh.numElements))
        throw std::invalid_argument("FEM initialization requires host element records (not already consumed).");
    if (mesh.Nx < 2 || mesh.Ny < 2 ||
        static_cast<size_t>(mesh.Nx - 1) * static_cast<size_t>(mesh.Ny - 1) !=
            static_cast<size_t>(mesh.numElements))
        throw std::invalid_argument("FEM assembly requires a nonempty rectangular element grid.");

    fem.numElements =
        mesh.numElements;

    fem.numDofs =
        mesh.numDofs;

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

    fem.kIntegrateAssemble =
        clCreateKernel(
            fem.program,
            "integrate_assemble_color",
            &err
        );

	KernelInfoLogger(fem.kIntegrateAssemble,runtime.device, "integrate_assemble_color");

    checkOpenCLError(
        err,
        "clCreateKernel(integrate_assemble_color)"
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

fem.kBuildResidual =
    clCreateKernel(
        fem.program,
        "build_residual",
        &err
    );

checkOpenCLError(
    err,
    "clCreateKernel(build_residual)"
);


fem.kApplyMatrixBC =
    clCreateKernel(
        fem.program,
        "apply_matrix_bc",
        &err
    );

checkOpenCLError(
    err,
    "clCreateKernel(apply_matrix_bc)"
);


fem.kApplyResidualBC =
    clCreateKernel(
        fem.program,
        "apply_residual_bc",
        &err
    );

checkOpenCLError(
    err,
    "clCreateKernel(apply_residual_bc)"
);


fem.kUpdateDisplacement =
    clCreateKernel(
        fem.program,
        "update_displacement",
        &err
    );

checkOpenCLError(
    err,
    "clCreateKernel(update_displacement)"
);


checkOpenCLError(
    err,
    "clCreateKernel(update_displacement)"
);

    // ========================================================
    // CL_MEM_COPY_HOST_PTR completes the connectivity upload before returning,
    // so the temporary dies at the end of the statement. Colors are implicit.
    // ========================================================

    const auto uploadIndices = [&](const std::vector<index_t>& data, const char* name) {
        cl_mem buffer = clCreateBuffer(runtime.context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
            data.size() * sizeof(index_t), const_cast<index_t*>(data.data()), &err);
        checkOpenCLError(err, name);
        return buffer;
    };
    fem.dElementDofs = uploadIndices(FlattenElementDofs(mesh), "clCreateBuffer(elementDofs)");

    // No assembly, solver, analytical or output routine uses the element records
    // after this upload. swap releases capacity; clear() alone would retain it.
    std::vector<Q4Element>().swap(mesh.elements);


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

    fem.dEpCommitted =
        clCreateBuffer(
            runtime.context,
            CL_MEM_READ_WRITE,
            epBytes,
			nullptr,
            &err
        );

    checkOpenCLError(
        err,
        "clCreateBuffer(epCommitted)"
    );
	cl_uchar zero = 0;

	checkOpenCLError(
			clEnqueueFillBuffer(runtime.queue, fem.dEpCommitted, &zero, sizeof(zero), 0, epBytes, 0, nullptr, nullptr), "clEnqueueFillBuffer(fem.dEpComitted)");


    fem.dAlphaCommitted =
        clCreateBuffer(
            runtime.context,
            CL_MEM_READ_WRITE,
            alphaBytes,
			nullptr,
            &err
        );

    checkOpenCLError(
        err,
        "clCreateBuffer(alphaCommitted)"
    );


	checkOpenCLError(
			clEnqueueFillBuffer(runtime.queue, fem.dAlphaCommitted, &zero, sizeof(zero), 0, alphaBytes, 0, nullptr, nullptr), "clEnqueueFillBuffer(fem.dAlphaCommitted)");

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
    // Global assembled arrays
    // ========================================================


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
            chooseLocalSize(
                runtime.device
            );
        

    fem.systemLocalSize =
    chooseLocalSize( runtime.device );

    size_t systemCount =
        std::max(
            static_cast<size_t>(
                mat.nnz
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

    fem.rightHandVectorGlobalSize =
        roundUp(
            fem.numDofs,
            fem.systemLocalSize
        );

	const size_t vectorBytes =
	    static_cast<size_t>(
	        fem.numDofs
	    )
	    *
	    sizeof(scalar);
	
	fem.dFext =
	    clCreateBuffer(
	        runtime.context,
	        CL_MEM_READ_ONLY |
	        CL_MEM_COPY_HOST_PTR,
	
	        vectorBytes,
	
	        const_cast<scalar*>(
	            externalForce.data()
	        ),
	
	        &err
	    );
	
	checkOpenCLError(
	    err,
	    "clCreateBuffer(Fext)"
	);


	std::vector<cl_uchar>
	fixedMask(
	    fem.numDofs,
	    static_cast<cl_uchar>(0)
	);
	
	for (index_t dof : fixedDofs)
	{
	    if (
	        dof < 0 ||
	        dof >= fem.numDofs
	    )
	    {
	        throw std::runtime_error(
	            "Fixed DOF out of range."
	        );
	    }
	
	    fixedMask[dof] =
	        static_cast<cl_uchar>(1);
	}

	fem.dFixedMask =
	    clCreateBuffer(
	        runtime.context,
	        CL_MEM_READ_ONLY |
	        CL_MEM_COPY_HOST_PTR,
	
	        static_cast<size_t>(
	            fem.numDofs
	        )
	        *
	        sizeof(cl_uchar),
	
	        fixedMask.data(),
	
	        &err
	    );
	
	checkOpenCLError(
	    err,
	    "clCreateBuffer(fixedMask)"
	);

	//Because they will remain constantt (forever!)
	//and ever




    // mat and incr remain the owners of the shared device allocations.

//Setting kernel arguments
//================================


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
	

    checkOpenCLError(
        clSetKernelArg(
            fem.kIntegrateAssemble,
            0,
            sizeof(index_t),
            &fem.numElements
        ),
        "integrate-assemble numElements"
    );

    checkOpenCLError(
        clSetKernelArg(
            fem.kIntegrateAssemble,
            2,
            sizeof(scalar),
            &hx
        ),
        "integrate-assemble hx"
    );

    checkOpenCLError(
        clSetKernelArg(
            fem.kIntegrateAssemble,
            3,
            sizeof(scalar),
            &hy
        ),
        "integrate-assemble hy"
    );

    checkOpenCLError(
        clSetKernelArg(
            fem.kIntegrateAssemble,
            4,
            sizeof(scalar),
            &E
        ),
        "integrate-assemble E"
    );

    checkOpenCLError(
        clSetKernelArg(
            fem.kIntegrateAssemble,
            5,
            sizeof(scalar),
            &nu
        ),
        "integrate-assemble nu"
    );

    checkOpenCLError(
        clSetKernelArg(
            fem.kIntegrateAssemble,
            6,
            sizeof(scalar),
            &sigmaY0
        ),
        "integrate-assemble sigmaY0"
    );

    checkOpenCLError(
        clSetKernelArg(
            fem.kIntegrateAssemble,
            7,
            sizeof(scalar),
            &Hiso
        ),
        "integrate-assemble Hiso"
    );

    checkOpenCLError(
        clSetKernelArg(
            fem.kIntegrateAssemble,
            8,
            sizeof(scalar),
            &thickness
        ),
        "integrate-assemble thickness"
    );

    const index_t elementsPerRow = mesh.Nx - 1;
    checkOpenCLError(
        clSetKernelArg(
            fem.kIntegrateAssemble,
            9,
            sizeof(index_t),
            &elementsPerRow
        ),
        "integrate-assemble elementsPerRow"
    );

    checkOpenCLError(
        clSetKernelArg(
            fem.kIntegrateAssemble,
            10,
            sizeof(cl_mem),
            &fem.dElementDofs
        ),
        "integrate-assemble dofs"
    );

    checkOpenCLError(
        clSetKernelArg(
            fem.kIntegrateAssemble,
            11,
            sizeof(cl_mem),
            &fem.dU
        ),
        "integrate-assemble U"
    );

    checkOpenCLError(
        clSetKernelArg(
            fem.kIntegrateAssemble,
            12,
            sizeof(cl_mem),
            &fem.dEpCommitted
        ),
        "integrate-assemble epCommitted"
    );

    checkOpenCLError(
        clSetKernelArg(
            fem.kIntegrateAssemble,
            13,
            sizeof(cl_mem),
            &fem.dAlphaCommitted
        ),
        "integrate-assemble alphaCommitted"
    );

    checkOpenCLError(
        clSetKernelArg(
            fem.kIntegrateAssemble,
            14,
            sizeof(cl_mem),
            &fem.dEpTrial
        ),
        "integrate-assemble epTrial"
    );

    checkOpenCLError(
        clSetKernelArg(
            fem.kIntegrateAssemble,
            15,
            sizeof(cl_mem),
            &fem.dAlphaTrial
        ),
        "integrate-assemble alphaTrial"
    );

    checkOpenCLError(
        clSetKernelArg(
            fem.kIntegrateAssemble,
            16,
            sizeof(cl_mem),
            &mat.dRowPtr
        ),
        "integrate-assemble row_ptr"
    );

    checkOpenCLError(
        clSetKernelArg(
            fem.kIntegrateAssemble,
            17,
            sizeof(cl_mem),
            &mat.dColIdx
        ),
        "integrate-assemble col_idx"
    );

	//ResidualIncrementOpenCL incr;
    checkOpenCLError(
        clSetKernelArg(
            fem.kIntegrateAssemble,
            18,
            sizeof(cl_mem),
            &mat.dKvalues

        ),
        "integrate-assemble Kvalues"
    );

    checkOpenCLError(
        clSetKernelArg(
            fem.kIntegrateAssemble,
            19,
            sizeof(cl_mem),
            &fem.dFint
        ),
        "integrate-assemble Fint"
    );





	checkOpenCLError(
    clSetKernelArg(
        fem.kBuildResidual,
        0,
        sizeof(index_t),
        &fem.numDofs
    ),
    "buildResidual n"
);

	//Argument 1 changes
	//(See BuildResidual)
checkOpenCLError(
    clSetKernelArg(
        fem.kBuildResidual,
        2,
        sizeof(cl_mem),
        &fem.dFext
    ),
    "buildResidual Fext"
);

checkOpenCLError(
    clSetKernelArg(
        fem.kBuildResidual,
        3,
        sizeof(cl_mem),
        &fem.dFint
    ),
    "buildResidual Fint"
);

checkOpenCLError(
    clSetKernelArg(
        fem.kBuildResidual,
        4,
        sizeof(cl_mem),
        &incr.dResidual
    ),
    "buildResidual R"
);

checkOpenCLError(
    clSetKernelArg(
        fem.kApplyMatrixBC,
        0,
        sizeof(index_t),
        &mat.n
    ),
    "matrixBC n"
);

checkOpenCLError(
    clSetKernelArg(
        fem.kApplyMatrixBC,
        1,
        sizeof(cl_mem),
        &mat.dRowPtr
    ),
    "matrixBC row_ptr"
);

checkOpenCLError(
    clSetKernelArg(
        fem.kApplyMatrixBC,
        2,
        sizeof(cl_mem),
        &mat.dColIdx
    ),
    "matrixBC col_idx"
);

checkOpenCLError(
    clSetKernelArg(
        fem.kApplyMatrixBC,
        3,
        sizeof(cl_mem),
        &mat.dKvalues
    ),
    "matrixBC values"
);

checkOpenCLError(
    clSetKernelArg(
        fem.kApplyMatrixBC,
        4,
        sizeof(cl_mem),
        &fem.dFixedMask
    ),
    "matrixBC fixedMask"
);

checkOpenCLError(
    clSetKernelArg(
        fem.kApplyResidualBC,
        0,
        sizeof(index_t),
        &fem.numDofs
    ),
    "residualBC n"
);

checkOpenCLError(
    clSetKernelArg(
        fem.kApplyResidualBC,
        1,
        sizeof(cl_mem),
		&incr.dResidual
    ),
    "residualBC residual"
);

checkOpenCLError(
    clSetKernelArg(
        fem.kApplyResidualBC,
        2,
        sizeof(cl_mem),
        &fem.dFixedMask
    ),
    "residualBC fixedMask"
);


checkOpenCLError(
    clSetKernelArg(
        fem.kUpdateDisplacement,
        0,
        sizeof(index_t),
        &fem.numDofs
    ),
    "updateDisplacement n"
);

checkOpenCLError(
    clSetKernelArg(
        fem.kUpdateDisplacement,
        1,
        sizeof(cl_mem),
        &fem.dU
    ),
    "updateDisplacement U"
);

checkOpenCLError(
    clSetKernelArg(
        fem.kUpdateDisplacement,
        2,
        sizeof(cl_mem),
        &incr.ddeltaU
    ),
    "updateDisplacement U"
);


checkOpenCLError(
    clSetKernelArg(
        fem.kUpdateDisplacement,
        3,
        sizeof(cl_mem),
        &fem.dFixedMask
    ),
    "updateDisplacement fixedMask"
);




    return fem;
}

//void UploadFEMDisplacement

void IntegrateElementsAssembleColor(
    const OpenCLRuntime& runtime,
	SparseMatrixOpenCL&,
	ResidualIncrementOpenCL&,
    FEMOpenCL& fem,
    const Mesh& mesh,
    const Material&)
{
    const index_t nx = mesh.Nx - 1;
    const index_t ny = mesh.Ny - 1;

    // The in-order queue serializes colors, which can share assembly entries.
    for (index_t color = 0;
         color < 4;
         ++color)
    {
        const index_t parityX = color & 1;
        const index_t parityY = (color >> 1) & 1;
        const index_t colorNx = (nx + 1 - parityX) / 2;
        const index_t colorNy = (ny + 1 - parityY) / 2;
        const size_t colorCount =
            static_cast<size_t>(colorNx) * static_cast<size_t>(colorNy);

        if (colorCount == 0)
            continue;

        const size_t globalSize = roundUp(colorCount, fem.elementLocalSize);

        checkOpenCLError(
            clSetKernelArg(
                fem.kIntegrateAssemble,
                1,
                sizeof(index_t),
                &color
            ),
            "integrate-assemble color"
        );

        checkOpenCLError(
            clEnqueueNDRangeKernel(
                runtime.queue,
                fem.kIntegrateAssemble,
                1,
                nullptr,
                &globalSize,
                &fem.elementLocalSize,
                0,
                nullptr,
                nullptr
            ),
            "integrate_assemble_color"
        );
    }
}

void ZeroFEMGlobalSystem(
    const OpenCLRuntime& runtime,
	SparseMatrixOpenCL& mat,
	ResidualIncrementOpenCL&,
    FEMOpenCL& fem)
{
    checkOpenCLError(
        clSetKernelArg(
            fem.kZero,
            0,
            sizeof(index_t),
            &mat.nnz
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
            &mat.dKvalues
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



//void ReadFEMGlobalSystem(



//scalar RelativeIncrementNorm(
//    const std::vector<scalar>& dU,
//    const std::vector<scalar>& U)
//{
//    scalar numerator =
//        L2NormScalar(dU);
//
//    scalar denominator =
//        std::max(
//            L2NormScalar(U),
//            static_cast<scalar>(1e-12)
//        );
//
//    return numerator /
//           denominator;
//}



void BuildResidual(
    const OpenCLRuntime& runtime,
    FEMOpenCL& fem,
    scalar loadFactor)
{

    checkOpenCLError(
        clSetKernelArg(
            fem.kBuildResidual,
            1,
            sizeof(scalar),
            &loadFactor
        ),
        "buildResidual loadFactor"
    );


    checkOpenCLError(
        clEnqueueNDRangeKernel(
            runtime.queue,
            fem.kBuildResidual,
            1,
            nullptr,
            &fem.rightHandVectorGlobalSize,
            &fem.systemLocalSize,
            0,
            nullptr,
            nullptr
        ),
        "build_residual"
    );
}





void EvaluateFEMSystem(
    const OpenCLRuntime& runtime,
	SparseMatrixOpenCL& mat,
    FEMOpenCL& fem,
    const Mesh& mesh,
    const Material& material,
    //const std::vector<scalar>& U,
    //std::vector<scalar>& Kvalues,
    //std::vector<scalar>& Fint,
	ResidualIncrementOpenCL incr)

{
    // ========================================================
    // 1. Clear global system ONCE
    // ========================================================

    ZeroFEMGlobalSystem(
        runtime,
		mat,
		incr,
        fem
    );

    // ========================================================
    // 3. Four-color integration + immediate assembly
    //
    // Internally:
    //
    // color 0
    //   integrate -> Ke/fint -> assemble
    //
    // color 1
    //   integrate -> Ke/fint -> assemble
    //
    // color 2
    //   integrate -> Ke/fint -> assemble
    //
    // color 3
    //   integrate -> Ke/fint -> assemble
    // ========================================================

    IntegrateElementsAssembleColor(
        runtime,
		mat,
		incr,
        fem,
        mesh,
        material
    );

    // ========================================================
    // 4. Read assembled system to host
    //
    // Temporary architecture.
    //
    // Eventually K and residual stay on the GPU and go
    // directly into PCG.
    // ========================================================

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

void UpdateFEMDisplacement(
    const OpenCLRuntime& runtime,
    FEMOpenCL& fem,
    cl_mem dDeltaU)
{
    checkOpenCLError(
        clSetKernelArg(
            fem.kUpdateDisplacement,
            2,
            sizeof(cl_mem),
            &dDeltaU
        ),
        "updateDisplacement deltaU"
    );

    checkOpenCLError(
        clEnqueueNDRangeKernel(
            runtime.queue,
            fem.kUpdateDisplacement,
            1,
            nullptr,
            &fem.rightHandVectorGlobalSize,
            &fem.systemLocalSize,
            0,
            nullptr,
            nullptr
        ),
        "update_displacement"
    );
}



void SolveNonlinearProblem(
    const OpenCLRuntime& runtime,
	SparseMatrixOpenCL& mat,
    FEMOpenCL& fem,
    PCGOpenCL& pcg,

    const Mesh& mesh,
    const Material& material,

    //const std::vector<index_t>& fixedDofs,

    //std::vector<scalar>& U,
	//externalFroce is is in fem.dFext, fixedDofs is in fem.dFixedMask, 
	//U is now fem.dU
	//deltaU is  now incr.ddeltaU

	std::vector<scalar>& solution,
	ResidualIncrementOpenCL& incr,
    index_t numLoadSteps,
    index_t maxNewtonIterations,

    scalar newtonTolerance,
    scalar pcgTolerance,

    index_t maxPCGIterations, index_t checkEveryPCGIteration,
    LinearSolverBackend linearSolver, bool SVMDesired, const std::array<SVMType, 5> OrderOfDesiredSVM)
{
    if (numLoadSteps <= 0 || maxNewtonIterations <= 0 ||
        !std::isfinite(newtonTolerance) || newtonTolerance <= 0)
        throw std::invalid_argument("Invalid nonlinear iteration limits or tolerance.");
    const index_t ndof =
        mesh.numDofs;

    std::cout << "Linear solver: " << LinearSolverName(linearSolver) << '\n';
    std::unique_ptr<ViennaCLSolver> librarySolver;
    if (linearSolver == LinearSolverBackend::ViennaCLCG) {
        librarySolver = std::make_unique<ViennaCLSolver>(runtime, mat, incr);
    } else if (!pcg.program) {
        // Allocate custom workspace only when this backend is actually selected.
        pcg = InitializePCGWorkspaceOpenCL(runtime, mat, incr,
                                           maxPCGIterations, checkEveryPCGIteration, CL_FALSE, SVMDesired, OrderOfDesiredSVM);
    }

    // ========================================================
    // Initial displacement
    // ========================================================

    //U.assign(
    //    ndof,
    //    static_cast<scalar>(0)
    //);
	


	scalar fill_pattern = (scalar) 0.0; // initialization value
	size_t buffer_size_bytes = ndof * sizeof(scalar);

	ReductionOpenCL redct(runtime, ndof);
	NormResidualScalars normrs(runtime, redct);

	solution.resize(ndof);
	
	checkOpenCLError(clEnqueueFillBuffer(
	    runtime.queue,
	    fem.dU,          	    
		&fill_pattern,          	
		sizeof(scalar),          
	    0,                      	    
		buffer_size_bytes,
	    0, NULL, NULL           // Events setup
	), "clEnqueueFillBuffer" "fem.dU");




    // ========================================================
    // Persistent host-side work vectors
    // ========================================================

	//used to be colIdx.size()
	buffer_size_bytes = mat.nnz * sizeof(scalar);
	checkOpenCLError(clEnqueueFillBuffer(
	    runtime.queue,
	    mat.dKvalues,          	    
		&fill_pattern,          	
		sizeof(scalar),          
	    0,                      	    
		buffer_size_bytes,
	    0, NULL, NULL           // Events setup
	), "clEnqueueFillBuffer" "mat.dKvalues");


  //  std::vector<scalar> Fint(
  //      ndof,
  //      static_cast<scalar>(0)
  //  );
  
	buffer_size_bytes = ndof * sizeof(scalar);
	checkOpenCLError(clEnqueueFillBuffer(
	    runtime.queue,
	    fem.dFint,          	    
		&fill_pattern,          	
		sizeof(scalar),          
	    0,                      	    
		buffer_size_bytes,
	    0, NULL, NULL         
	), "clEnqueueFillBuffer" "fem.dFint");


  //  std::vector<scalar> residual(
  //      ndof,
  //      static_cast<scalar>(0)
  //  );


	checkOpenCLError(clEnqueueFillBuffer(
	    runtime.queue,
	    incr.dResidual,          	    
		&fill_pattern,          	
		sizeof(scalar),          
	    0,                      	    
		buffer_size_bytes,
	    0, NULL, NULL           
	), "clEnqueueFillBuffer" "incr.dResidual");

  //  std::vector<scalar> deltaU(
  //      ndof,
  //      static_cast<scalar>(0)
  //  );

	checkOpenCLError(clEnqueueFillBuffer(
	    runtime.queue,
	    incr.ddeltaU,          	    
		&fill_pattern,          	
		sizeof(scalar),          
	    0,                      	    
		buffer_size_bytes,
	    0, NULL, NULL           
	), "clEnqueueFillBuffer" "incr.ddeltaU");


    // ========================================================
    // Full-load external-force norm
    // ========================================================

	
    scalar fullForceNorm;
 //       L2NormScalar(
 //           externalForce
 //       );

	redct.DeviceL2Norm(runtime, fem.dFext, &fullForceNorm, normrs.dfullForceNorm);

    // ========================================================
    // Load stepping
    // ========================================================

	//maxPCGIterations ~ 5000
	//checkEvery ~ 72
	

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
				mat,
                fem,
                mesh,
                material,
				incr
            );

            // =================================================
            // 2. Global equilibrium residual
            //
            // R = lambda Fext - Fint
            // =================================================

            BuildResidual(
					runtime,
					fem,
					loadFactor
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
				runtime,
				fem,
				mat	
            );

            // =================================================
            // 4. Global residual norm
            // =================================================

          //  scalar residualNorm =
          //      L2NormScalar(
          //          residual
          //      );
		  scalar residualNorm;
			redct.DeviceL2Norm(runtime, incr.dResidual, &residualNorm, normrs.dresidualNorm);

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

           // std::fill(
           //     deltaU.begin(),
           //     deltaU.end(),
           //     static_cast<scalar>(0)
           // );

		checkOpenCLError(clEnqueueFillBuffer(
		    runtime.queue,
		    incr.ddeltaU,          	    
			&fill_pattern,          	
			sizeof(scalar),          
		    0,                      	    
			buffer_size_bytes,
		    0, NULL, NULL           
		), "clEnqueueFillBuffer" "incr.ddeltaU");

            bool pcgConverged;
            if (librarySolver) {
                const auto result = librarySolver->Solve(maxPCGIterations, pcgTolerance);
                pcgConverged = result.converged;
                std::cout << "ViennaCL: " << result.iterations
                          << " iterations, true relative residual = " << result.relativeResidual << '\n';
            } else {
                pcgConverged = solvePCGOpenCL(pcg, mat, runtime, incr,
                                             maxPCGIterations, checkEveryPCGIteration, pcgTolerance);
            }

            if (!pcgConverged)
            {
                throw std::runtime_error(std::string(LinearSolverName(linearSolver)) +
                                         " failed to converge during Newton iteration.");
            }

            // =================================================
            // 7. Newton displacement update
            //
            // U_{k+1} = U_k + deltaU
            // =================================================

		   	//UPDATE FEM DISPLACEMENT DOES BOTH
           // for (
           //     index_t i = 0;
           //     i < ndof;
           //     ++i
           // )
           // {
           //     U[i] +=
           //         deltaU[i];
           // }

            //for (
            //    index_t dof :
            //    fixedDofs
            //)
            //{
            //    U[dof] =
            //        static_cast<scalar>(0);
            //}
			
		   UpdateFEMDisplacement(
		   	 runtime,
		   	 fem,
		   	 incr.ddeltaU);


            // =================================================
            // Diagnostic displacement correction
            // =================================================

            // Keep the result on the device; only the diagnostic scalar is read.
            normrs.RelativeIncrementNorm(runtime, incr.ddeltaU, fem.dU,
                                          normrs.dDisplacementCorrection);
            scalar displacementCorrection = 0;
            checkOpenCLError(clEnqueueReadBuffer(runtime.queue, normrs.dDisplacementCorrection,
                                CL_TRUE, 0, sizeof(scalar), &displacementCorrection,
                                0, nullptr, nullptr), "Read relative displacement correction");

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

        redct.DeviceMaxAbs(runtime, fem.dU, &maxDisplacement, normrs.dMaxDisplacement);

        std::cout
            << "Load step complete."
            << " max |U| = "
            << maxDisplacement
            << '\n';
    }
    checkOpenCLError(clEnqueueReadBuffer(runtime.queue, fem.dU, CL_TRUE, 0,
                        static_cast<size_t>(ndof) * sizeof(scalar), solution.data(),
                        0, nullptr, nullptr), "Read final FEM displacement");
}


void DestroyFEMOpenCL(FEMOpenCL& fem)
{
    if (fem.dElementDofs)
        clReleaseMemObject(
            fem.dElementDofs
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


    if (fem.dFext) clReleaseMemObject(fem.dFext);
    if (fem.dFixedMask) clReleaseMemObject(fem.dFixedMask);

    if (fem.dFint)
        clReleaseMemObject(
            fem.dFint
        );


    if (fem.kZero)
        clReleaseKernel(
            fem.kZero
        );


    if (fem.kCommit)
        clReleaseKernel(
            fem.kCommit
        );

    for (cl_kernel kernel : {fem.kIntegrateAssemble, fem.kBuildResidual,
                            fem.kApplyMatrixBC, fem.kApplyResidualBC, fem.kUpdateDisplacement})
        if (kernel) clReleaseKernel(kernel);

    if (fem.program)
        clReleaseProgram(
            fem.program
        );

    fem = FEMOpenCL{};
}


void DestroyResidualIncrement(ResidualIncrementOpenCL& incr){
	if (incr.dResidual){
		clReleaseMemObject(incr.dResidual);
	};

	if (incr.ddeltaU){
		clReleaseMemObject(incr.ddeltaU);
	};

	if (incr.ResidualVector){
		clReleaseMemObject(incr.ResidualVector);
	};
	incr = ResidualIncrementOpenCL{};

};

void DestroyPCGOpenCL(
    PCGOpenCL& pcg, const OpenCLRuntime& runtime)
{
    DestroyPCGFlags(runtime, pcg.flagHandler);
    // ========================================================
    // Buffers
    // ========================================================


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

    for (cl_mem buffer : {pcg.dReduceA, pcg.dReduceB, pcg.dRho, pcg.dPAP,
                          pcg.dRhoNew, pcg.dRNormSquared, pcg.dBNormSquared,
                          pcg.dAlpha, pcg.dBeta, pcg.dIterationFlags})
        if (buffer) clReleaseMemObject(buffer);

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

    for (cl_kernel kernel : {pcg.kComputeAlpha, pcg.kComputeBeta, pcg.kSetRhoRhoNew,
                            pcg.kReduceSum, pcg.kSetFlags})
        if (kernel) clReleaseKernel(kernel);

    // ========================================================
    // Program / queue / context
    // ========================================================

    if (pcg.program)
        clReleaseProgram(
            pcg.program
        );


    // The caller owns the shared runtime, matrix and increment buffers.


    pcg = PCGOpenCL{};
}

void DestroyOpenCL(
    OpenCLRuntime& runtime)
{
    if (runtime.queue) checkOpenCLError(clFinish(runtime.queue), "Finish OpenCL cleanup");
    runtime.viennaCLContext.reset();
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


void DestroySparseMatrix(SparseMatrixOpenCL& mat){

    if (mat.dRowPtr)
        clReleaseMemObject(
				mat.dRowPtr
        );

    if (mat.dColIdx)
        clReleaseMemObject(
				mat.dColIdx
        );

    if (mat.dKvalues)
        clReleaseMemObject(
				mat.dKvalues
        );

    mat = SparseMatrixOpenCL{};

};
