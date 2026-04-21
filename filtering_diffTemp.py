import numpy as np
import matplotlib.pyplot as plt
import pickle
from scipy.interpolate import interp1d, RegularGridInterpolator, interp2d, LinearNDInterpolator, CloughTocher2DInterpolator
from scipy.integrate import odeint, tplquad, dblquad, quad
from matplotlib import cm
import time
from pttools.bubble import Bubble, Phase
from pttools.bubble.alpha import alpha_n_max_bag
from pttools.models import BagModel
from droplet import Droplet
from scipy.optimize import minimize_scalar


def f_amax(alpha_n, v_wall, model):
    try:
        bubble = Bubble(model, v_wall=v_wall, alpha_n=alpha_n)
        v_plasma = np.amax(bubble.v)
        v_plus = -(v_plasma-v_wall)/(1-v_wall*v_plasma)
        droplet = Droplet(model, v_wall=-v_plus, w_outside=bubble.wn)
        if any(droplet.xi > 0):
            return 0
        return -alpha_n
    except Exception:
        return 0


def f_amin(alpha_n, v_wall, model):
    try:
        bubble = Bubble(model, v_wall=v_wall, alpha_n=alpha_n)
        return alpha_n
    except Exception:
        return v_wall*100


def alpha_max(v_wall, model):
    a_max = alpha_n_max_bag(v_wall)
    res = minimize_scalar(f_amax, bounds=(0, a_max), args=(v_wall, model))
    return res.x


def alpha_min(v_wall, model):
    a_max = alpha_n_max_bag(v_wall)
    res = minimize_scalar(f_amin, bounds=(0, a_max), args=(v_wall, model))
    return res.x


def Temperature(z, Tin, Tout, T0):
    """
    Temperature (function of z)
    """
    return 1/2 * (Tin-Tout) * (1 + np.tanh(12*z*T0)) + Tout


def dT_dz(z, Tin, Tout, T0):
    """
    z derivative of the temperature (function of z)
    """
    return 6 * T0 * (Tin-Tout) * (1/np.cosh(12*z*T0))**2


def mass_chi(z, m_chi_in, Temp):
    """
    chi mass in the wall (function of z)
    """
    return m_chi_in * (1 + np.tanh(12*z*Temp))/2


def derivativez_mass_chi(z, m_chi_in, Temp):
    """
    d/dz of chi mass (function of z)
    """
    return 6 * m_chi_in * Temp * (1/np.cosh(12*z*Temp))**2


def find_T_vp_from_bubble(v_wall, alpha_n, T_scale, calc_droplet=True):
    print("temperatures from pttools")
    model = BagModel(a_s=11.65, a_b=11.582548)
    t_crit = model.T_crit
    bubble = Bubble(model, v_wall=v_wall, alpha_n=alpha_n)

    t_plus = model.temp(bubble.wp, Phase.SYMMETRIC)
    t_minus = model.temp(bubble.wm, Phase.BROKEN)
    t_nuc = model.temp(bubble.wn, Phase.SYMMETRIC)

    v_plasma = np.amax(bubble.v)
    v_plus = -(v_plasma-v_wall)/(1-v_wall*v_plasma)

    print(v_plus)

    Td = None
    if calc_droplet:
        print("finding droplet")
        Td = T_for_droplet(model, -v_plus, bubble.wn)
        Td = Td[-1]
        Td = Td/t_nuc * T_scale

    Tout, Tin, T_crit, T0 = scale_Temps(t_plus, t_minus, t_nuc, t_crit, T_scale)
    print("temperatures found")
    return Tin, Tout, T0, T_crit, v_plus, Td


def scale_Temps(t_plus, t_minus, t_nuc, t_crit, T_scale):
    T0 = T_scale
    T_plus = t_plus/t_nuc * T_scale
    T_minus = t_minus/t_nuc * T_scale
    T_crit = t_crit/t_nuc * T_scale
    return T_plus, T_minus, T_crit, T0


def T_for_droplet(model, v_plus, T_out_d):
    droplet = Droplet(model, v_wall=v_plus, w_outside=T_out_d)
    T = droplet.T
    return T


# def alpha_max(v_wall):
#     """
#     ref arxiv.org/pdf/1004.4187 eq. 38
#     """
#     return 1/3*(1-v_wall)**(-13/10)


# def get_expansion_vw_from_droplet_vw(v_w_droplet, alpha):
#     k = - v_w_droplet / alpha

#     v_w = 1-1/3*a_max**(-10/13)
#     return v_w

def get_vw_droplet_from_expansion_vw(v_w, alpha):
    a_max = alpha_max(v_w)
    k = - v_w / a_max
    v_w_droplet = k * alpha + v_w

    return v_w_droplet


def dYdlambda(Y, lam, mchi_in, T):
    """
    Sets up the the differential equation so they can be solved by odeint
    """
    z, p = Y
    return [p,
            - mass_chi(z, mchi_in, T) * derivativez_mass_chi(z, mchi_in, T)]


def lambda_sols(zmax, pmax, m_chi_in, Temp, z_inf, plot=True):
    r"""
    Solves the particle paths in (z, p_z) space.
    The z axis ranges from -zmax to z_inf, where -zmax is in the false minimum
    and z_inf is inside a bubble in the true minimum.
    The momentum p_z ranges from -pmax to pmax.

    Parameters
    ----------
    zmax : np.float
        Defines the range in z.
    pmax : np.float
        Defines the range in p_z.
    m_chi_in : np.float
        DM mass inside a bubble in the true vacuum.
    Temp : np.float
        Temperature.
    z_inf : np.float
        Defines the range in z.
    plot : boolean
        If True, plots the particle paths as curves in (z, p_z) space

    Returns
    -------
    z_sols_in : array
        Defines the z locations of particle paths that start from outside of
        the bubble. A 2D array of shape (N_in, Npoints). Npoints gives the
        numper of points on a specific path and N_in=N_out+N_inout, where
        N_in is the number of ingoing paths, including those that bounce back,
        N_out is the number of outgoing paths and N_inout is the number of
        paths that bounce back.
    p_sols_in : array
        Defines the p locations of particle paths that start from outside of
        the bubble. A 2D array of shape (N_in, Npoints), similar to z_sols_in.
    z_sols_out : array
        Defines the p locations of particle paths that start from inside of
        the bubble. A 2D array of shape (N_out, Npoints).
    p_sols_out : array
        Defines the p locations of particle paths that start from inside of
        the bubble. A 2D array of shape (N_out, Npoints).
    lam : array
        Corresponds to particle speed when on a spacific path in (z, p_z)
        space. A 2D array of shape (N_in, Npoints), where N_in corresponds to
        particle speeds of the ingoing paths (defined by z_sols_in and
        p_sols_in). The first N_out of these correspond also to the outgoing
        particle paths (defined by z_sols_out and p_sols_out). Npoints gives
        the amount of points on a specific path.

    """
    print("finding paths in (z,p_z) space")

    N_lam = 10001
    N_curves_in = 80

    lam_in = np.zeros((N_curves_in, N_lam))
    p_sols_in = np.zeros((N_curves_in, N_lam))
    z_sols_in = np.zeros((N_curves_in, N_lam))

    lam_out = np.zeros((N_curves_in, N_lam))
    p_sols_out = np.zeros((N_curves_in, N_lam))
    z_sols_out = np.zeros((N_curves_in, N_lam))

    lam_try = np.linspace(0, zmax*10**-4, N_lam)

    p0_in = np.linspace(pmax/100, pmax, N_curves_in)[::-1]

    for index, p0 in enumerate(-p0_in):

        z0 = zmax
        lam_out[index] = lam_try
        i = 0
        while True:
            i += 1
            sol = odeint(dYdlambda, (z_inf, p0), lam_out[index],
                         args=(m_chi_in, Temp))
            if i > 200:
                plt.plot(sol[:, 0], sol[:, 1], "o")
                plt.show()
            z_last = sol[-1, 0]

            if z_last <= -zmax and z_last >= -zmax*1.2:
                break
            elif z_last > -zmax:
                lam_out[index] *= 5
            else:
                lam_out[index] /= 1.1

        z_sols_out[index, :] = sol[:, 0]
        p_sols_out[index, :] = sol[:, 1]

        if plot:
            plt.plot(sol[:, 0], sol[:, 1])

    print("lines out done")

    for index in range(N_curves_in):

        lam_try = lam_out[index]

        z0 = -zmax
        i_at_z = -1  # (np.abs(z_sols_out[index] + z_inf)).argmin()
        p0 = -p_sols_out[index, i_at_z]

        i = 0
        while True:
            i += 1
            sol = odeint(dYdlambda, (z0, p0), lam_try,
                         args=(m_chi_in, Temp))
            z_last = sol[-1, 0]
            # print(index)
            if i > 200:
                plt.plot(sol[:, 0], sol[:, 1])
                plt.show()
            if z_last >= zmax and z_last <= zmax*1.2:
                break
            elif z_last < zmax:
                # print("make bigger true", z_last<zmax)
                lam_try *= 4.5
            else:
                # print("make smaller", z_last<zmax)
                lam_try /= 1.1
            # if (index>39):
            #     print(z_last, zmax,lam_try[-1])
            #     plt.plot(sol[:,0],sol[:,1])
            #     plt.axvline(zmax)
            #     plt.axvline(zmax*1.3)
            #     plt.show()
        z_sols_in[index, :] = sol[:, 0]
        p_sols_in[index, :] = sol[:, 1]

        lam_in[index] = lam_try
        if plot:
            plt.plot(sol[:, 0], sol[:, 1])

    print("lines in done")

    pmid = p_sols_in[-1, 0]

    # print(p_sols_in[-2, -1],p_sols_in[-1, 0])
    if p_sols_in[-2, -1] > p_sols_in[-1, 0]:
        lam = lam_in
        z_sols_in = z_sols_in
        p_sols_in = p_sols_in

    else:
        N_curves_inout = 30
        lam_inout = np.zeros((N_curves_inout, N_lam))
        p_sols_inout = np.zeros((N_curves_inout, N_lam))
        z_sols_inout = np.zeros((N_curves_inout, N_lam))
        p0_inout = np.linspace(0, pmid, N_curves_inout+2)[::-1]

        for index, p0 in enumerate(p0_inout[1:-1]):

            if p0 == 0:
                continue

            z_0 = -zmax

            lam_inout[index] = lam_try
            while True:
                # print(index)
                sol = odeint(dYdlambda, (z_0, p0), lam_inout[index],
                            args=(m_chi_in, Temp))
                z_last = sol[-1, 0]
                if z_last <= -zmax and z_last >= -zmax*1.5:
                    break
                elif z_last < -zmax*1.5 or z_last > zmax:
                    lam_inout[index] /= 1.2
                else:
                    lam_inout[index] *= 5
                # if index>=14:
                #     plt.plot(sol[:,0],sol[:,1])
                #     plt.show()

            z_sols_inout[index, :] = sol[:, 0]
            p_sols_inout[index, :] = sol[:, 1]

            if plot:
                plt.plot(sol[:, 0], sol[:, 1])

        print("lines inout done")

        lam = np.vstack((lam_in, lam_inout))
        z_sols_in = np.vstack((z_sols_in, z_sols_inout))
        p_sols_in = np.vstack((p_sols_in, p_sols_inout))

    if plot:
        plt.xlim(-z_inf*1.4, z_inf*1.4)
        plt.savefig("lambda_sols.png")
        plt.show()

    print("path found")
    # z_sols_in = z_sols_in[::5]
    # p_sols_in = p_sols_in[::5]
    # z_sols_out = z_sols_out[::5]

    return z_sols_in, p_sols_in, z_sols_out, p_sols_out, lam, lam_out


def dAdlambda(A, lam, mchi_in, Tin, Tout, T0, v_w, g, z_func, pz_func, I):
    """
    Sets up the the differential equation so it can be solved by odeint
    """
    z = z_func(lam)
    pz = pz_func(lam)
    Temp = Temperature(z, Tin, Tout, T0)
    dTempz = dT_dz(z, Tin, Tout, T0)
    mchi = mass_chi(z, mchi_in, T0)
    dAdl = A * (
        mchi * (v_w / Temp) * derivativez_mass_chi(z, mchi_in, T0)
        + dTempz * (v_w * pz**2/Temp**2
                    - pz/Temp
                    - pz/Temp**2 * np.sqrt(pz**2 + mchi**2)
                    )
    ) - (A-1) * g * 2*np.pi/Temp * I((z, pz)) * np.exp(-v_w*pz/Temp)

    return dAdl


def solve_A(z_sols_in, p_sols_in, z_sols_out, p_sols_out, I, lam_in, lam_out, zmax, m_chi_in, Tin, Tout, T0, v_w, g):

    A_sols_in = np.zeros((len(z_sols_in), len(lam_in[0])))
    for i in range(len(z_sols_in)):
        lam = lam_in[i]
        z = z_sols_in[i]
        z_func = interp1d(lam, z, kind="quadratic", fill_value="extrapolate")
        pz_func = interp1d(lam, p_sols_in[i],
                           kind="quadratic", fill_value="extrapolate")
        A0 = 1
        sol_A = odeint(dAdlambda, A0, lam,
                       args=(m_chi_in, Tin, Tout, T0, v_w, g, z_func, pz_func, I))
        A_sols_in[i] = sol_A[:, 0]

    A_sols_out = np.zeros((len(z_sols_out), len(lam_in[0])))
    for i in range(len(z_sols_out)):
        lam = lam_out[i]
        z = z_sols_out[i]
        z_func = interp1d(lam, z, kind="quadratic", fill_value="extrapolate")
        pz_func = interp1d(lam, p_sols_out[i],
                           kind="quadratic", fill_value="extrapolate")
        i_at_z = (np.abs(z_sols_in[i] - zmax)).argmin()
        A0 = A_sols_in[i, i_at_z]
        sol_A = odeint(dAdlambda, A0, lam,
                       args=(m_chi_in, Tin, Tout, T0, v_w, g, z_func, pz_func, I))
        A_sols_out[i] = sol_A[:, 0]

    return A_sols_in, A_sols_out


def interpolate2D_A(z_sols_in, p_sols_in, z_sols_out, p_sols_out, A_sols_in, A_sols_out):
    z_points = np.append(z_sols_in, z_sols_out)
    p_points = np.append(p_sols_in, p_sols_out)
    points = list(zip(z_points, p_points))
    print(np.shape(points))
    A_list = np.append(A_sols_in, A_sols_out)
    print(np.shape(A_list))
    interp = LinearNDInterpolator(list(zip(z_points, p_points)), A_list)
    return interp


def arccoth(x):
    return np.arctanh(1/x)


def arccot(x):
    return np.arctan(1/x)


def I_deltaf(p, p_perp, Sigma, A, mchi, T, z):
    # any constants in the integral cancel out in the division
    if A == 1:
        Integrand = p_perp * Sigma((z, p)) * np.exp(-np.sqrt(p**2 + p_perp**2 + mchi**2)/T)
    else:
        Integrand = p_perp * A((z, p)) * Sigma((z, p)) * np.exp(-np.sqrt(p**2 + p_perp**2 + mchi**2)/T)
    return Integrand


def integral_for_deltaf(zmax, A, m_chi_in, Temp, pmax, Sigma):
    Nz = 51
    z = np.linspace(-zmax, zmax, Nz)
    res = np.zeros((Nz,))

    plim = (-pmax, pmax)
    p_perplim = (-np.inf, np.inf)

    for i, z_i in enumerate(z):
        print(z_i)
        m_chi = mass_chi(z_i, m_chi_in, Temp)
        # t1 = time.time()
        # TODO !!!! try to do the integral in log space
        res[i] = dblquad(I_deltaf,
                        plim[0], plim[1],
                        p_perplim[0], p_perplim[1],
                        args=(Sigma, A, m_chi, Temp, z_i))[0]
        # print(j, time.time()-t1)
    print(res)
    return res


def g_for_delta_f(Sigma, A, zmax, pmax, Temp, m_chi_in):
    g = integral_for_deltaf(zmax, A, m_chi_in, Temp, pmax, Sigma)/integral_for_deltaf(zmax, 1, m_chi_in, Temp, pmax, Sigma)
    return g


def recursion(Sigma, A, zmax, pmax, Temp, m_chi_in):
    # while True:
    g = g_for_delta_f(Sigma, A, zmax, pmax, Temp, m_chi_in)

    A_interp = interpolate2D_A(z_sols_in, p_sols_in, z_sols_out, p_sols_out, A_sols_in, A_sols_out)

    return g


def G_khikhibar_phiphi(s, mchi, mphi, y):
    """
    G = sigma*F for the process khi khibar -> phi phi.
    Calculated in Mathematica.
    """

    G = - y**4 * (
        np.sqrt(1 - (4 * mchi**2) / s)
        * (
            (2 * mphi**2 - s)
            * np.sqrt((-4 * mchi**2 + s) * (-4 * mphi**2 + s))
            * (-16*mchi**2 * mphi**2 + 3*mphi**4 + 2*mchi**2 * (8*mchi**2 + s))
            - 2
            * (-4 * mchi**2 * mphi**2 + mphi**4 + mchi**2 * s)
            * (
                -32 * mchi**4
                + 6 * mphi**4
                + 16 * mchi**2 * s
                + s**2
                - 4 * mphi**2 * (4 * mchi**2 + s)
            )
            * arccoth(
                (2*mphi**2 - s) / np.sqrt((s - 4*mchi**2) * (s - 4*mphi**2))
            )
        )
    ) / (
        4 * np.pi
        * (4 * mchi**2 - s)
        * (-2 * mphi**2 + s)
        * (-4 * mchi**2 * mphi**2 + mphi**4 + mchi**2 * s)
    )
    return G


def I_khikhibar_phiphi(pxy, p2, pz, mchi, mphi, y, Temp):
    """
    Calcuates the integrand for the process khi khibar -> phi phi.
    """

    sp = 2 * (
        mchi**2
        + np.sqrt(mchi**2 + p2**2) * np.sqrt(mchi**2 + pxy**2 + pz**2)
        + p2 * np.sqrt(pxy**2 + pz**2)
    )
    sm = 2 * (
        mchi**2
        + np.sqrt(mchi**2 + p2**2) * np.sqrt(mchi**2 + pxy**2 + pz**2)
        - p2 * np.sqrt(pxy**2 + pz**2)
    )

    if sm <= 4 * mphi**2:
        Gm = 0
    elif sm <= 4 * mchi**2:  # for numerical reasons
        Gm = 0
    else:
        Gm = G_khikhibar_phiphi(sm, mchi, mphi, y)
    if sp <= 4 * mphi**2:
        Gp = 0
    else:
        Gp = G_khikhibar_phiphi(sp, mchi, mphi, y)

    Integrand = (
        Temp / np.sqrt(pxy**2 + pz**2)
        * np.exp(
            (
                -np.sqrt(pxy**2 + pz**2 + mchi**2)
                - np.sqrt(p2**2 + mchi**2)
                + np.sqrt(pz**2 + mchi**2)
            ) / Temp
        )
        * pxy
    ) * (
        p2 / np.sqrt(mchi**2 + p2**2) * (Gp - Gm)
        + np.sqrt(pxy**2 + pz**2) / np.sqrt(mchi**2 + pxy**2 + pz**2) * (Gp + Gm)
    )

    return Integrand / (4 * (2*np.pi)**3)


def G_khikhi_khikhi(s, mchi, mphi, y):
    """
    G = sigma*F for the process khi khibar -> phi phi.
    Calculated in Mathematica.
    """

    G = (np.sqrt(-4*mchi**2 + s)/np.sqrt(s)*y**4*(4*mchi**2 - s - (2*(4*mchi**2 - s)*(16*mchi**4 + 2*mphi**4 + mphi**2*(-12*mchi**2 + s)))/
           (mphi**2*(-4*mchi**2 + mphi**2 + s)) + 4*(-4*mchi**2 + mphi**2)*np.log(mphi**2/(-4*mchi**2 + mphi**2 + s)) +
          (2*(mphi**4 + 4*mchi**2*s + mphi**2*(-4*mchi**2 + s))*np.log((-4*mchi**2 + mphi**2 + s)/mphi**2))/
           (-4*mchi**2 + 2*mphi**2 + s)))/(4.*np.pi*(1 - (4*mchi**2)/s)*s)
    return G


def G_khikhi_khikhi_formatted(s, mchi, mphi, y):
    """
    G = sigma*F for the process khi khibar -> phi phi.
    Calculated in Mathematica.
    """

    G = y**4 * (
        np.sqrt(-4 * mchi**2 + s) / np.sqrt(s)
        * (
            4 * mchi**2
            - s
            - (
                2
                * (4 * mchi**2 - s)
                * (16 * mchi**4 + 2 * mphi**4 + mphi**2 * (-12 * mchi**2 + s))
            )
            / (mphi**2 * (-4 * mchi**2 + mphi**2 + s))
            + 4
            * (-4 * mchi**2 + mphi**2)
            * np.log(mphi**2 / (-4 * mchi**2 + mphi**2 + s))
            + (
                2
                * (mphi**4 + 4 * mchi**2 * s + mphi**2 * (-4 * mchi**2 + s))
                * np.log((-4 * mchi**2 + mphi**2 + s) / mphi**2)
            )
            / (-4 * mchi**2 + 2 * mphi**2 + s)
        )
    ) / (4 * np.pi * (1 - (4 * mchi**2) / s) * s)
    return G


def I_khikhi_khikhi(pxy, p2, pz, mchi, mphi, y, Temp):
    """
    Calcuates the integrand for the process khi khi -> khi khi.
    """

    sp = 2 * (
        mchi**2
        + np.sqrt(mchi**2 + p2**2) * np.sqrt(mchi**2 + pxy**2 + pz**2)
        + p2 * np.sqrt(pxy**2 + pz**2)
    )
    sm = 2 * (
        mchi**2
        + np.sqrt(mchi**2 + p2**2) * np.sqrt(mchi**2 + pxy**2 + pz**2)
        - p2 * np.sqrt(pxy**2 + pz**2)
    )

    if sm <= 4 * mchi**2:
        Gm = 0
    else:
        Gm = G_khikhi_khikhi(sm, mchi, mphi, y)
    if sp <= 4 * mchi**2:
        Gp = 0
    else:
        Gp = G_khikhi_khikhi(sp, mchi, mphi, y)

    Integrand = (
        Temp / np.sqrt(pxy**2 + pz**2)
        * np.exp(
            (
                -np.sqrt(pxy**2 + pz**2 + mchi**2)
                - np.sqrt(p2**2 + mchi**2)
                + np.sqrt(pz**2 + mchi**2)
            ) / Temp
        )
        * pxy
    ) * (
        p2 / np.sqrt(mchi**2 + p2**2) * (Gp - Gm)
        + np.sqrt(pxy**2 + pz**2) / np.sqrt(mchi**2 + pxy**2 + pz**2) * (Gp + Gm)
    )

    return Integrand / (4 * (2*np.pi)**3)


def G_khikhibar_khikhibar(s, mchi, mphi, y):
    """
    G = sigma*F for the process khi khibar -> phi phi.
    Calculated in Mathematica.
    """
    G = (y**4*((2*(-4*mchi**2 + s)**3)/(mphi**2 - s)**2 - 
           (2*(4*mchi**2 - s)*(16*mchi**4 + 2*mphi**4 + mphi**2*(-12*mchi**2 + s)))/
            (mphi**2*(-4*mchi**2 + mphi**2 + s)) + 4*(-4*mchi**2 + mphi**2)*np.log(mphi**2/(-4*mchi**2 + mphi**2 + s)) + 
           (2*(-16*mchi**4 + s**2 + (4*mchi**2*(-4*mchi**2 + s) + mphi**2*(4*mchi**2 + s))*
                 np.log(mphi**2/(-4*mchi**2 + mphi**2 + s))))/(mphi**2 - s)))/(8.*np.pi) / np.sqrt((s - 4*mchi**2) *s)
    return G


def G_khikhibar_khikhibar_formatted(s, mchi, mphi, y):
    """
    G = sigma*F for the process khi khibar -> phi phi.
    Calculated in Mathematica.
    """
    G = y**4 * (
        (2 * (-4 * mchi**2 + s) ** 3) / (mphi**2 - s) ** 2
        - (
            2 * (4 * mchi**2 - s)
            * (16 * mchi**4 + 2 * mphi**4 + mphi**2 * (-12 * mchi**2 + s))
        ) / (mphi**2 * (-4 * mchi**2 + mphi**2 + s))
        + 4 * (-4 * mchi**2 + mphi**2) * np.log(mphi**2 / (-4 * mchi**2 + mphi**2 + s))
        + 2 * (
            -16 * mchi**4
            + s**2
            + (4 * mchi**2 * (-4 * mchi**2 + s) + mphi**2 * (4 * mchi**2 + s))
            * np.log(mphi**2 / (-4 * mchi**2 + mphi**2 + s))
        ) / (mphi**2 - s)
    ) / (8 * np.pi * np.sqrt((s - 4 * mchi**2) * s))
    return G


def G_khikhibar_khikhibar_reg(s, mchi, mphi, y, eps):
    G = ((y**4*((-4*mchi**2 + s)**3/(eps**2 + (mphi**2 - s)**2) + 
          (-2*(mchi**2 - s)*(4*mchi**2 - s)*(4*mchi**2 + s) + 4*eps*mchi**2*(4*mchi**2 - 3*s)*arccot(eps/mchi**2) + 
              4*eps*mchi**2*(4*mchi**2 - 3*s)*np.arctan((3*mchi**2 - s)/eps) + 
              (4*mchi**6 - 7*mchi**4*s + 4*mchi**2*(-eps + s)*(eps + s) - s*(eps**2 + s**2))*
               (np.log(eps**2 + mchi**4) - np.log(eps**2 + (-3*mchi**2 + s)**2)))/(2.*(eps**2 + (mchi**2 - s)**2)) + 
           ((eps**2 - (-4*mchi**2 + mphi**2)**2)*arccot(eps/mphi**2) + 
              (-eps**2 + (-4*mchi**2 + mphi**2)**2)*np.arctan((-4*mchi**2 + mphi**2 + s)/eps) +
              eps*(-4*mchi**2 + s + (-4*mchi**2 + mphi**2)*
                  (np.log(eps**2 + mphi**4) - np.log(eps**2 + (-4*mchi**2 + mphi**2 + s)**2))))/eps))/(4.*np.pi))/ np.sqrt((s - 4* mchi**2) *s)
    return G


def G_khikhibar_khikhibar_reg_formatted(s, mchi, mphi, y, eps):
    G = y**4 * (
        (-4 * mchi**2 + s) ** 3 / (eps**2 + (mphi**2 - s) ** 2)
        + (
            -2 * (mchi**2 - s) * (4 * mchi**2 - s) * (4 * mchi**2 + s)
            + 4 * eps * mchi**2 * (4 * mchi**2 - 3 * s) * arccot(eps / mchi**2)
            + 4 * eps * mchi**2 * (4 * mchi**2 - 3 * s) * np.arctan((3 * mchi**2 - s) / eps)
            + (
                4 * mchi**6
                - 7 * mchi**4 * s
                + 4 * mchi**2 * (-eps + s) * (eps + s)
                - s * (eps**2 + s**2)
            ) * (
                np.log(eps**2 + mchi**4)
                - np.log(eps**2 + (-3 * mchi**2 + s) ** 2)
            )
        ) / (2 * (eps**2 + (mchi**2 - s) ** 2))
        + (
            (eps**2 - (-4 * mchi**2 + mphi**2) ** 2) * arccot(eps / mphi**2)
            + (-(eps**2) + (-4 * mchi**2 + mphi**2) ** 2)
            * np.arctan((-4 * mchi**2 + mphi**2 + s) / eps)
            + eps * (
                -4 * mchi**2
                + s
                + (-4 * mchi**2 + mphi**2)
                * (
                    np.log(eps**2 + mphi**4)
                    - np.log(eps**2 + (-4 * mchi**2 + mphi**2 + s) ** 2)
                )
            )
        ) / eps
    ) / (4 * np.pi * np.sqrt((s - 4 * mchi**2) * s))
    return G


def I_khikhibar_khikhibar(pxy, p2, pz, mchi, mphi, y, Temp):
    """
    Calcuates the integrand for the process khi khibar -> khi khibar.
    """

    sp = 2 * (
        mchi**2
        + np.sqrt(mchi**2 + p2**2) * np.sqrt(mchi**2 + pxy**2 + pz**2)
        + p2 * np.sqrt(pxy**2 + pz**2)
    )
    sm = 2 * (
        mchi**2
        + np.sqrt(mchi**2 + p2**2) * np.sqrt(mchi**2 + pxy**2 + pz**2)
        - p2 * np.sqrt(pxy**2 + pz**2)
    )

    if mphi > 2*mchi:
        Gamma_chi = (y**2*(mphi**2 - 4*mchi**2)**(3/2))/(8*np.pi*mphi**2)
        eps = mphi * Gamma_chi

    if sm <= 4 * mchi**2:
        Gm = 0
    elif mphi > 2*mchi:
        Gm = G_khikhibar_khikhibar_reg(sm, mchi, mphi, y, eps)
    else:
        Gm = G_khikhibar_khikhibar(sm, mchi, mphi, y)

    if sp <= 4 * mchi**2:
        Gm = 0
    elif mphi > 2*mchi:
        Gp = G_khikhibar_khikhibar_reg(sp, mchi, mphi, y, eps)
    else:
        Gp = G_khikhibar_khikhibar(sp, mchi, mphi, y)

    # if mphi > 2*mchi:
    #     Gamma_chi = (y**2*(mphi**2 - 4*mchi**2)**(3/2))/(8*np.pi*mphi**2)
    #     eps = mphi * Gamma_chi
    #     Gm = G_khikhibar_khikhibar_reg(sm, mchi, mphi, y, eps)
    #     Gp = G_khikhibar_khikhibar_reg(sp, mchi, mphi, y, eps)
    # else:
    #     Gm = G_khikhibar_khikhibar(sm, mchi, mphi, y)
    #     Gp = G_khikhibar_khikhibar(sp, mchi, mphi, y)
    # if sm <= 4 * mchi**2:
    #     print("is ok")
    #     Gm = 0
    # if sp <= 4 * mchi**2:
    #     print("is ok")
    #     Gp = 0

    Integrand = (
        Temp / np.sqrt(pxy**2 + pz**2)
        * np.exp(
                (- np.sqrt(pxy**2 + pz**2 + mchi**2)
                 - np.sqrt(p2**2 + mchi**2)
                 + np.sqrt(pz**2 + mchi**2)
                )/Temp
            )
        * pxy
    ) * (
        p2 / np.sqrt(mchi**2 + p2**2) * (Gp - Gm)
        + np.sqrt(pxy**2 + pz**2) / np.sqrt(mchi**2 + pxy**2 + pz**2) * (Gp + Gm)
    )

    return Integrand / (4 * (2*np.pi)**3)


def G_khiphi_khiphi(s, mchi, mphi, y):
    G = ((y**4*(((-4*mchi**2 + mphi**2)**2*(mchi**2 - s)**2)/(mchi**2 + 2*mphi**2 - s) - 
          ((-4*mchi**2 + mphi**2)**2*(mchi**2 - s)**2*s)/((-mchi**2 + mphi**2)**2 - mchi**2*s) + 
          ((mchi**2 - s)*(mphi**4 + (mchi**2 - s)**2 - 2*mphi**2*(mchi**2 + s))**2)/(2.*s**2) + 
           ((mphi**4 + (mchi**2 - s)**2 - 2*mphi**2*(mchi**2 + s))*
              (mphi**4 - 2*mphi**2*(3*mchi**2 + s) + (3*mchi**2 + s)*(mchi**2 + 3*s)))/s + 
          (mchi**2 - s)*(15*mchi**4 - 16*mchi**2*mphi**2 - 2*mphi**4 + 18*mchi**2*s - s**2)*
           np.log(((mchi**2 + 2*mphi**2 - s)*s)/((-mchi**2 + mphi**2)**2 - mchi**2*s))))
            /(8.*np.pi*(mchi**2 - s)**2*np.sqrt(mphi**4 + (mchi**2 - s)**2 - 2*mphi**2*(mchi**2 + s))))
    return G


def G_khiphi_khiphi_formatted(s, mchi, mphi, y):
    G = y**4 * (
        (-4 * mchi**2 + mphi**2) ** 2 * (mchi**2 - s) ** 2
        / (mchi**2 + 2 * mphi**2 - s)
        - (-4 * mchi**2 + mphi**2) ** 2 * (mchi**2 - s) ** 2 * s
        / ((-(mchi**2) + mphi**2) ** 2 - mchi**2 * s)
        + (
            (mchi**2 - s)
            * (mphi**4 + (mchi**2 - s) ** 2 - 2 * mphi**2 * (mchi**2 + s)) ** 2
        ) / (2 * s**2)
        + (
            (mphi**4 + (mchi**2 - s) ** 2 - 2 * mphi**2 * (mchi**2 + s))
            * (
                mphi**4
                - 2 * mphi**2 * (3 * mchi**2 + s)
                + (3 * mchi**2 + s) * (mchi**2 + 3 * s)
            )
        ) / s
        + (mchi**2 - s) * (
            15 * mchi**4
            - 16 * mchi**2 * mphi**2
            - 2 * mphi**4
            + 18 * mchi**2 * s
            - s**2
        )
        * np.log(
            ((mchi**2 + 2 * mphi**2 - s) * s)
            / ((- mchi**2 + mphi**2) ** 2 - mchi**2 * s)
        )
    ) / (
        8 * np.pi
        * (mchi**2 - s) ** 2
        * np.sqrt(mphi**4 + (mchi**2 - s) ** 2 - 2 * mphi**2 * (mchi**2 + s))
    )
    return G


def G_khiphi_khiphi_reg(s, mchi, mphi, y, eps):
    G = ((y**4*(((mchi**2 - s)*(mphi**4 + (mchi**2 - s)**2 - 2*mphi**2*(mchi**2 + s))**2)/s**2 + 
           (2*(mphi**4 + (mchi**2 - s)**2 - 2*mphi**2*(mchi**2 + s))*
              (-2*mchi**4 + 14*mchi**2*s + 3*s*(-2*mphi**2 + s)))/s + 
           (2*(15*mchi**8 + 4*eps**2*mphi**4 + 4*eps**2*mchi**2*s - 30*mchi**6*s - 2*eps**2*s**2 - 
                2*mchi**2*mphi**2*(13*eps**2 + 3*mchi**4 - 6*mchi**2*s + 3*s**2) + mchi**4*(43*eps**2 + 15*s**2))*
              np.arctan((-mchi**2 - 2*mphi**2 + s)/eps))/eps + 
           (2*(15*mchi**8 + 4*eps**2*mphi**4 + 4*eps**2*mchi**2*s - 30*mchi**6*s - 2*eps**2*s**2 - 
                2*mchi**2*mphi**2*(13*eps**2 + 3*mchi**4 - 6*mchi**2*s + 3*s**2) + mchi**4*(43*eps**2 + 15*s**2))*
              np.arctan((mchi**4 - 2*mchi**2*mphi**2 + mphi**4 - mchi**2*s)/(eps*s)))/eps + 
           (9*mchi**6 + 4*mphi**4*(mchi**2 - s) - eps**2*s + 13*mchi**4*s + s**3 + 
              4*mphi**2*(eps**2 - 4*mchi**4 + 3*mchi**2*s + s**2) - mchi**2*(19*eps**2 + 23*s**2))*
            np.log(eps**2 + mchi**4 + 4*mphi**4 + 4*mphi**2*(mchi**2 - s) - 2*mchi**2*s + s**2) - 
           (9*mchi**6 + 4*mphi**4*(mchi**2 - s) - eps**2*s + 13*mchi**4*s + s**3 + 
              4*mphi**2*(eps**2 - 4*mchi**4 + 3*mchi**2*s + s**2) - mchi**2*(19*eps**2 + 23*s**2))*
           np.log((mchi**8 - 4*mchi**2*mphi**6 + mphi**8 - 2*mchi**6*s + eps**2*s**2 + mchi**4*s**2 + 
                mphi**4*(6*mchi**4 - 2*mchi**2*s) - 4*mphi**2*(mchi**6 - mchi**4*s))/s**2)))/
       (eps**2 + mchi**4 - 2*mchi**2*s + s**2)) / (16*np.pi) / np.sqrt(mphi**4 + (mchi**2 - s)**2 - 2 *mphi**2 *(mchi**2 + s))
    return G


def G_khiphi_khiphi_reg_formatted(s, mchi, mphi, y, eps):
    G = y**4 * (
        (
            (mchi**2 - s)
            * (mphi**4 + (mchi**2 - s) ** 2 - 2 * mphi**2 * (mchi**2 + s)) ** 2
        ) / s**2
        + (
            2
            * (mphi**4 + (mchi**2 - s) ** 2 - 2 * mphi**2 * (mchi**2 + s))
            * (-2 * mchi**4 + 14 * mchi**2 * s + 3 * s * (-2 * mphi**2 + s))
        ) / s
        + (
            2 * (
                15 * mchi**8
                + 4 * eps**2 * mphi**4
                + 4 * eps**2 * mchi**2 * s
                - 30 * mchi**6 * s
                - 2 * eps**2 * s**2
                - 2
                * mchi**2
                * mphi**2
                * (13 * eps**2 + 3 * mchi**4 - 6 * mchi**2 * s + 3 * s**2)
                + mchi**4 * (43 * eps**2 + 15 * s**2)
            )
            * np.arctan((-(mchi**2) - 2 * mphi**2 + s) / eps)
        ) / eps
        + (
            2 * (
                15 * mchi**8
                + 4 * eps**2 * mphi**4
                + 4 * eps**2 * mchi**2 * s
                - 30 * mchi**6 * s
                - 2 * eps**2 * s**2
                - 2
                * mchi**2
                * mphi**2
                * (13 * eps**2 + 3 * mchi**4 - 6 * mchi**2 * s + 3 * s**2)
                + mchi**4 * (43 * eps**2 + 15 * s**2)
            )
            * np.arctan(
                (mchi**4 - 2 * mchi**2 * mphi**2 + mphi**4 - mchi**2 * s)
                / (eps * s)
            )
        ) / eps
        + (
            9 * mchi**6
            + 4 * mphi**4 * (mchi**2 - s)
            - eps**2 * s
            + 13 * mchi**4 * s
            + s**3
            + 4 * mphi**2 * (eps**2 - 4 * mchi**4 + 3 * mchi**2 * s + s**2)
            - mchi**2 * (19 * eps**2 + 23 * s**2)
        ) * np.log(
            eps**2
            + mchi**4
            + 4 * mphi**4
            + 4 * mphi**2 * (mchi**2 - s)
            - 2 * mchi**2 * s
            + s**2
        )
        - (
            9 * mchi**6
            + 4 * mphi**4 * (mchi**2 - s)
            - eps**2 * s
            + 13 * mchi**4 * s
            + s**3
            + 4 * mphi**2 * (eps**2 - 4 * mchi**4 + 3 * mchi**2 * s + s**2)
            - mchi**2 * (19 * eps**2 + 23 * s**2)
        ) * np.log(
            (
                mchi**8
                - 4 * mchi**2 * mphi**6
                + mphi**8
                - 2 * mchi**6 * s
                + eps**2 * s**2
                + mchi**4 * s**2
                + mphi**4 * (6 * mchi**4 - 2 * mchi**2 * s)
                - 4 * mphi**2 * (mchi**6 - mchi**4 * s)
            ) / s**2
        )
    ) / (
        16 * np.pi
        * (eps**2 + mchi**4 - 2 * mchi**2 * s + s**2)
        * np.sqrt(mphi**4 + (mchi**2 - s) ** 2 - 2 * mphi**2 * (mchi**2 + s))
    )

    return G


def I_khiphi_khiphi(pxy, p2, pz, mchi, mphi, y, Temp):
    sp = (
        mchi**2
        + mphi**2
        + 2 * np.sqrt(mphi**2 + p2**2) * np.sqrt(mchi**2 + pxy**2 + pz**2)
        + 2 * p2 * np.sqrt(pxy**2 + pz**2)
    )
    sm = (
        mchi**2
        + mphi**2
        + 2 * np.sqrt(mphi**2 + p2**2) * np.sqrt(mchi**2 + pxy**2 + pz**2)
        - 2 * p2 * np.sqrt(pxy**2 + pz**2)
    )

    if mphi > 2*mchi:
        Gamma_chi = (y**2*(mphi**2 - 4*mchi**2)**(3/2))/(8*np.pi*mphi**2)

    if sm <= (mchi + mphi)**2:
        Gm = 0
    elif np.sqrt(mphi**4 + (mchi**2 - sm)**2 - 2*mphi**2 * (mchi**2 + sm)) == 0:
        Gm = 0  # for numerics
    elif mphi > 2*mchi:
        p0_m = (mchi**2 - mphi**2) / np.sqrt(sm)
        eps_m = p0_m * Gamma_chi
        Gm = G_khiphi_khiphi_reg(sm, mchi, mphi, y, eps_m)
    else:
        Gm = G_khiphi_khiphi(sm, mchi, mphi, y)

    if sp <= (mchi + mphi)**2:
        Gp = 0
    elif mphi > 2*mchi:
        p0_p = (mchi**2 - mphi**2) / np.sqrt(sp)
        eps_p = p0_p * Gamma_chi
        Gp = G_khiphi_khiphi_reg(sp, mchi, mphi, y, eps_p)
    else:
        Gp = G_khiphi_khiphi(sp, mchi, mphi, y)

    Integrand = (
        Temp / np.sqrt(pxy**2 + pz**2)
        * np.exp(
            (
                -np.sqrt(pxy**2 + pz**2 + mchi**2)
                - np.sqrt(p2**2 + mphi**2)
                + np.sqrt(pz**2 + mchi**2)
            ) / Temp
        )
        * pxy
    ) * (
        p2 / np.sqrt(mphi**2 + p2**2) * (Gp - Gm)
        + np.sqrt(pxy**2 + pz**2) / np.sqrt(mchi**2 + pxy**2 + pz**2) * (Gp + Gm)
    )

    return Integrand / (4 * (2*np.pi)**3)


def interpolate_I(z, p, Int):
    """
    Interpolates a function in (z, p_z) space.
    """
    I_func = RegularGridInterpolator((z, p), Int, method="slinear",
                                     bounds_error=False, fill_value=None)
    return I_func


def integrate_2D(Int, zmax, pz_max, m_chi_in, mphi, y, Tin, Tout, T0, pxy_max, p2_max):
    Nz = 11
    Np = 11
    z = np.linspace(-zmax, zmax, Nz)
    pz = np.linspace(-pz_max, pz_max, Np)
    res = np.zeros((Nz, Np))

    pxylim = (0, pxy_max)
    p2lim = (0, p2_max)

    for i, z_i in enumerate(z):
        print(z_i)
        Temp = Temperature(z_i, Tin, Tout, T0)
        m_chi = mass_chi(z_i, m_chi_in, T0)
        for j, pz_j in enumerate(pz):
            # pz has mirror symmetry around 0
            if j > len(pz)/2:
                continue
            res[i, j] = dblquad(Int,
                                p2lim[0], p2lim[1],
                                pxylim[0], pxylim[1],
                                args=(pz_j, m_chi, mphi, y, Temp))[0]
            if j < len(pz)/2:
                res[i, -j-1] = res[i, j]
            # print(j, time.time()-t1)

    return res, z, pz


def integrate_2D_point(Int, z_point, pz_point, m_chi_in, mphi, y, Temp, pxy_max, p2_max):

    pxylim = (0, pxy_max)
    p2lim = (0, p2_max)

    m_chi = mass_chi(z_point, m_chi_in, Temp)

    res = dblquad(
        Int,
        p2lim[0], p2lim[1],
        pxylim[0], pxylim[1],
        args=(pz_point, m_chi, mphi, y, Temp),
    )[0]
    # print(j, time.time()-t1)

    return res


def integrate_3D(Int, zmax, pz_max, m_chi_in, mphi, y, Temp, pxy_max, p2_max):
    Nz = 9
    Np = 11
    z = np.linspace(-zmax, zmax, Nz)
    pz = np.linspace(-pz_max, pz_max, Np)
    res = np.zeros((Nz, Np))

    pxylim = (0, pxy_max)
    p2lim = (0, p2_max)
    xlim = (-1, 1)

    for i, z_i in enumerate(z):
        m_chi = mass_chi(z_i, m_chi_in, Temp)
        for j, pz_j in enumerate(pz):
            # t1 = time.time()
            res[i, j] = tplquad(Int,
                                xlim[0], xlim[1],
                                p2lim[0], p2lim[1],
                                pxylim[0], pxylim[1],
                                args=(pz_j, m_chi, mphi, y, Temp))[0]
            # print(j, time.time()-t1)

    return res, z, pz


def interpolate_A_in(A_end, p_list):
    A_interp = interp1d(p_list, A_end,
                        kind='slinear', fill_value='extrapolate')
    return A_interp


def interpolate_f(f, pz, pxy):
    f_interp = RegularGridInterpolator((pz, pxy), f,
                        method='cubic', bounds_error=False, fill_value=None)
    return f_interp


def f_chi(pz, pxy, m_chi, Temp, A_interp):
    return A_interp(pz) * np.exp(-np.sqrt(pz**2 + pxy**2 + m_chi**2)/Temp) * pxy


def f_chi_noint(pz, pxy, m_chi, Temp, A_end):
    return A_end * np.exp(-np.sqrt(pz**2 + pxy**2 + m_chi**2)/Temp) * pxy


def fchi_onemore(pz, pxy, f_interp):
    return f_interp((pz, pxy))


def number_density(f, A_interp, g, m_chi, Temp):
    # pxy_l = np.linspace(0,40*Temp, 1000)

    # pz_mesh, pxy_mesh = np.meshgrid(pz_l, pxy_l)
    # A_mesh, pxy_mesh = np.meshgrid(A_end, pxy_l)

    # fchi = f_chi_noint(pz_mesh, pxy_mesh, m_chi, Temp, A_mesh)
    # print(np.shape(fchi))
    # f_i = interpolate_f(fchi, pxy_l, pz_l)
    # pxylim = (0, Temp*200)
    # pzlim = (0, Temp*200)  # multiplying by 2 later to get the negative pz
    # plt.plot(np.linspace(0,40*Temp,2000), f_i((1,np.linspace(0,40*Temp,2000))))
    # plt.show()
    plt.plot(np.linspace(0,40*Temp,2000), A_interp(np.linspace(0,40*Temp,2000)))
    plt.show()
    plt.plot(np.linspace(0,40*Temp,2000),f_chi(np.linspace(0,40*Temp,2000), 1, m_chi, Temp, A_interp))
    plt.show()
    n = 2 * g / (2*np.pi)**2 * dblquad(
        f,
        pzlim[0], pzlim[1],
        pxylim[0], pxylim[1],
        args=(m_chi, Temp, A_interp)
        )[0]
    # n = 2 * g / (2*np.pi)**2 * dblquad(
    #     fchi_onemore,
    #     pxylim[0], pxylim[1],
    #     pzlim[0], pzlim[1],
    #     args=(f_i)
    #     )[0]
    return n


def DM_abundance(n, m_chi, Temp):
    T0 = 2.35 * 10**-13
    g_star = 100
    g_star_0 = 3.9
    pc = 1.054 * 10**(-5)
    n0 = n * g_star_0 * T0**3 / (g_star * Temp**3)
    a = m_chi * n0 * (5.06*10**13)**3 / pc
    return a


def interpolate_dm(Temp, m_chi, dm):
    Interp = RegularGridInterpolator((Temp, m_chi), dm, method="slinear", bounds_error=False, fill_value=None)
    return Interp


def velocity_dependence(Temp, m_chi_in, m_phi, v_w_list, g, y, zmax, pmax):
    pxy_max = 80*Temp
    p2_max = 80*Temp
    z_inf = zmax

    z_sols_in, p_sols_in, z_sols_out, p_sols_out, lam, lam_out = lambda_sols(zmax, pmax, m_chi_in, Temp, z_inf)
    print(z_sols_out)

    # t1 = time.time()
    # res_khikhibar_khikhibar, z, pz = integrate_2D(I_khikhibar_khikhibar, zmax, pmax, m_chi_in, m_phi, y, Temp, pxy_max, p2_max)
    # print(time.time()-t1)
    # plt.imshow(res_khikhibar_khikhibar)
    # plt.show()

    # t1 = time.time()
    # res_khiphi_khiphi, z, pz = integrate_2D(I_khiphi_khiphi, zmax, pmax, m_chi_in, m_phi, y, Temp, pxy_max, p2_max)
    # print(time.time()-t1)
    # plt.imshow(res_khiphi_khiphi)
    # plt.show()

    # t1 = time.time()
    # res_khikhi_khikhi, z, pz = integrate_2D(I_khikhi_khikhi, zmax, pmax, m_chi_in, m_phi, y, Temp, pxy_max, p2_max)
    # print(time.time()-t1)
    # plt.imshow(res_khikhi_khikhi)
    # plt.show()

    t1 = time.time()
    res_khikhibar_phiphi, z, pz = integrate_2D(I_khikhibar_phiphi, zmax, pmax, m_chi_in, m_phi, y, Temp, pxy_max, p2_max)
    print(time.time()-t1)
    plt.imshow(res_khikhibar_phiphi)
    plt.colorbar()
    plt.show()

    res_tot = res_khikhibar_phiphi #+ res_khiphi_khiphi + res_khikhi_khikhi + res_khikhibar_khikhibar

    I_f = interpolate_I(z, pz, res_tot)

    z = np.linspace(-zmax, zmax, 101)
    pz = np.linspace(-pmax, pmax, 101)

    pz_mesh, z_mesh = np.meshgrid(pz, z)

    print(I_f((-zmax, -pmax)))

    plt.imshow(I_f((z_mesh, pz_mesh)))
    plt.show()

    r_a_list = np.zeros(len(v_w_list))

    for index, v_w in enumerate(v_w_list):
        A_sols_in, A_sols_out = solve_A(z_sols_in, p_sols_in, z_sols_out, p_sols_out, I_f, lam, lam_out, zmax, m_chi_in, Temp, v_w, g)

        # plot_A(A_sols_in, A_sols_out, z_sols_in, z_sols_out, p_sols_in, p_sols_out, True)

        z_all = np.vstack((z_sols_in, z_sols_out))
        p_all = np.vstack((p_sols_in, p_sols_out))
        A_all = np.vstack((A_sols_in, A_sols_out))

        Amax = np.amax([A_sols_in.max(), A_sols_out.max()])

        # # f = interp2d(z_all.flat, p_all.flat, A_all.flat, kind="linear", bounds_error=False)
        # f = CloughTocher2DInterpolator(list(zip((z_all*10**3).flat, (p_all*10**-3).flat)), A_all.flat)

        # dlon, dlat = 1.2, .2
        # # xlon = np.linspace(min(lon.flat), max(lon.flat), 20)
        # # xlat = np.linspace(min(lat.flat), max(lat.flat), 20)

        # xlon = np.linspace(-0.5, 0.5, 200)
        # xlat = np.linspace(-80, 80, 200)

        # # the next few lines are because there seems to be a bug in interp2d
        # #  instead one would just want to use   r = interp2d(X.flat, Y.flat) (where X,Y are as below)
        # #  but for the version of scipy I'm using ('0.13.3'), this throws an exception.
        # r = np.zeros((len(xlon), len(xlat)))
        # for i, rlat in enumerate(xlat):
        #     # print(i)
        #     for j, rlon in enumerate(xlon):
        #         r[j,i] = f(rlon, rlat)

        # # X, Y = np.meshgrid(xlon, xlat)
        # # r = f(X.flat, Y.flat)
        # # print(-1)
        # im=plt.imshow(r,
        #            extent=[-0.5, 0.5, -80, 80],aspect=6*10**-3,
        #            vmin=1, vmax=Amax)
        # cbar = plt.colorbar(im)
        # # plt.scatter(lon.flat, lat.flat, color='k')
        # plt.show()

        pz_endlist = p_sols_out[:, 0]
        A_endlist = A_sols_out[:, 0]
        A_interp = interpolate_A_in(A_endlist, -pz_endlist)

        n_chi = number_density(f_chi, A_interp, g, m_chi_in, Temp)
        print(n_chi)
        n_chi_and_chibar = n_chi*2

        dm = DM_abundance(n_chi_and_chibar, m_chi_in, Temp)
        print(dm)

        r_a_list[index] = dm

    print(r_a_list)
    print(v_w_list)

    plt.plot(v_w_list, r_a_list)
    # plt.ylabel("$\Omega_{DM} h^2$")
    plt.xlabel("$v_w$")
    plt.yscale("log")
    plt.savefig("dm_abundance_v.pdf")
    plt.show()

    return r_a_list


def plot_A(A_sols_in, A_sols_out, z_sols_in, z_sols_out, p_sols_in, p_sols_out, plot_trajectories=False):
    Amax = np.amax([A_sols_in.max(), A_sols_out.max()])

    for i in range(len(z_sols_in)):
        # plt.scatter(z_sols_in[i], p_sols_in[i],s=20*10, c=cm.viridis(np.abs(A_sols_in[i]/Amax)))
        plt.scatter(z_sols_in[i], p_sols_in[i], s=20*14, c=cm.viridis(np.abs((np.log10(A_sols_in[i])-1)/(np.log10(Amax)-1))))

    for i in range(len(z_sols_out)):
        plt.scatter(z_sols_out[len(z_sols_out)-1-i], p_sols_out[len(z_sols_out)-1-i], s=20*14, c=cm.viridis(np.abs((np.log10(A_sols_out[len(z_sols_out)-1-i])-1)/(np.log10(Amax)-1))))

    cb = plt.colorbar()
    ticks = cb.get_ticks()
    cb.ax.set_yticklabels(np.round(ticks*(Amax-1)+1, 4))
    cl = cb.set_label("A", fontsize=14)
    # cl.set_rotation(0)
    plt.xlabel("$z$", fontsize=14)
    yl = plt.ylabel("$p_z$", fontsize=14, labelpad=-20)
    yl.set_rotation(0)
    plt.clim(1, np.log10(Amax))
    # plt.xlim(-zmax, zmax)
    # plt.ylim(-pmax, pmax)

    # add particle trajectories
    if plot_trajectories:
        ln = 20
        plt.plot(z_sols_in[ln], p_sols_in[ln], c="black")
        ln = 36
        plt.plot(z_sols_in[ln], p_sols_in[ln], c="black")
        ln = 60
        plt.plot(z_sols_in[ln], p_sols_in[ln], c="black")
        ln = 75
        plt.plot(z_sols_in[ln], p_sols_in[ln], c="black")

        ln = 20
        plt.plot(z_sols_out[ln], p_sols_out[ln], c="black")
        ln = 36
        plt.plot(z_sols_out[ln], p_sols_out[ln], c="black")

    plt.savefig("A_in_curves_y{}.png".format(y))
    plt.savefig("A_in_curves_y{}.pdf".format(y))
    plt.show()


def dm_abundance(Tin, Tout, T0, m_chi_in, m_phi, v_w, g, y, zmax, pmax):
    pxy_max = 50*T0
    p2_max = 50*T0
    z_inf = zmax

    z_sols_in, p_sols_in, z_sols_out, p_sols_out, lam, lam_out = lambda_sols(zmax, pmax, m_chi_in, T0, z_inf, plot=False)
    # print(z_sols_out)

    # t1 = time.time()
    # res_khikhibar_khikhibar, z, pz = integrate_2D(I_khikhibar_khikhibar, zmax, pmax, m_chi_in, m_phi, y, Temp, pxy_max, p2_max)
    # print(time.time()-t1)
    # plt.imshow(res_khikhibar_khikhibar)
    # plt.show()

    # t1 = time.time()
    # res_khiphi_khiphi, z, pz = integrate_2D(I_khiphi_khiphi, zmax, pmax, m_chi_in, m_phi, y, Temp, pxy_max, p2_max)
    # print(time.time()-t1)
    # plt.imshow(res_khiphi_khiphi)
    # plt.show()

    # t1 = time.time()
    # res_khikhi_khikhi, z, pz = integrate_2D(I_khikhi_khikhi, zmax, pmax, m_chi_in, m_phi, y, Temp, pxy_max, p2_max)
    # print(time.time()-t1)
    # plt.imshow(res_khikhi_khikhi)
    # plt.show()

    t1 = time.time()
    res_khikhibar_phiphi, z, pz = integrate_2D(I_khikhibar_phiphi, zmax, pmax, m_chi_in, m_phi, y, Tin, Tout, T0, pxy_max, p2_max)
    print(time.time()-t1)
    # plt.imshow(res_khikhibar_phiphi)
    # plt.show()
    # res_khikhibar_phiphi[:,:] = 0
    # res_tot = res_khikhibar_phiphi + res_khiphi_khiphi + res_khikhi_khikhi + res_khikhibar_khikhibar

    # I_f = interpolate_I(z, pz, res_tot)
    I_f = interpolate_I(z, pz, res_khikhibar_phiphi)

    z = np.linspace(-zmax, zmax, 101)
    pz = np.linspace(-pmax, pmax, 101)

    pz_mesh, z_mesh = np.meshgrid(pz, z)

    # print(I_f((-zmax, -pmax)))

    # plt.imshow(I_f((z_mesh, pz_mesh)))
    # plt.show()

    A_sols_in, A_sols_out = solve_A(z_sols_in, p_sols_in, z_sols_out, p_sols_out, I_f, lam, lam_out, zmax, m_chi_in, Tin, Tout, T0, v_w, g)

    # plot_A(A_sols_in, A_sols_out, z_sols_in, z_sols_out, p_sols_in, p_sols_out, False)

    # pz_inonly = p_sols_in[:len(p_sols_out), -1, ]
    # A_inonly = A_sols_in[:len(p_sols_out), -1]

    pz_endlist = p_sols_out[:, 0]
    A_endlist = A_sols_out[:, 0]

    # pz_inall = np.append(pz_endlist, pz_inonly[::-1])
    # A_inall = np.append(A_endlist, A_inonly[::-1])

    # np.savetxt("dump,txt", np.stack((pz_inall, A_inall), axis=0).T)
    # plt.plot(pz_inall, A_inall)
    # plt.show()

    A_interp = interpolate_A_in(A_endlist, -pz_endlist)

    plt.plot(-pz_endlist, A_endlist)
    plt.show()

    n_chi = number_density(f_chi, A_endlist, -pz_endlist, g, m_chi_in, Tin)
    print(n_chi)

    n_chi_and_chibar = n_chi*2

    dm = DM_abundance(n_chi_and_chibar, m_chi_in, Tin)
    print("dm", dm)

    return dm


def dm_T_m_for_v(Temp_range, m_chi_range_div_Temp, v_w, g, y):
    dm = np.empty((len(Temp_range), len(m_chi_range_div_Temp)))
    for i, Temp in enumerate(Temp_range):
        for j, m_chi_in_div_Temp in enumerate(m_chi_range_div_Temp):
            m_chi_in = m_chi_in_div_Temp * Temp
            m_phi = Temp
            zmax = 0.5/Temp
            pmax = 80*Temp
            dm[i, j] = dm_abundance(Temp, Temp, Temp, m_chi_in, m_phi, v_w, g, y, zmax, pmax)
            print("T", Temp, "mass", m_chi_in, "dm abundance", dm[i, j])
    print(dm)
    np.savetxt("dm_v{}.txt".format(v_w), dm)
    plt.imshow(dm)
    plt.colorbar()
    plt.show()
    return dm


def DM_bubble_droplet_comparison(m_chi_in, Temp_scale, v_wall, alpha_n, g, y, T_crit_frac=None, frac_d=0.5):
    Tin, Tout, T0, T_crit, v_p, Td = find_T_vp_from_bubble(v_wall, alpha_n, Temp_scale)
    print(Tin, Tout, T0, T_crit, Td, v_p)
    zmax = 0.6 / T0
    pmax = 80 * T0
    m_phi = T0
    if T_crit_frac is None:
        Tout_d = Td
    else:
        Tout_d = T_crit*T_crit_frac
    print("Tout droplet", Tout_d)
    DM_bub = dm_abundance(Tin, Tout, T0, m_chi_in, m_phi, v_p, g, y, zmax, pmax)
    DM_drop = dm_abundance(T0, Tout_d, T0, m_chi_in, m_phi, v_p, g, y, zmax, pmax)
    # DM_bub = dm_abundance(Tin, Tout, T0, m_chi_in, m_phi, v_p, g, y, zmax, pmax)
    print("Tin", Tin, "Tout", Tout, "Tnuc", T0, "Tcrit", T_crit, "Td (pttools)", Td)
    print("v plasma", v_p)
    print("dm from bubbles", DM_bub)
    print("dm from droplets", DM_drop)
    DM_total = frac_d * DM_drop + (1-frac_d) * DM_bub
    print("dm total", DM_total)
    print("dmD/dmB", DM_drop/DM_bub)
    return DM_total, DM_bub, DM_drop


def dm_T_m_for_v_bd(Temp_range, m_chi_range_div_Temp, alpha_n, v_w, g, y, Tcrit_frac=None):
    DM_total = np.empty((len(Temp_range), len(m_chi_range_div_Temp)))
    DM_bub = np.empty_like(DM_total)
    DM_drop = np.empty_like(DM_total)
    for i, Temp in enumerate(Temp_range):
        for j, m_chi_in_div_Temp in enumerate(m_chi_range_div_Temp):
            m_chi_in = m_chi_in_div_Temp * Temp
            print("\nT", Temp, "mchi", m_chi_in)
            DM_total[i, j], DM_bub[i, j], DM_drop[i, j] = DM_bubble_droplet_comparison(m_chi_in, Temp, v_wall, alpha_n, g, y, Tcrit_frac)
            print("T", Temp, "mass", m_chi_in, "dm abundance", DM_total[i, j])
    print(DM_total)
    np.savetxt("dm_v{}.txt".format(v_w), DM_total)
    # plt.imshow(DM_total)
    # plt.colorbar()
    # plt.show()
    return DM_total, DM_bub, DM_drop


def DM_bubble_droplet_comparison_diffTd(m_chi_in, Temp_scale, v_wall, alpha_n, g, y):
    Tin, Tout, T0, T_crit, v_p, Td = find_T_vp_from_bubble(v_wall, alpha_n, Temp_scale)
    print(Tin, Tout, T0, T_crit, v_p)
    zmax = 0.5 / Tin
    pmax = 80 * Tin
    m_phi = T0
    DM_bub = dm_abundance(Tin, Tout, T0, m_chi_in, m_phi, v_p, g, y, zmax, pmax)
    Tout_drop_list = np.linspace(Tout, Td, 10)
    DM_drop_l = np.empty_like(Tout_drop_list)
    for i, Tout_drop in enumerate(Tout_drop_list):
        DM_drop_l[i] = dm_abundance(Tin, Tout_drop, T0, m_chi_in, m_phi, v_p, g, y, zmax, pmax)
    print("Tin", Tin, "Tout", Tout, "Tnuc", T0, "Tcrit", T_crit)
    print("v plasma", v_p)
    print("dm from bubbles", DM_bub)
    print("Tout_drop", Tout_drop_list)
    print("dm from droplets", DM_drop_l)
    return DM_bub, DM_drop_l, Tout_drop_list


model = BagModel(a_s=11.65, a_b=11.582548)
Temp_scale = np.logspace(1, 6, num=6)#[::-1]

v_wall = 0.1

# alpha_n = 0.3
alpha_n_min = alpha_min(v_wall, model)
alpha_n_max = alpha_max(v_wall, model)

alpha_ns = [alpha_n_max]
print(alpha_n_min, alpha_n_max, "\n")

g = 2
y = 2
# m_chi_range_div_Temp = (np.arange(33, 49))#[::-1]
# dm = dm_T_m_for_v(Temp_scale, m_chi_range_div_Temp, v_w, g, y)
# exit()


# Temp_scale = np.logspace(2, 6, num=6)

# v_wall = 0.24
# g = 2
# y = 2
# m_chi_range_div_Temp = np.arange(1, 10)/10000000
Tcrit_frac = None

# DM_total, DM_bub, DM_drop = DM_bubble_droplet_comparison(44*Temp_scale[-1], Temp_scale[-1], v_wall, alpha_ns[0], g, y, Tcrit_frac)

# DM_total, DM_bub, DM_drop = DM_bubble_droplet_comparison(45*Temp_scale[-1], Temp_scale[-1], v_wall, alpha_ns[0], g, y, Tcrit_frac)
# DM_total, DM_bub, DM_drop = DM_bubble_droplet_comparison(46*Temp_scale[-1], Temp_scale[-1], v_wall, alpha_ns[0], g, y, Tcrit_frac)
# DM_total, DM_bub, DM_drop = DM_bubble_droplet_comparison(47*Temp_scale[-1], Temp_scale[-1], v_wall, alpha_ns[0], g, y, Tcrit_frac)


for alpha_n in alpha_ns:
    mchi_range_begin = 25
    mchi_range_end = 65

    while True:
        print("\nmchi range begin", mchi_range_begin)
        DM_total, DM_bub, DM_drop = DM_bubble_droplet_comparison(mchi_range_begin*Temp_scale[0], Temp_scale[0], v_wall, alpha_n, g, y, Tcrit_frac)
        if DM_total >= 0.12 and DM_total <= 0.3:
            break
        elif DM_total > 100:
            mchi_range_begin = mchi_range_begin + 5 * int(np.log10(DM_total*10)/3)
        elif DM_total > 0.5:
            mchi_range_begin += 4
        elif DM_total < 10**-5:
            mchi_range_begin = mchi_range_begin + 5 * np.around(np.log10(DM_total)/2)
        else:
            mchi_range_begin -= 1

    while True:
        print("\nmchi range end", mchi_range_end)
        DM_total, DM_bub, DM_drop = DM_bubble_droplet_comparison(mchi_range_end*Temp_scale[-1], Temp_scale[-1], v_wall, alpha_n, g, y, Tcrit_frac)
        if DM_total <= 0.12 and DM_total >= 0.05:
            break
        elif DM_total < 10**-5:
            mchi_range_end = mchi_range_end + 5 * np.around(np.log10(DM_total)/2)
        elif DM_total < 0.05:
            mchi_range_end -= 4
        elif DM_total > 100:
            mchi_range_end = mchi_range_end + 5 * int(np.log10(DM_total*10)/3)
        else:
            mchi_range_end += 1

    m_chi_range_div_Temp = (np.arange(mchi_range_begin, mchi_range_end+1))

    DM_total, DM_bub, DM_drop = dm_T_m_for_v_bd(Temp_scale, m_chi_range_div_Temp, alpha_n, v_wall, g, y, Tcrit_frac)
    DMdrop_frac = DM_drop / DM_bub
    info = (Temp_scale, m_chi_range_div_Temp, alpha_n, v_wall, g, y, Tcrit_frac)
    data = (info, DM_total, DMdrop_frac)
    if Tcrit_frac is None:
        t = "Tout_d=Td"
    else:
        t = "Tout_d={}Tcrit".format(Tcrit_frac)
    with open('./DM_alpha{}_v{}_{}.pickle'.format(alpha_n, v_wall, t), 'wb') as f:
        pickle.dump(data, f)

exit()

# CALCULATION WITH PTTOOLS TEMPERATURES
m_chi_in = 20*10**5
Temp_scale = 10**5
alpha_n = 0.335
v_wall = 0.24
g = 2
y = 2
DM_total, DM_bub, DM_drop = DM_bubble_droplet_comparison(m_chi_in, Temp_scale, v_wall, alpha_n, g, y)
plt.imshow(DM_total)
plt.show()
# plt.plot(Tout_drop/Tout_drop[-1], DM_drop/DM_bub, label=r"$\alpha_n={},v_w={}$".format(alpha_n, v_wall))
# plt.plot(Tout_drop/Tout_drop[-1], DM_drop/DM_bub, label=r"T={},m_chi={}".format(Temp_scale, m_chi_in))

exit()

m_chi_in = 32*10**3
Temp_scale = 10**3
DM_bub, DM_drop, Tout_drop = DM_bubble_droplet_comparison(m_chi_in, Temp_scale, v_wall, alpha_n, g, y)
# plt.plot(Tout_drop/Tout_drop[-1], DM_drop/DM_bub, label=r"$\alpha_n={},v_w={}$".format(alpha_n, v_wall))
plt.plot(Tout_drop/Tout_drop[-1], DM_drop/DM_bub, label=r"T={},m_chi={}".format(Temp_scale, m_chi_in))

# v_wall = 0.1
# alpha_n = 0.3
# DM_bub, DM_drop, Tout_drop = DM_bubble_droplet_comparison(m_chi_in, Temp_scale, v_wall, alpha_n, g, y)
# plt.plot(Tout_drop, DM_drop/DM_bub, label=r"$\alpha_n={},v_w={}$".format(alpha_n, v_wall))
# alpha_n = 0.1
# DM_bub, DM_drop, Tout_drop = DM_bubble_droplet_comparison(m_chi_in, Temp_scale, v_wall, alpha_n, g, y)
# plt.plot(Tout_drop, DM_drop/DM_bub, label=r"$\alpha_n={},v_w={}$".format(alpha_n, v_wall))
plt.ylabel("DM_droplet/DM_bubble")
plt.xlabel("T_out_drop")
plt.yscale("log")
plt.legend()
plt.savefig("bub_droplet_DM_difference_for_Tout.pdf")
plt.show()

exit()

# VELOCITY DEPENDENCE CALCULATION
# in GeVs
# m_chi_in = 32*10**3
# Temp = 10**3
# v_w = 0.01
# zmax = 0.5 * 10**-3
# pmax = 80 * 10**3
# g = 2
# m_phi = 10**3
# y = 2
# v_w_list = np.arange(1, 11)*0.01
# r_a_list = velocity_dependence(Temp, m_chi_in, m_phi, v_w_list, g, y, zmax, pmax)
# print(v_w_list)
# print(r_a_list)
# exit()

# MASS DEPENDENCE CALCULATION
# in GeVs
# m_chi_in = 32*10**3
# Temp = 10**3
# v_w = 0.01
# zmax = 0.5 * 10**-3
# pmax = 80 * 10**3
# g = 2
# m_phi = 10**3
# y = 2
# m_chi_in_list = (np.arange(20, 36))*10**3
# dm_list = np.empty((len(m_chi_in_list)))
# for i, m_chi_in in enumerate(m_chi_in_list):
#     dm_list[i] = dm_abundance(Temp, m_chi_in, m_phi, v_w, g, y, zmax, pmax)
# print(m_chi_in_list, dm_list)
# exit()

# Temp = np.logspace(1, 6, num=6)
# v_w = 0.44
# g = 2
# y = 2
# m_chi_in_list = (np.arange(43, 70))
# dm = dm_T_m_for_v(Temp, m_chi_in_list, v_w, g, y)
# exit()

#
Tin = 10**3
T0 = Tin
Tout = Tin
v_w = 0.01
zmax = 0.5 / Tin
pmax = 80 * Tin
g = 2
m_phi = Tin
y = 200
m_chi_in_list = (np.arange(32, 43)) * Tin
m_chi_in = 32 * Tin
Tout_list = np.linspace(0.2, 1, 9)[::-1]
dm_list = np.empty((len(Tout_list)))


# for i, Tout_perc in enumerate(Tout_list):
#     print(Tout_perc)
#     Tout = Tin/Tout_perc
#     dm_list[i] = dm_abundance(Tin, Tout, T0, m_chi_in, m_phi, v_w, g, y, zmax, pmax)
#     print("mass", Tout_perc, "dm abundance", dm_list[i])

# Tin = 10**3
# T0 = Tin
# Tout = Tin
# v_w = 0.01
# zmax = 0.5 / Tin
# pmax = 80 * Tin
# g = 2
# m_phi = Tin
# y = 2
# m_chi_in = 32 * Tin
# dm_list = np.array([1.62302104e-01, 4.51791543e+00, 1.28159361e+02, 3.72376393e+03,
#  1.11661954e+05, 3.49641008e+06, 1.16616095e+08, 4.30219266e+09,
#  1.91392857e+11])

# print(Tout_list, dm_list)


# plt.loglog(1/Tout_list, dm_list)
# plt.ylabel("DM")
# plt.xlabel(r"$T_{out}/T_{in}$")
# plt.title(r"$Tin={}$, $m_\chi={}$".format(Tin, m_chi_in))
# plt.savefig("Tout_change_with_m{}_T{}_v{}_loglog.pdf".format(m_chi_in, Tin, v_w))
# plt.show()
# exit()


# plt.plot(m_chi_in_list, dm_list)
# plt.ylabel("$\Omega_{DM} h^2$")
# plt.xlabel("$m_\chi$")
# plt.yscale("log")
# plt.savefig("dm_abundance_m_Temp1TeV.pdf")
# plt.show()
# print(m_chi_in_list)
# print(dm_list)
# exit()


# in GeVs
m_chi_in = 32*10**3
Temp = 10**3
v_w = 0.01
zmax = 0.5 * 10**-3
pmax = 80 * 10**3
g = 2
m_phi = Temp
y = 100

pxy_max = 80*Temp
p2_max = 80*Temp
z_inf = zmax

# pxylim = (0, pxy_max)
# p2lim = (0, p2_max)

# pz = 10000
# res = dblquad(I_khikhi_khikhi,
#                     p2lim[0], p2lim[1],
#                     pxylim[0], pxylim[1],
#                     args=(pz, m_chi_in, m_phi, y, Temp))[0]
# print(res)

# G_test = G_khikhi_khikhi(6*m_chi_in**2, m_chi_in, m_phi, y)
# print(G_test)
# exit()

# z_sols_in, p_sols_in, z_sols_out, p_sols_out, lam, lam_out = lambda_sols(zmax, pmax, m_chi_in, Temp, z_inf)
# print(z_sols_out)

# print("khi phi -> khi phi")
# t1 = time.time()
# res_khiphi_khiphi, z, pz = integrate_2D(I_khiphi_khiphi, zmax, pmax, m_chi_in, m_phi, y, Temp, pxy_max, p2_max)
# print(time.time()-t1)
# plt.imshow(res_khiphi_khiphi.T, origin="lower", extent=(-zmax,zmax,-pmax,pmax), aspect="auto")
# plt.colorbar()
# plt.savefig("khiphi_khiphi.png")
# plt.show()

# # res_khiphi_khiphi[:,:]=0

# print("khi khibar -> khi khibar")
# t1 = time.time()
# res_khikhibar_khikhibar, z, pz = integrate_2D(I_khikhibar_khikhibar, zmax, pmax, m_chi_in, m_phi, y, Temp, pxy_max, p2_max)
# print(time.time()-t1)
# plt.imshow(res_khikhibar_khikhibar.T, origin="lower", extent=(-zmax,zmax,-pmax,pmax), aspect="auto")
# plt.colorbar()
# plt.savefig("khiphibar_khikhibar.png")
# plt.show()

print("khi khi -> khi khi")
t1 = time.time()
res_khikhi_khikhi, z, pz = integrate_2D(I_khikhi_khikhi, zmax, pmax, m_chi_in, m_phi, y, Temp, pxy_max, p2_max)
print(time.time()-t1)
plt.imshow(res_khikhi_khikhi.T, origin="lower", extent=(-zmax,zmax,-pmax,pmax), aspect="auto")
plt.colorbar()
plt.savefig("khikhi_khikhi.png")
plt.show()

# print("khi khibar -> phi phi")
# t1 = time.time()
# res_khikhibar_phiphi, z, pz = integrate_2D(I_khikhibar_phiphi, zmax, pmax, m_chi_in, m_phi, y, Temp, pxy_max, p2_max)
# print(time.time()-t1)
# plt.imshow(res_khikhibar_phiphi.T, origin="lower", extent=(-zmax,zmax,-pmax,pmax), aspect="auto")
# plt.colorbar()
# plt.savefig("khikhibar_phiphi.png")
# plt.show()

Nz = 11
Np = 11
z = np.linspace(-zmax, zmax, Nz)
pz = np.linspace(-pmax, pmax, Np)
res_tot = np.zeros((Nz, Np))
# res_tot = res_khikhibar_phiphi + res_khiphi_khiphi + res_khikhi_khikhi + res_khikhibar_khikhibar

I_f = interpolate_I(z, pz, res_tot)
Interp_khikhi_khikhi = interpolate_I(z, pz, res_khikhi_khikhi)

z = np.linspace(-zmax, zmax, 101)
pz = np.linspace(-pmax, pmax, 101)
pz_mesh, z_mesh = np.meshgrid(pz, z)

A_sols_in, A_sols_out = solve_A(z_sols_in, p_sols_in, z_sols_out, p_sols_out, I_f, lam, lam_out, zmax, m_chi_in, Temp, v_w, g)

A_interp = interpolate2D_A(z_sols_in, p_sols_in, z_sols_out, p_sols_out, A_sols_in, A_sols_out)
plt.imshow(A_interp((z_mesh, pz_mesh)))
plt.show()

g = g_for_delta_f(Interp_khikhi_khikhi, A_interp, zmax, pmax, Temp, m_chi_in)
plt.plot(g)
plt.show()

z_all = np.vstack((z_sols_in, z_sols_out))
p_all = np.vstack((p_sols_in, p_sols_out))
A_all = np.vstack((A_sols_in, A_sols_out))

Amax = np.amax([A_sols_in.max(), A_sols_out.max()])
for i in range(len(z_all)):
    plt.scatter(z_all[i], p_all[i], c=cm.viridis(np.abs(A_all[i]/Amax)))
plt.show()

# # f = interp2d(z_all.flat, p_all.flat, A_all.flat, kind="linear", bounds_error=False)
# f = CloughTocher2DInterpolator(list(zip((z_all*10**3).flat, (p_all*10**-3).flat)), A_all.flat)

# dlon, dlat = 1.2, .2
# # xlon = np.linspace(min(lon.flat), max(lon.flat), 20)
# # xlat = np.linspace(min(lat.flat), max(lat.flat), 20)

# xlon = np.linspace(-0.5, 0.5, 200)
# xlat = np.linspace(-80, 80, 200)

# # the next few lines are because there seems to be a bug in interp2d
# #  instead one would just want to use   r = interp2d(X.flat, Y.flat) (where X,Y are as below)
# #  but for the version of scipy I'm using ('0.13.3'), this throws an exception.
# r = np.zeros((len(xlon), len(xlat)))
# for i, rlat in enumerate(xlat):
#     # print(i)
#     for j, rlon in enumerate(xlon):
#         r[j,i] = f(rlon, rlat)

# # X, Y = np.meshgrid(xlon, xlat)
# # r = f(X.flat, Y.flat)
# # print(-1)
# im=plt.imshow(r,
#            extent=[-0.5, 0.5, -80, 80],aspect=6*10**-3,
#            vmin=1, vmax=Amax)
# cbar = plt.colorbar(im)
# # plt.scatter(lon.flat, lat.flat, color='k')
# plt.show()
dm_a