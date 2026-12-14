import numpy as np
import matplotlib.pyplot as plt
import numba
from scipy.interpolate import interp1d, RegularGridInterpolator, LinearNDInterpolator
from scipy.integrate import odeint, tplquad, dblquad, quad
from matplotlib import cm
import time
from pttools.bubble import Bubble, Phase
from pttools.bubble.alpha.alpha_limits_bag import alpha_n_max_bag
from pttools.bubble import DEFAULT_FLUID_INTEGRATE_METHOD, CS2_BAG_SCALAR_PTR, DF_DTAU_PTR_BAG
from pttools.models import BagModel
from pttools.bubble.v_plus import v_plus as v_p
from droplet import Droplet
from scipy.optimize import minimize_scalar

def f_amax(alpha_n, v_wall, model):
    """
    Helper function for finding smaximum alpha_n from pttools.
    """
    try:
        bubble = Bubble(model, v_wall=v_wall, alpha_n=alpha_n)
        ap = model.alpha_plus(bubble.wp, bubble.wm)
        v_plus = v_p(v_wall, ap, "Deflagration")
        Tn = model.temp(bubble.wn, Phase.SYMMETRIC)
        nucT_w_droplet = model.w(temp=Tn, phase=Phase.BROKEN)
        droplet = Droplet(model, v_wall=-v_plus, w_outside=nucT_w_droplet)
        if any(droplet.xi > 0):
            return 0
        return -alpha_n
    except Exception:
        return 0


def f_amin(alpha_n, v_wall, model):
    """
    Helper function for finding smallest alpha_n from pttools.
    """
    try:
        bubble = Bubble(model, v_wall=v_wall, alpha_n=alpha_n)
        return alpha_n
    except Exception:
        return v_wall*100


def alpha_max(v_wall, model):
    """
    Find maximum alpha_n for which pttools finds a stable solution.

    Parameters
    ----------
    v_wall : np.float
        Wall velocity
    model : pttools model object


    Returns
    -------
    alpha_n_max : float
        Maximum value of alpha_n
    """
    amin = model.alpha_n_min_find(safety_factor_alpha=0)
    a_max = alpha_n_max_bag(v_wall, df_dtau_ptr=DF_DTAU_PTR_BAG, ode_method=DEFAULT_FLUID_INTEGRATE_METHOD, cs2_ptr=CS2_BAG_SCALAR_PTR)
    res = minimize_scalar(f_amax, bounds=(amin, a_max), args=(v_wall, model))

    return res.x


def alpha_min(v_wall, model):
    """
    Find smallest alpha_n for which pttools finds a stable solution

    Parameters
    ----------
    v_wall : np.float
        Wall velocity
    model : pttools model object

    Returns
    -------
    alpha_n_min : float
        Smallest value of alpha_n
    """
    return model.alpha_n_min_find(safety_factor_alpha=0)
    a_max = alpha_n_max_bag(v_wall, df_dtau_ptr=DF_DTAU_PTR_BAG, ode_method=DEFAULT_FLUID_INTEGRATE_METHOD, cs2_ptr=CS2_BAG_SCALAR_PTR)
    res = minimize_scalar(f_amin, bounds=(0, a_max), args=(v_wall, model))
    return res.x


def sech2(x):
    e = np.exp(-2*np.abs(x))
    return 4*e / (1 + e)**2


def Temperature(z, Tin, Tout, T0):
    """
    Temperature (function of z)
    """
    return 1/2 * (Tin-Tout) * (1 + np.tanh(12*z*T0)) + Tout


def dT_dz(z, Tin, Tout, T0):
    """
    z derivative of the temperature (function of z)
    """
    return 6 * T0 * (Tin-Tout) * (sech2(12*z*T0))


def mass_chi(z, m_chi_in, Tnuc):
    """
    chi mass in the wall (function of z)
    """
    return m_chi_in * (1 + np.tanh(12*z*Tnuc))/2


def derivativez_mass_chi(z, m_chi_in, Tnuc):
    """
    d/dz of chi mass (function of z)
    """
    return 6 * m_chi_in * Tnuc * (sech2(12*z*Tnuc))


def find_T_vp_from_bubble(model, v_wall, alpha_n, T_scale):
    """
    PTtools solver that finds the plasma velocity and temperature
    profiles in the expansion and droplet stages. Calculates the
    temperatures inside and outside of bubble in both stages and
    the plasma velocity on the wall frame.
    """
    print("temperatures from pttools")
    t_crit = model.T_crit
    print(v_wall, alpha_n)
    # print(v_plus)

    bubble = Bubble(model, v_wall=v_wall, alpha_n=alpha_n)

    t_plus = model.temp(bubble.wp, Phase.SYMMETRIC)
    t_minus = model.temp(bubble.wm, Phase.BROKEN)
    t_nuc = model.temp(bubble.wn, Phase.SYMMETRIC)

    # plt.plot(bubble.xi, model.temp(bubble.w, bubble.phase))
    # plt.show()

    # v_plasma = np.amax(bubble.v)
    # v_plus = -(v_plasma-v_wall)/(1-v_wall*v_plasma)
    ap = model.alpha_plus(bubble.wp, bubble.wm)
    v_plus = v_p(v_wall, ap, "Deflagration")

    Vb = model.V_b
    ab = model.a_b
    Tn = model.temp(bubble.wn, Phase.SYMMETRIC)
    en = 3*model.a_b*Tn
    Tin_d = ((en-Vb)/(3*ab))**(1/4)
    print(Tin_d/t_crit)
    
    en = 3/4*bubble.wn*(1+alpha_n)
    Tin_d = ((en-Vb)/(3*ab))**(1/4)
    nucT_w_droplet = model.w(temp=Tin_d, phase=Phase.BROKEN)
    print("Td=T0", nucT_w_droplet)
    
    # nucT_w_droplet = bubble.wm

    nucT_w_droplet = model.w(temp=t_nuc, phase=Phase.BROKEN)
    print("Td=Tnuc", nucT_w_droplet)

    print("finding droplet")
    Td = T_for_droplet(model, -v_plus, nucT_w_droplet)
    # idx = np.argpartition(Td, 3)

    # id = idx[1]
    # print(id, np.argmin(Td))
    # print(t_nuc, Td[id], Td[np.argmin(Td)], Td[np.argmin(Td)+1])
    # Td_in = Td[id]
    Td_in = np.min(Td)
    Td = Td[-1]
    
    Td = Td/t_nuc * T_scale
    Td_in = Td_in/t_nuc * T_scale

    Tout, Tin, T_crit, T0 = scale_Temps(t_plus, t_minus, t_nuc, t_crit, T_scale)
    print("temperatures found")
    print("Tin", Tin, "Tout", Tout, "Tnuc", T0, "Tcrit", T_crit, "Tin_d", Td_in, "Tout_d", Td)
    print("v plasma", v_plus)
    return Tin, Tout, T0, T_crit, v_plus, Td, Td_in


def scale_Temps(t_plus, t_minus, t_nuc, t_crit, T_scale):
    T0 = T_scale
    T_plus = t_plus/t_nuc * T_scale
    T_minus = t_minus/t_nuc * T_scale
    T_crit = t_crit/t_nuc * T_scale
    return T_plus, T_minus, T_crit, T0


def T_for_droplet(model, v_plus, T_out_d):
    """
    Finds a the temperatue profile of a PTtools droplet.
    """
    print("test", v_plus,  T_out_d)
    droplet = Droplet(model, v_wall=v_plus, w_outside=T_out_d)
    # The following fixes a error in pttools 
    # where the border between symmetric and broken phase
    # is sometimes found to be one lattice point distance from the rigth place
    wd = droplet.w
    phase = droplet.phase

    f = True
    while f:

        Tee = droplet.T
        xid = droplet.xi
        Tee = Tee[droplet.phase == Phase.BROKEN]
        xid = xid[droplet.phase == Phase.BROKEN][:-2]
        print(len(Tee))
        phase = droplet.phase[::-1]
        Tee = Tee[:-2]
        print(len(Tee))
        inter = interp1d(xid, Tee, fill_value="extrapolate")
        nlast = len(xid)
        if inter(droplet.xi[nlast])-droplet.T[nlast] > 0.001:

            for i in range(len(wd)):
                if phase[i] == Phase.BROKEN:
                    phase[i] = Phase.SYMMETRIC
                    break
        f = False

    T = model.temp(wd, phase[::-1])

    f = True
    while f:
        Tee = T
        xid = droplet.xi
        Tee = Tee[droplet.phase == Phase.SYMMETRIC]
        xid = xid[droplet.phase == Phase.SYMMETRIC][1:]
        print(len(Tee))
        phase = phase[::-1]
        Tee = Tee[1:]
        print(len(Tee))
        inter = interp1d(xid, Tee, fill_value="extrapolate")
        nlast = len(xid)
        if inter(droplet.xi[nlast])-droplet.T[nlast] > 0.001:

            for i in range(len(wd)):
                if phase[i] == Phase.SYMMETRIC:
                    phase[i] = Phase.BROKEN
                    break
        f = False

    T = model.temp(wd, phase)

    # when fixed in pttools, this will be enough
    # T = droplet.T

    # plt.plot(droplet.xi, T/model.T_crit)
    # plt.show()
    return T


def dYdlambda(Y, lam, mchi_in, Tnuc):
    """
    Sets up the the differential equation so they can be solved by odeint
    """
    z, p = Y
    return [p,
            - mass_chi(z, mchi_in, Tnuc) * derivativez_mass_chi(z, mchi_in, Tnuc)]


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

    N_lam = 50001
    N_curves_in = 80

    lam_in = np.zeros((N_curves_in, N_lam))
    p_sols_in = np.zeros((N_curves_in, N_lam))
    z_sols_in = np.zeros((N_curves_in, N_lam))

    lam_out = np.zeros((N_curves_in, N_lam))
    p_sols_out = np.zeros((N_curves_in, N_lam))
    z_sols_out = np.zeros((N_curves_in, N_lam))

    lam_try = np.linspace(0, zmax*10**-4, N_lam)

    p0_in = np.linspace(pmax/200, pmax, N_curves_in)[::-1]

    for index, p0 in enumerate(-p0_in):

        z0 = zmax
        lam_out[index] = lam_try
        i = 0
        while True:
            i += 1
            sol = odeint(dYdlambda, (z_inf, p0), lam_out[index],
                         args=(m_chi_in, Temp))
            if i > 300:
                plt.plot(sol[:, 0], sol[:, 1], "o")
                plt.show()
            z_last = sol[-1, 0]

            if z_last <= -zmax and z_last >= -zmax*1.5:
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
            if i > 300:
                plt.plot(sol[:, 0], sol[:, 1])
                plt.show()
            if z_last >= zmax and z_last <= zmax*1.5:
                break
            elif z_last < zmax:
                lam_try *= 4.5
            else:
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


def dAdlambda(A, lam, mchi_in, Tin, Tout, T0, v_w, g, z_func, pz_func, I1, I2):
    """
    Sets up the the differential equation so it can be solved by odeint
    """
    z = z_func(lam)
    pz = pz_func(lam)
    Temp = Temperature(z, Tin, Tout, T0)
    dTempz = dT_dz(z, Tin, Tout, T0)
    mchi = mass_chi(z, mchi_in, T0)
    dAdl = A * (
        mchi * (v_w / Tout) * derivativez_mass_chi(z, mchi_in, T0)
    ) - (A * I1((z, pz)) - I2((z, pz))) * g * 2*np.pi/Temp * np.exp(-v_w*pz/Tout)

    return dAdl


def solve_A(z_sols_in, p_sols_in, z_sols_out, p_sols_out, I1, I2, lam_in, lam_out, zmax, m_chi_in, Tin, Tout, T0, v_w, g):

    A_sols_in = np.zeros((len(z_sols_in), len(lam_in[0])))
    for i in range(len(z_sols_in)):
        lam = lam_in[i]
        z = z_sols_in[i]
        z_func = interp1d(lam, z, kind="quadratic", fill_value="extrapolate")
        pz_func = interp1d(lam, p_sols_in[i],
                           kind="quadratic", fill_value="extrapolate")
        A0 = 1
        sol_A = odeint(dAdlambda, A0, lam,
                       args=(m_chi_in, Tin, Tout, T0, v_w, g, z_func, pz_func, I1, I2))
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
                       args=(m_chi_in, Tin, Tout, T0, v_w, g, z_func, pz_func, I1, I2))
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


@numba.njit
def arccoth(x):
    return np.arctanh(1/x)


@numba.njit
def arccot(x):
    return np.arctan(1/x)


@numba.njit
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


@numba.njit
def I_khikhibar_phiphi(pxy, p2, pz, mchi, mphi, y, Temp1, Temp2, Tout):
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

    if sm <= 4 * mphi**2 or sm <= 4 * mchi**2:  # latter for numerical reasons
        Gm = 0
    else:
        Gm = G_khikhibar_phiphi(sm, mchi, mphi, y)
    if sp <= 4 * mphi**2:
        Gp = 0
    else:
        Gp = G_khikhibar_phiphi(sp, mchi, mphi, y)

    Integrand = (
        Temp2 / np.sqrt(pxy**2 + pz**2)
        * np.exp(
            - np.sqrt(pxy**2 + pz**2 + mchi**2) / Temp1
            - np.sqrt(p2**2 + mchi**2) / Temp2
            + np.sqrt(pz**2 + mchi**2) / Tout
        )
        * pxy
    ) * (
        p2 / np.sqrt(mchi**2 + p2**2) * (Gp - Gm)
        + np.sqrt(pxy**2 + pz**2) / np.sqrt(mchi**2 + pxy**2 + pz**2) * (Gp + Gm)
    )

    return Integrand / (4 * (2*np.pi)**3)


@numba.njit
def G_khikhi_khikhi(s, mchi, mphi, y):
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


@numba.njit
def I_khikhi_khikhi(pxy, p2, pz, mchi, mphi, y, Temp1, Temp2, Tout):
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
        Temp2 / np.sqrt(pxy**2 + pz**2)
        * np.exp(
            - np.sqrt(pxy**2 + pz**2 + mchi**2) / Temp1
            - np.sqrt(p2**2 + mchi**2) / Temp2
            + np.sqrt(pz**2 + mchi**2) / Tout
        )
        * pxy
    ) * (
        p2 / np.sqrt(mchi**2 + p2**2) * (Gp - Gm)
        + np.sqrt(pxy**2 + pz**2) / np.sqrt(mchi**2 + pxy**2 + pz**2) * (Gp + Gm)
    )

    return Integrand / (4 * (2*np.pi)**3)


@numba.njit
def G_khikhibar_khikhibar(s, mchi, mphi, y):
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


@numba.njit
def G_khikhibar_khikhibar_reg(s, mchi, mphi, y, eps):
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


@numba.njit
def I_khikhibar_khikhibar(pxy, p2, pz, mchi, mphi, y, Temp1, Temp2, Tout):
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
        Gp = 0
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
        Temp2 / np.sqrt(pxy**2 + pz**2)
        * np.exp(
            - np.sqrt(pxy**2 + pz**2 + mchi**2) / Temp1 
            - np.sqrt(p2**2 + mchi**2) / Temp2
            + np.sqrt(pz**2 + mchi**2) / Tout
        )
        * pxy
    ) * (
        p2 / np.sqrt(mchi**2 + p2**2) * (Gp - Gm)
        + np.sqrt(pxy**2 + pz**2) / np.sqrt(mchi**2 + pxy**2 + pz**2) * (Gp + Gm)
    )

    return Integrand / (4 * (2*np.pi)**3)


@numba.njit
def G_khiphi_khiphi(s, mchi, mphi, y):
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


@numba.njit
def G_khiphi_khiphi_reg(s, mchi, mphi, y, eps):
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


@numba.njit
def I_khiphi_khiphi(pxy, p2, pz, mchi, mphi, y, Temp1, Temp2, Tout):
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
        Temp2 / np.sqrt(pxy**2 + pz**2)
        * np.exp(
            - np.sqrt(pxy**2 + pz**2 + mchi**2) / Temp1
            - np.sqrt(p2**2 + mphi**2) / Temp2
            + np.sqrt(pz**2 + mchi**2) / Tout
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


def integrate_2D(Int, z, pz, m_chi_in, mphi, y, Tin, Tout, T0, pxy_max, p2_max):
    Nz = len(z)
    Np = len(pz)
    res1 = np.zeros((Nz, Np))
    res2 = np.zeros((Nz, Np))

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
            res1[i, j] = dblquad(Int,
                                p2lim[0], p2lim[1],
                                pxylim[0], pxylim[1],
                                args=(pz_j, m_chi, mphi, y, Tout, Temp, Tout))[0]
            res2[i, j] = dblquad(Int,
                                p2lim[0], p2lim[1],
                                pxylim[0], pxylim[1],
                                args=(pz_j, m_chi, mphi, y, Temp, Temp, Tout))[0]
            if j < len(pz)/2:
                res1[i, -j-1] = res1[i, j]
                res2[i, -j-1] = res2[i, j]

    return res1, res2, z, pz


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
                        kind='quadratic', fill_value='extrapolate')
    return A_interp


def interpolate_f(f, pz, pxy):
    f_interp = RegularGridInterpolator((pz, pxy), f,
                        method='linear', bounds_error=False, fill_value=None)
    return f_interp


def f_chi_pz(pz, mchi, Temp, A_end):
    # logA = np.log(A_end)
    # logAexp = logA - np.sqrt(mchi**2 + pz**2)/Temp
    # Aexp = np.exp(logAexp)
    # print(Aexp)
    # return Aexp * Temp * (Temp + np.sqrt(mchi**2 + pz**2))
    return np.exp(-np.sqrt(mchi**2 + pz**2)/Temp) * A_end * Temp * (Temp + np.sqrt(mchi**2 + pz**2))


def func(pz, logA_interp, m_chi, Temp):
    """
    f_chi integrated over p_perp, with A from the interpolation of log(A)
    and the Boltzmann factor added analytically
    """
    E = np.sqrt(m_chi**2 + pz**2)
    return np.exp(logA_interp(pz) - E/Temp) * Temp * (Temp + E)


def number_density(A_end, pz_list, g, m_chi, Temp):
    fchi_pz = f_chi_pz(pz_list, m_chi, Temp, A_end)
    # in extreme conditions some of the values at large pz return nan
    # although actually these values should be very very small
    # it has been multiplied with the very small number given by the exponent.
    # Here I check if there's any of these values and remove them from the arrray
    # if np.isnan(fchi_pz[0]):
    #     nlist = len(fchi_pz)
    #     for i in range(nlist)[::-1]:
    #         if np.isnan(fchi_pz[i]):
    #             fchi_pz = np.delete(fchi_pz, i)
    #             pz_list = np.delete(pz_list, i)

    interp_A = interpolate_A_in(np.log(A_end), pz_list)
    # plt.plot(pz_list, interp_f(pz_list))
    # plt.show()
    # logAexp = logA - np.sqrt(mchi**2 + pz**2)/Temp
    # Aexp = np.exp(logA - np.sqrt(mchi**2 + pz**2)/Temp)* Temp * (Temp + np.sqrt(mchi**2 + pz**2))
    # Aexp * Temp * (Temp + np.sqrt(mchi**2 + pz**2))
    
    pzlim = (0, Temp*200)  # multiplying by 2 later to get the negative pz

    n = 2 * g / (2*np.pi)**2 * quad(
        func,
        pzlim[0], pzlim[1],
        args=(interp_A, m_chi, Temp)
        )[0]
    return n


def DM_abundance(n, m_chi, Temp):
    T0 = 2.35 * 10**-13
    g_star = 100
    g_star_0 = 3.9
    pc = 1.054 * 10**(-5)
    n0 = n * g_star_0 * T0**3 / (g_star * Temp**3)
    DM = m_chi * n0 * (5.06*10**13)**3 / pc
    return DM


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


def dm_abundance(Tin, Tout, T0, m_chi_in, m_phi, v_w, g, y, zmax, pmax, channels="1234"):
    pxy_max = 50*T0
    p2_max = 50*T0
    z_inf = zmax

    z_sols_in, p_sols_in, z_sols_out, p_sols_out, lam, lam_out = lambda_sols(zmax, pmax, m_chi_in, T0, z_inf, plot=False)

    Nz = 11
    Np = 11
    z = np.linspace(-zmax, zmax, Nz)
    pz = np.linspace(-pmax, pmax, Np)
    res1 = np.zeros((Nz, Np))
    res2 = np.zeros((Nz, Np))

    if channels is None:
        print("no channels")
    else:
        if "1" in channels:
            print("chi chibar -> chi chibar")
            t1 = time.time()
            res_khikhibar_khikhibar, res_khikhibar_khikhibar2, z, pz = integrate_2D(I_khikhibar_khikhibar, z, pz, m_chi_in, m_phi, y, Tin, Tout, T0, pxy_max, p2_max)
            print(time.time()-t1)
            res1 += res_khikhibar_khikhibar
            res2 += res_khikhibar_khikhibar2
            # plt.imshow(res_khikhibar_khikhibar)
            print("res1 1", res1[3,3])
            print("res2 1", res2[3,3])
            # plt.show()
        if "2" in channels:
            print("chi phi -> chi phi")
            t1 = time.time()
            res_khiphi_khiphi, res_khiphi_khiphi2, z, pz = integrate_2D(I_khiphi_khiphi, z, pz, m_chi_in, m_phi, y, Tin, Tout, T0, pxy_max, p2_max)
            print(time.time()-t1)
            res1 += res_khiphi_khiphi
            res2 += res_khiphi_khiphi2
            # plt.imshow(res_khiphi_khiphi)
            # plt.show()
        if "3" in channels:
            print("chi chi -> chi chi")
            t1 = time.time()
            res_khikhi_khikhi, res_khikhi_khikhi2, z, pz = integrate_2D(I_khikhi_khikhi, z, pz, m_chi_in, m_phi, y, Tin, Tout, T0, pxy_max, p2_max)
            print(time.time()-t1)
            res1 += res_khikhi_khikhi
            res2 += res_khikhi_khikhi2
            # plt.imshow(res_khikhi_khikhi)
            # plt.show()
        if "4" in channels:
            print("chi chibar -> phi phi")
            t1 = time.time()
            res_khikhibar_phiphi, res_khikhibar_phiphi2, z, pz = integrate_2D(I_khikhibar_phiphi, z, pz, m_chi_in, m_phi, y, Tin, Tout, T0, pxy_max, p2_max)
            print(time.time()-t1)
            res1 += res_khikhibar_phiphi
            res2 += res_khikhibar_phiphi2
            # plt.imshow(res_khikhibar_phiphi)
            # plt.show()

    print("res1 all", res1[3,3])
    print("res2 all", res2[3,3])

    I_f = interpolate_I(z, pz, res1)
    I_f2 = interpolate_I(z, pz, res2)

    # z = np.linspace(-zmax, zmax, 101)
    # pz = np.linspace(-pmax, pmax, 101)s00
    # pz_mesh, z_mesh = np.meshgrid(pz, z)
    # print(I_f((-zmax, -pmax)))
    # plt.imshow(I_f((z_mesh, pz_mesh)))
    # plt.show()

    t1 = time.time()
    A_sols_in, A_sols_out = solve_A(z_sols_in, p_sols_in, z_sols_out, p_sols_out, I_f, I_f2, lam, lam_out, zmax, m_chi_in, Tin, Tout, T0, v_w, g)
    print(time.time()-t1)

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

    # plt.plot(-pz_endlist,interpolate_A_in(A_endlist, -pz_endlist)

    # plt.plot(-pz_endlist, A_endlist)
    # plt.show()

    n_chi = number_density(A_endlist, -pz_endlist, g, m_chi_in, Tout)
    print("nchi", n_chi)

    n_chi_and_chibar = n_chi*2

    dm = DM_abundance(n_chi_and_chibar, m_chi_in, T0)
    print("dm", dm)

    return dm, channels, n_chi_and_chibar


# test runs against matti's code
# DM_total, DM_bub, DM_drop = DM_bubble_droplet_comparison(44*Temp_scale[-1], Temp_scale[-1], v_wall, alpha_ns[0], g, y, Tcrit_frac)
# DM_total, DM_bub, DM_drop = DM_bubble_droplet_comparison(45*Temp_scale[-1], Temp_scale[-1], v_wall, alpha_ns[0], g, y, Tcrit_frac)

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
