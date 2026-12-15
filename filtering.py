import time

import matplotlib.pyplot as plt
import numba
import numpy as np
from matplotlib import cm
from pttools.bubble import (
    CS2_BAG_SCALAR_PTR,
    DEFAULT_FLUID_INTEGRATE_METHOD,
    DF_DTAU_PTR_BAG,
    Bubble,
    Phase,
)
from pttools.bubble.alpha.alpha_limits_bag import alpha_n_max_bag
from pttools.bubble.v_plus import v_plus as v_p
from pttools.models import BagModel
from scipy.integrate import dblquad, odeint, quad
from scipy.interpolate import RegularGridInterpolator, interp1d
from scipy.optimize import minimize_scalar

from droplet import Droplet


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
    try:  # check that solution is found
        Bubble(model, v_wall=v_wall, alpha_n=alpha_n)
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
    amin = model.alpha_n_min_find()
    amin = 0
    a_max = alpha_n_max_bag(v_wall, df_dtau_ptr=DF_DTAU_PTR_BAG, ode_method=DEFAULT_FLUID_INTEGRATE_METHOD, cs2_ptr=CS2_BAG_SCALAR_PTR)
    res = minimize_scalar(f_amax, bounds=(amin, a_max), args=(v_wall, model))

    return res.x


def alpha_min(v_wall, model):
    """
    Find smallest alpha_n for which pttools finds a stable solution.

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
    # return model.alpha_n_min_find(safety_factor_alpha=0)
    a_max = alpha_n_max_bag(v_wall, df_dtau_ptr=DF_DTAU_PTR_BAG, ode_method=DEFAULT_FLUID_INTEGRATE_METHOD, cs2_ptr=CS2_BAG_SCALAR_PTR)
    res = minimize_scalar(f_amin, bounds=(0, a_max), args=(v_wall, model))
    return res.x


@numba.njit
def arccoth(x):
    """
    arccoth(x) = arctanh(1/x).
    """
    return np.arctanh(1/x)


@numba.njit
def arccot(x):
    """
    arccot(x) = arctan(1/x).
    """
    return np.arctan(1/x)


def sech2(x):
    """
    sech^2(x) = 1/cosh^2(x).

    In exponential form
    """
    e = np.exp(-2*np.abs(x))
    return 4*e / (1 + e)**2


def Temperature(z, Tin, Tout, Tn):
    """
    Temperature profile across the wall,
    T(z) = (Tin - Tout) (1 + tanh(12 z Tn)) / 2 + Tout.

    Goes from Tout at z -> -inf (outside the bubble, false vacuum) to Tin
    at z -> +inf (inside the bubble, true vacuum).

    Parameters
    ----------
    z : np.float or array
        Position across the wall.
    Tin : np.float
        Plasma temperature inside the bubble.
    Tout : np.float
        Plasma temperature outside the bubble.
    Tn : np.float
        Nucleation temperature, sets the wall width.

    Returns
    -------
    np.float or array
        T(z).
    """
    return 1/2 * (Tin-Tout) * (1 + np.tanh(12*z*Tn)) + Tout


def dT_dz(z, Tin, Tout, Tn):
    """
    z derivative of the temperature profile
    dT/dz = 6 Tn (Tin - Tout) sech^2(12 z Tn).

    Parameters
    ----------
    z : np.float or array
        Position across the wall.
    Tin : np.float
        Plasma temperature inside the bubble.
    Tout : np.float
        Plasma temperature outside the bubble.
    Tn : np.float
        Nucleation temperature, sets the wall width.

    Returns
    -------
    np.float or array
        dT/dz at z.
    """
    return 6 * Tn * (Tin-Tout) * (sech2(12*z*Tn))


def mass_chi(z, m_chi_in, Tnuc):
    """
    chi mass profile across the wall,
    m(z) = m_chi_in (1 + tanh(12 z Tnuc)) / 2.

    Goes from 0 at z -> -inf (outside the bubble, false vacuum) to
    m_chi_in at z -> +inf (inside the bubble, true vacuum).

    Parameters
    ----------
    z : np.float or array
        Position across the wall.
    m_chi_in : np.float
        DM mass inside a bubble in the true vacuum.
    Tnuc : np.float
        Nucleation temperature, sets the wall width.

    Returns
    -------
    np.float or array
        m(z).
    """
    return m_chi_in * (1 + np.tanh(12*z*Tnuc))/2


def derivativez_mass_chi(z, m_chi_in, Tn):
    """
    z derivative of the chi mass profile in mass_chi,
    dm/dz = 6 m_chi_in Tn sech^2(12 z Tn).

    Parameters
    ----------
    z : np.float or array
        Position across the wall.
    m_chi_in : np.float
        DM mass inside a bubble in the true vacuum.
    Tn : np.float
        Nucleation temperature, sets the wall width.

    Returns
    -------
    np.float or array
        dm/dz at z.
    """
    return 6 * m_chi_in * Tn * (sech2(12*z*Tn))


def find_T_vp_from_bubble(model, v_wall, alpha_n, T_scale):
    """
    PTtools solver that finds the plasma velocity and temperature
    profiles in the expansion and droplet stages. Calculates the
    temperatures inside and outside of bubble in both stages and
    the plasma velocity on the wall frame.

    Temperatures are scaled so that the nucleation temperature
    is T_scale.

    Parameters
    ----------
    model : pttools.models.Model
        PTtools model.
    v_wall : np.float
        Asymprtotic wall velocity of the expanding bubble (deflagration).
    alpha_n : np.float
        Transition strength at nucleation.
    T_scale : np.float
        Nucleation temperature in GeV.

    Returns
    -------
    Tin : np.float
        Temperature just inside the bubble (T_-).
    Tout : np.float
        Temperature just outside the bubble (T_+).
    Tn : np.float
        Nucleation temperature (T_scale).
    T_crit : np.float
        Critical temperature.
    v_plus : np.float
        Plasma velocity in front of the wall in the wall frame.
    Td : np.float
        Temperature outside of bubble (inside droplet) (T_+).
    Td_in : np.float
        Temperature inside of bubble (outside droplet) (T_-).
    Tend : np.float
        Temperature after the transition.
    """

    print("temperatures from pttools")
    t_crit = model.T_crit
    print(v_wall, alpha_n)

    bubble = Bubble(model, v_wall=v_wall, alpha_n=alpha_n)

    t_plus = model.temp(bubble.wp, Phase.SYMMETRIC)
    t_minus = model.temp(bubble.wm, Phase.BROKEN)
    t_nuc = model.temp(bubble.wn, Phase.SYMMETRIC)

    # plt.plot(bubble.xi, model.temp(bubble.w, bubble.phase))
    # plt.show()

    ap = model.alpha_plus(bubble.wp, bubble.wm)
    v_plus = v_p(v_wall, ap, "Deflagration")

    Vb = model.V_b
    ab = model.a_b

    en = 3/4*bubble.wn*(1+alpha_n)
    t_end = ((en-Vb)/(3*ab))**(1/4)
    print("Temp end", t_end)

    # nucT_w_droplet = model.w(temp=t_end, phase=Phase.BROKEN)
    # nucT_w_droplet = bubble.wm

    nucT_w_droplet = model.w(temp=t_nuc, phase=Phase.BROKEN)
    print("Tb=Tnuc", nucT_w_droplet)

    print("finding droplet")
    t_droplet = T_for_droplet(model, -v_plus, nucT_w_droplet)

    t_d_in = np.min(t_droplet)
    t_d = t_droplet[-1]

    Tout, Tin, T_crit, Tend, Td, Td_in = scale_Temps([t_plus, t_minus, t_crit, t_end, t_d, t_d_in],
                                                    t_nuc,  T_scale)
    Tn = T_scale
    print("temperatures found")
    print("Tin", Tin, "Tout", Tout, "Tnuc", Tn, "Tcrit", T_crit, "Tin_d", Td_in, "Tout_d", Td)
    print("v plasma", v_plus)
    return Tin, Tout, Tn, T_crit, v_plus, Td, Td_in, Tend


def scale_Temps(t_list, t_nuc, T_scale):
    """
    Scales temperatures given by PTtools so that the nucleation temperature
    is the input parameter (T_scale)

    Parameters
    ----------
    t_list : array_like
        Temperatures in PTtools units.
    t_nuc : np.float
        Nucleation temperature in PTtools units.
    T_scale : np.float
        Nucleation temperature in GeV.

    Returns
    -------
    array
        Rescaled temperatures in GeV.
    """
    return np.asarray(t_list) / t_nuc * T_scale


def T_for_droplet(model, v_w_droplet, w_out_d):
    """
    Finds the temperature profile of a PTtools droplet (shrinking false
    vacuum region).

    Includes a fix for an off-by-one error that occurs sometimes in PTtools.

    Parameters
    ----------
    model : pttools.models.Model
        PTtools model.
    v_w_droplet : np.float
        Wall velocity of the droplet.
    w_out_d : np.float
        Enthalpy w of the broken phase (outside the droplet).

    Returns
    -------
    T : array
        Temperature on the droplet xi grid (droplet.xi).
    """
    droplet = Droplet(model, v_wall=v_w_droplet, w_outside=w_out_d)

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


def dYdlambda(Y, lam, mchi_in, Tn):
    r"""
    Sets up the the differential equation so they can be solved by odeint

    Parameters
    ----------
    Y : array_like
        Current state (z, p_z) along the particle path.
    lam : np.float
        Path parameter lambda (required by odeint).
    mchi_in : np.float
        DM mass inside a bubble in the true vacuum.
    Tn : np.float
        Nucleation temperature (for wall width).

    Returns
    -------
    dYdlam : list
        Derivatives [dz/dlambda, dp_z/dlambda] = [p_z, -m dm/dz].
    """
    z, p = Y
    return [p,
            - mass_chi(z, mchi_in, Tn) * derivativez_mass_chi(z, mchi_in, Tn)]


def lambda_sols(zmax, pmax, m_chi_in, Tnuc, z_inf, plot=True):
    r"""
    Solves the particle paths in (z, p_z) space. Negative z is in the false
    minimum and positive z inside a bubble in the true minimum.

    Three sets of paths are solved:
    - outgoing: N_out, paths starting at z = z_inf
    - ingoing: N_in = N_out paths starting at z = -zmax with minus the final
      p_z of the outgoing path with the same index
    - bouncing: N_inout paths starting at z = -zmax with
      that turn back at the wall.

    Parameters
    ----------
    zmax : np.float
        Defines the range in z, -zmax outside the bubble.
    pmax : np.float
        Defines the range of p_z.
    m_chi_in : np.float
        DM mass inside a bubble in the true vacuum.
    Tnuc : np.float
        Nucleation temperature.
    z_inf : np.float
        Starting z of the outgoing paths, inside the bubble.
    plot : boolean
        If True, plots the particle paths as curves in (z, p_z) space.

    Returns
    -------
    z_sols_in : array
        z locations of the paths that start from outside of the bubble
        (ingoing and bouncing), shape (N_in + N_inout, Npoints).
        Npoints is the number of points on a path.
    p_sols_in : array
        p_z locations of the ingoing and bouncing paths, shape
        (N_in + N_inout, Npoints).
    z_sols_out : array
        z locations of the outgoing paths, shape (N_out, Npoints).
    p_sols_out : array
        p_z locations of the outgoing paths, shape (N_out, Npoints).
    lam : array
        Path parameter lambda along the ingoing and bouncing paths, shape
        (N_in + N_inout, Npoints).
    lam_out : array
        Path parameter lambda along the outgoing paths, shape
        (N_out, Npoints).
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
                         args=(m_chi_in, Tnuc))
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
        i_at_z = -1
        p0 = -p_sols_out[index, i_at_z]

        i = 0
        while True:
            i += 1
            sol = odeint(dYdlambda, (z0, p0), lam_try,
                         args=(m_chi_in, Tnuc))
            z_last = sol[-1, 0]
            if i > 300:
                plt.plot(sol[:, 0], sol[:, 1])
                plt.show()
            if z_last >= zmax and z_last <= zmax*1.5:
                break
            elif z_last < zmax:
                lam_try *= 4.5
            else:
                lam_try /= 1.1

        z_sols_in[index, :] = sol[:, 0]
        p_sols_in[index, :] = sol[:, 1]

        lam_in[index] = lam_try
        if plot:
            plt.plot(sol[:, 0], sol[:, 1])

    print("lines in done")

    pmid = p_sols_in[-1, 0]

    if p_sols_in[-2, -1] > p_sols_in[-1, 0]:
        # don't calculate inout curves
        lam = lam_in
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
                            args=(m_chi_in, Tnuc))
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
        plt.savefig("lambda_sols.pdf")
        plt.show()

    print("path found")

    return z_sols_in, p_sols_in, z_sols_out, p_sols_out, lam, lam_out


def dAdlambda(A, lam, mchi_in, Tout, Tn, v_p, g, z_func, pz_func, I1, I2):
    r"""
    Sets up the the differential equation so it can be solved by odeint

    Parameters
    ----------
    A : np.float
        Value of A along the particle path.
    lam : np.float
        Path parameter lambda.
    mchi_in : np.float
        DM mass inside a bubble in the true vacuum.
    Tout : np.float
        Plasma temperature outside the bubble.
    Tn : np.float
        Nucleation temperature.
    v_p : np.float
        Plasma velocity in the wall frame.
    g : np.float
        Number of degrees of freedom of chi.
    z_func : callable
        z(lambda) along the path.
    pz_func : callable
        p_z(lambda) along the path.
    I1 : callable
            Interpolated collision integral, I((z, p_z; T+, T)).
        I2 : callable
            Interpolated collision integral, called as I((z, p_z; T, T)).

    Returns
    -------
    dAdl : np.float
        dA/dlambda.
    """
    z = z_func(lam)
    pz = pz_func(lam)
    gamma = 1/np.sqrt(1 - v_p**2)
    mchi = mass_chi(z, mchi_in, Tn)
    dAdl = A * (
        mchi * (v_p * gamma / Tout) * derivativez_mass_chi(z, mchi_in, Tn)
    ) - (A * I1((z, pz)) - I2((z, pz))) * g * gamma * 2*np.pi/Tout * np.exp(-v_p*gamma*pz/Tout)

    return dAdl


def solve_A(z_sols_in, p_sols_in, z_sols_out, p_sols_out, I1, I2, lam_in, lam_out, zmax, m_chi_in, Tout, Tn, v_p, g):
    r"""
    Solves the A along the particle paths from lambda_sols by
    integrating dAdlambda with odeint.

    Paths that start outside the bubble (ingoing, including those that
    bounce back) start from A = 1. Each path that starts inside the bubble
    (outgoing) gets its initial value from the end of the ingoing path with
    the same index.

    Parameters
    ----------
    z_sols_in : array
        z locations of the paths starting outside the bubble, shape
        (N_in, Npoints).
    p_sols_in : array
        p_z locations of the paths starting outside the bubble, shape
        (N_in, Npoints).
    z_sols_out : array
        z locations of the paths starting inside the bubble, shape
        (N_out, Npoints).
    p_sols_out : array
        p_z locations of the paths starting inside the bubble, shape
        (N_out, Npoints).
    I1 : callable
        Interpolated collision integral, I((z, p_z; T+, T)).
    I2 : callable
        Interpolated collision integral, called as I((z, p_z; T, T)).
    lam_in : array
        lambda values of the ingoing paths, shape (N_in, Npoints).
    lam_out : array
        lambda values of the outgoing paths, shape (N_out, Npoints).
    zmax : np.float
        z at which the outgoing paths take their initial A from the
        ingoing paths.
    m_chi_in : np.float
        DM mass inside a bubble in the true vacuum.
    Tout : np.float
        Plasma temperature outside the bubble.
    Tn : np.float
        Nucleation temperature.
    v_p : np.float
        Plasma velocity in the wall frame.
    g : np.float
        Number of degrees of freedom of chi.

    Returns
    -------
    A_sols_in : array
        A along the ingoing paths, shape (N_in, Npoints).
    A_sols_out : array
        A along the outgoing paths, shape (N_out, Npoints).
    """

    A_sols_in = np.zeros((len(z_sols_in), len(lam_in[0])))
    for i in range(len(z_sols_in)):
        lam = lam_in[i]
        z = z_sols_in[i]
        z_func = interp1d(lam, z, kind="quadratic", fill_value="extrapolate")
        pz_func = interp1d(lam, p_sols_in[i],
                           kind="quadratic", fill_value="extrapolate")
        A0 = 1
        sol_A = odeint(dAdlambda, A0, lam,
                       args=(m_chi_in, Tout, Tn, v_p, g, z_func, pz_func, I1, I2))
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
                       args=(m_chi_in, Tout, Tn, v_p, g, z_func, pz_func, I1, I2))
        A_sols_out[i] = sol_A[:, 0]

    return A_sols_in, A_sols_out


@numba.njit
def G_khikhibar_phiphi(s, mchi, mphi, y):
    """
    G = sigma*F for the process khi khibar -> phi phi (channel "4"),
    i.e. the cross section times the flux factor as a function of the
    Mandelstam s. Calculated in Mathematica.

    Parameters
    ----------
    s : np.float
        Mandelstam s, s > 4 mchi^2 and s > 4 mphi^2.
    mchi : np.float
        chi mass.
    mphi : np.float
        phi mass.
    y : np.float
        Yukawa coupling.

    Returns
    -------
    G : np.float
        sigma*F at s.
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
def I_khikhibar_phiphi(pxy, p2, pz, mchi, mphi, y, Temp1, Temp2, Tout, v_p):
    """
    Integrand I(z, pz; T1, T(z)) of the collision term for the process
    khi khibar -> phi phi (channel "4"), integrated over pxy and p2
    with dblquad in integrate_2D.

    The chi momentum is given in the wall frame and
    boosted to the plasma frame with v_p. The integral over p2 is done
    in the plasma frame.

    Parameters
    ----------
    pxy : np.float
        Transverse momentum of chi (same in wall and plasma frames).
    p2 : np.float
        Momentum of particle 2, chibar, in the plasma frame.
    pz : np.float
        z momentum of chi in the wall frame.
    mchi : np.float
        chi mass at z.
    mphi : np.float
        phi mass.
    y : np.float
        Yukawa coupling.
    Temp1 : np.float
        Temperature in the distribution of chi. For I1 Tout is used, and
        for I2 T(z).
    Temp2 : np.float
        Temperature in the distribution of particle 2, T(z).
    Tout : np.float
        Plasma temperature outside the bubble (in Liouville factor).
    v_p : np.float
        Plasma velocity in the wall frame.

    Returns
    -------
    np.float
        Integrand value.
    """

    gamma = 1/np.sqrt(1 - v_p**2)

    E1 = np.sqrt(pxy**2 + pz**2 + mchi**2)
    pz_plasma = gamma * (pz - v_p * E1)
    E1_plasma = gamma * (E1 - v_p * pz)

    sp = 2 * (
        mchi**2
        + np.sqrt(mchi**2 + p2**2) * np.sqrt(mchi**2 + pxy**2 + pz_plasma**2)
        + p2 * np.sqrt(pxy**2 + pz_plasma**2)
    )
    sm = 2 * (
        mchi**2
        + np.sqrt(mchi**2 + p2**2) * np.sqrt(mchi**2 + pxy**2 + pz_plasma**2)
        - p2 * np.sqrt(pxy**2 + pz_plasma**2)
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
        Temp2 / np.sqrt(pxy**2 + pz_plasma**2)
        * np.exp(
            - E1_plasma / Temp1
            - np.sqrt(p2**2 + mchi**2) / Temp2
            + gamma * np.sqrt(pz**2 + mchi**2) / Tout  # term from Liouville
        )
        * pxy
    ) * (
        p2 / np.sqrt(mchi**2 + p2**2) * (Gp - Gm)
        + np.sqrt(pxy**2 + pz_plasma**2) / E1_plasma * (Gp + Gm)
    ) * gamma * (1 - v_p * pz / E1)

    return Integrand / (4 * (2*np.pi)**3)


@numba.njit
def G_khikhi_khikhi(s, mchi, mphi, y):
    """
    G = sigma*F for the process chi chi -> chi chi (channel "3"),
    i.e. the cross section times the flux factor as a function of the
    Mandelstam s. Calculated in Mathematica.

    Parameters
    ----------
    s : np.float
        Mandelstam s, s > 4 mchi^2.
    mchi : np.float
        chi mass.
    mphi : np.float
        phi mass.
    y : np.float
        Yukawa coupling.

    Returns
    -------
    G : np.float
        sigma*F at s.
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
def I_khikhi_khikhi(pxy, p2, pz, mchi, mphi, y, Temp1, Temp2, Tout, v_p):
    """
    Integrand I(z, pz; T1, T(z)) of the collision term for the process
    chi chi -> chi chi (channel "3"), integrated over pxy and p2
    with dblquad in integrate_2D.

    The chi momentum is given in the wall frame and
    boosted to the plasma frame with v_p. The integral over p2 is done
    in the plasma frame.

    Parameters
    ----------
    pxy : np.float
        Transverse momentum of chi (same in wall and plasma frames).
    p2 : np.float
        Momentum of particle 2, chi, in the plasma frame.
    pz : np.float
        z momentum of chi in the wall frame.
    mchi : np.float
        chi mass at z.
    mphi : np.float
        phi mass.
    y : np.float
        Yukawa coupling.
    Temp1 : np.float
        Temperature in the distribution of chi. For I1 Tout is used, and
        for I2 T(z).
    Temp2 : np.float
        Temperature in the distribution of particle 2, T(z).
    Tout : np.float
        Plasma temperature outside the bubble (in Liouville factor).
    v_p : np.float
        Plasma velocity in the wall frame.

    Returns
    -------
    np.float
        Integrand value.
    """

    gamma = 1/np.sqrt(1 - v_p**2)

    E1 = np.sqrt(pxy**2 + pz**2 + mchi**2)
    pz_plasma = gamma * (pz - v_p * E1)
    E1_plasma = gamma * (E1 - v_p * pz)

    sp = 2 * (
        mchi**2
        + np.sqrt(mchi**2 + p2**2) * np.sqrt(mchi**2 + pxy**2 + pz_plasma**2)
        + p2 * np.sqrt(pxy**2 + pz_plasma**2)
    )
    sm = 2 * (
        mchi**2
        + np.sqrt(mchi**2 + p2**2) * np.sqrt(mchi**2 + pxy**2 + pz_plasma**2)
        - p2 * np.sqrt(pxy**2 + pz_plasma**2)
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
        Temp2 / np.sqrt(pxy**2 + pz_plasma**2)
        * np.exp(
            - E1_plasma / Temp1
            - np.sqrt(p2**2 + mchi**2) / Temp2
            + gamma * np.sqrt(pz**2 + mchi**2) / Tout  # from Liouville
        )
        * pxy
    ) * (
        p2 / np.sqrt(mchi**2 + p2**2) * (Gp - Gm)
        + np.sqrt(pxy**2 + pz_plasma**2) / E1_plasma * (Gp + Gm)
    ) * gamma * (1 - v_p * pz / E1)

    return Integrand / (4 * (2*np.pi)**3)


@numba.njit
def G_khikhibar_khikhibar(s, mchi, mphi, y):
    """
    G = sigma*F for the process chi chibar -> chi chibar (channel "1"),
    i.e. the cross section times the flux factor as a function of the
    Mandelstam s. Calculated in Mathematica.

    Used when mphi <= 2 mchi. For mphi > 2 mchi the
    s-channel phi can go on shell and G_khikhibar_khikhibar_reg is used.

    Parameters
    ----------
    s : np.float
        Mandelstam s, s > 4 mchi^2.
    mchi : np.float
        chi mass.
    mphi : np.float
        phi mass.
    y : np.float
        Yukawa coupling.

    Returns
    -------
    G : np.float
        sigma*F at s.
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
    """
    Regulated G = sigma*F for the process khi khibar -> khi khibar
    (channel "1"), as a function of the Mandelstam s. Calculated in
    Mathematica.

    Used when mphi > 2 mchi, where the phi propagator can go on shell.
    The pole is regulated by epsilon = mphi * Gamma, with 
    Gamma being the phi -> khi khibar decay rate.

    Parameters
    ----------
    s : np.float
        Mandelstam s, s > 4 mchi^2.
    mchi : np.float
        chi mass.
    mphi : np.float
        phi mass (mediator).
    y : np.float
        Yukawa coupling.
    eps : np.float
        epsilon, regulator of the propagator pole.

    Returns
    -------
    G : np.float
        sigma*F at s.
    """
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
def I_khikhibar_khikhibar(pxy, p2, pz, mchi, mphi, y, Temp1, Temp2, Tout, v_p):
    """
    Integrand I(z, pz; T1, T(z)) of the collision term for the process
    khi khibar -> khi khibar (channel "1"), integrated over pxy and p2
    with dblquad in integrate_2D.

    The chi momentum is given in the wall frame and
    boosted to the plasma frame with v_p. The integral over p2 is done
    in the plasma frame.

    When mphi > 2 mchi the regulated G_khikhibar_khikhibar_reg is used,
    with epsilon = mphi * Gamma and Gamma the phi -> khi khibar decay
    rate. Otherwise G_khikhibar_khikhibar is used.

    Parameters
    ----------
    pxy : np.float
        Transverse momentum of chi (same in wall and plasma frames).
    p2 : np.float
        Momentum of particle 2, chibar, in the plasma frame.
    pz : np.float
        z momentum of chi in the wall frame.
    mchi : np.float
        chi mass at z.
    mphi : np.float
        phi mass.
    y : np.float
        Yukawa coupling.
    Temp1 : np.float
        Temperature in the distribution of chi. For I1 Tout is used, and
        for I2 T(z).
    Temp2 : np.float
        Temperature in the distribution of particle 2, T(z).
    Tout : np.float
        Plasma temperature outside the bubble (in Liouville factor).
    v_p : np.float
        Plasma velocity in the wall frame.

    Returns
    -------
    np.float
        Integrand value.
    """

    gamma = 1/np.sqrt(1 - v_p**2)

    E1 = np.sqrt(pxy**2 + pz**2 + mchi**2)
    pz_plasma = gamma * (pz - v_p * E1)
    E1_plasma = gamma * (E1 - v_p * pz)

    sp = 2 * (
        mchi**2
        + np.sqrt(mchi**2 + p2**2) * np.sqrt(mchi**2 + pxy**2 + pz_plasma**2)
        + p2 * np.sqrt(pxy**2 + pz_plasma**2)
    )
    sm = 2 * (
        mchi**2
        + np.sqrt(mchi**2 + p2**2) * np.sqrt(mchi**2 + pxy**2 + pz_plasma**2)
        - p2 * np.sqrt(pxy**2 + pz_plasma**2)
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

    Integrand = (
        Temp2 / np.sqrt(pxy**2 + pz_plasma**2)
        * np.exp(
            - E1_plasma / Temp1
            - np.sqrt(p2**2 + mchi**2) / Temp2
            + gamma * np.sqrt(pz**2 + mchi**2) / Tout  # from Liouville
        )
        * pxy
    ) * (
        p2 / np.sqrt(mchi**2 + p2**2) * (Gp - Gm)
        + np.sqrt(pxy**2 + pz_plasma**2) / E1_plasma * (Gp + Gm)
    ) * gamma * (1 - v_p * pz / E1)

    return Integrand / (4 * (2*np.pi)**3)


@numba.njit
def G_khiphi_khiphi(s, mchi, mphi, y):
    """
    G = sigma*F for the process khi phi -> khi phi (channel "2"),
    i.e. the cross section times the flux factor as a function of the
    Mandelstam s. Calculated in Mathematica.

    Unregulated version, used when mphi <= 2 mchi. For mphi > 2 mchi
    G_khiphi_khiphi_reg is used.

    Parameters
    ----------
    s : np.float
        Mandelstam s, s > (mchi + mphi)^2.
    mchi : np.float
        chi mass.
    mphi : np.float
        phi mass.
    y : np.float
        Yukawa coupling.

    Returns
    -------
    G : np.float
        sigma*F at s.
    """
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
    """
    Regulated G = sigma*F for the process khi phi -> khi phi (channel "2"),
    as a function of the Mandelstam s. Calculated in Mathematica.

    Used when mphi > 2 mchi, where the chi propagator can go on shell.
    The pole is regulated by epsilon, which I_khiphi_khiphi sets to
    p0 * Gamma, with p0 = (mchi^2 - mphi^2)/sqrt(s) and Gamma the
    phi -> khi khibar decay rate.

    Parameters
    ----------
    s : np.float
        Mandelstam s, s > (mchi + mphi)^2.
    mchi : np.float
        chi mass.
    mphi : np.float
        phi mass.
    y : np.float
        Yukawa coupling.
    eps : np.float
        epsilon, regulator of the propagator pole.

    Returns
    -------
    G : np.float
        sigma*F at s.
    """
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
def I_khiphi_khiphi(pxy, p2, pz, mchi, mphi, y, Temp1, Temp2, Tout, v_p):
    """
    Integrand I(z, pz; T1, T(z)) of the collision term for the process
    khi phi -> khi phi (channel "2"), integrated over pxy and p2
    with dblquad in integrate_2D.

    The chi momentum is given in the wall frame and
    boosted to the plasma frame with v_p. The integral over p2 is done
    in the plasma frame.

    When mphi > 2 mchi the regulated G_khiphi_khiphi_reg is used,
    with epsilon = p0 * Gamma, p0 = (mchi^2 - mphi^2)/sqrt(s) and Gamma
    the phi -> khi khibar decay rate. Otherwise G_khiphi_khiphi is used.

    Parameters
    ----------
    pxy : np.float
        Transverse momentum of chi (same in wall and plasma frames).
    p2 : np.float
        Momentum of particle 2, phi, in the plasma frame.
    pz : np.float
        z momentum of chi in the wall frame.
    mchi : np.float
        chi mass at z.
    mphi : np.float
        phi mass.
    y : np.float
        Yukawa coupling.
    Temp1 : np.float
        Temperature in the distribution of chi. For I1 Tout is used, and
        for I2 T(z).
    Temp2 : np.float
        Temperature in the distribution of particle 2, T(z).
    Tout : np.float
        Plasma temperature outside the bubble (in Liouville factor).
    v_p : np.float
        Plasma velocity in the wall frame.

    Returns
    -------
    np.float
        Integrand value.
    """

    gamma = 1/np.sqrt(1 - v_p**2)

    E1 = np.sqrt(pxy**2 + pz**2 + mchi**2)
    pz_plasma = gamma * (pz - v_p * E1)
    E1_plasma = gamma * (E1 - v_p * pz)

    sp = (
        mchi**2
        + mphi**2
        + 2 * np.sqrt(mphi**2 + p2**2) * np.sqrt(mchi**2 + pxy**2 + pz_plasma**2)
        + 2 * p2 * np.sqrt(pxy**2 + pz_plasma**2)
    )
    sm = (
        mchi**2
        + mphi**2
        + 2 * np.sqrt(mphi**2 + p2**2) * np.sqrt(mchi**2 + pxy**2 + pz_plasma**2)
        - 2 * p2 * np.sqrt(pxy**2 + pz_plasma**2)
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
        Temp2 / np.sqrt(pxy**2 + pz_plasma**2)
        * np.exp(
            - E1_plasma / Temp1
            - np.sqrt(p2**2 + mphi**2) / Temp2
            + gamma * np.sqrt(pz**2 + mchi**2) / Tout  # from Liouville
        )
        * pxy
    ) * (
        p2 / np.sqrt(mphi**2 + p2**2) * (Gp - Gm)
        + np.sqrt(pxy**2 + pz_plasma**2) / E1_plasma * (Gp + Gm)
    ) * gamma * (1 - v_p * pz / E1)

    return Integrand / (4 * (2*np.pi)**3)


def interpolate_I(z, p, Int):
    """
    Interpolates a function in (z, p_z) space.

    Parameters
    ----------
    z : array
        z grid.
    p : array
        pz grid in the wall frame.
    Int : array
        Function values on the grid, shape (len(z), len(p)).

    Returns
    -------
    I_func : RegularGridInterpolator
        Interpolated function, called as I_func((z, pz)).
    """
    I_func = RegularGridInterpolator((z, p), Int, method="slinear",
                                     bounds_error=False, fill_value=None)
    return I_func


def integrate_2D(Int, z, pz, m_chi_in, mphi, y, Tin, Tout, Tn, pxy_max, p2_max, v_p):
    """
    Integrates the collision integrand Int over pxy and p2 with dblquad
    at each point of the (z, pz) grid, giving the collision terms I1 and I2.
    Variable pz is in the wall frame and p2 in the plasma frame.

    I1 uses Temp1 = Tout, I2 uses Temp1 = T(z). Temp2 = T(z) in both. pz is symmetric
    around 0 so only the  first half of the pz grid is integrated and the result is 
    mirrored to the second half.

    Parameters
    ----------
    Int : callable
        Integrand, one of the I_* functions.
    z : array
        z grid.
    pz : array
        pz grid in the wall frame, symmetric around 0.
    m_chi_in : np.float
        DM mass inside a bubble in the true vacuum.
    mphi : np.float
        phi mass.
    y : np.float
        Yukawa coupling.
    Tin : np.float
        Plasma temperature inside the bubble.
    Tout : np.float
        Plasma temperature outside the bubble.
    Tn : np.float
        Nucleation temperature (for wall width).
    pxy_max : np.float
        Upper limit of the pxy integral.
    p2_max : np.float
        Upper limit of the p2 integral (plasma frame).
    v_p : np.float
        Plasma velocity in the wall frame.

    Returns
    -------
    res1 : array
        I1 on the grid, shape (len(z), len(pz)).
    res2 : array
        I2 on the grid, shape (len(z), len(pz)).
    z : array
        z grid (unchanged).
    pz : array
        pz grid (unchanged).
    """
    Nz = len(z)
    Np = len(pz)
    res1 = np.zeros((Nz, Np))
    res2 = np.zeros((Nz, Np))

    pxylim = (0, pxy_max)
    p2lim = (0, p2_max)

    for i, z_i in enumerate(z):
        print(z_i)
        T = Temperature(z_i, Tin, Tout, Tn)
        m_chi = mass_chi(z_i, m_chi_in, Tn)
        for j, pz_j in enumerate(pz):
            # pz has mirror symmetry around 0
            if j > len(pz)/2:
                continue
            res1[i, j] = dblquad(Int,
                                p2lim[0], p2lim[1],
                                pxylim[0], pxylim[1],
                                args=(pz_j, m_chi, mphi, y, Tout, T, Tout, v_p))[0]
            res2[i, j] = dblquad(Int,
                                p2lim[0], p2lim[1],
                                pxylim[0], pxylim[1],
                                args=(pz_j, m_chi, mphi, y, T, T, Tout, v_p))[0]
            if j < len(pz)/2:
                res1[i, -j-1] = res1[i, j]
                res2[i, -j-1] = res2[i, j]

    return res1, res2, z, pz


def interpolate_A_in(A_end, p_list):
    """
    Interpolates A inside the bubble as a function of pz.

    Parameters
    ----------
    A_end : array
        A inside the bubble at the momenta p_list.
    p_list : array
        pz values.

    Returns
    -------
    A_interp : interp1d
        A(pz).
    """
    A_interp = interp1d(p_list, A_end,
                        kind='quadratic', fill_value='extrapolate')
    return A_interp


def f_chi_pz(pz, A_end, mchi, T, v_p):
    r"""
    f_chi = A(pz) exp(-gamma (E - v_p pz)/T) integrated over p_perp
    (factor 2 pi taken into account in number_density). The p_perp
    integral of the boosted Boltzmann factor is done analytically, giving
    exp(gamma (v_p pz - E_pz)/T) T/gamma^2 (T + gamma E_pz),
    with E_pz = sqrt(mchi^2 + pz^2).

    Parameters
    ----------
    pz : np.float
        z momentum of chi in the wall frame.
    A_end : callable
        A(pz) inside the bubble.
    mchi : np.float
        chi mass.
    T : np.float
        Plasma temperature.
    v_p : np.float
        Plasma velocity in the wall frame.

    Returns
    -------
    np.float
        Integrand value.
    """
    gamma = 1/np.sqrt(1 - v_p**2)

    return np.exp(gamma*(v_p*pz - np.sqrt(mchi**2 + pz**2))/T) * A_end(pz) * T / gamma**2 * (T + gamma * np.sqrt(mchi**2 + pz**2))


def number_density(A_end, pz_list, g, m_chi, Temp, v_p):
    r"""
    Number density of chi inside the bubble,
    n = g/(2 pi)^3 * integral d^3p f_chi.

    The p_perp integral is done analytically in f_chi_pz. The pz integral runs
    over 0 < pz < 200 Temp and is multiplied by 2 to account for negative pz.

    Parameters
    ----------
    A_end : array
        A inside the bubble at the momenta pz_list.
    pz_list : array
        pz values in the wall frame.
    g : np.float
        Number of internal degrees of freedom of chi.
    m_chi : np.float
        chi mass.
    Temp : np.float
        Plasma temperature.
    v_p : np.float
        Plasma velocity in the wall frame.

    Returns
    -------
    n : np.float
        Number density of chi.
    """

    interp_A = interpolate_A_in(A_end, pz_list)

    pzlim = (0, Temp*200)  # multiplying by 2 later to get the negative pz

    n = 2 * g / (2*np.pi)**2 * quad(
        f_chi_pz,
        pzlim[0], pzlim[1],
        args=(interp_A, m_chi, Temp, v_p)
        )[0]
    return n


def DM_abundance(n, m_chi, Temp):
    """
    DM relic abundance Omega h^2 today from the number density n at
    temperature Temp.

    n is redshifted to today, n0 = n * g_star_0 T0^3 / (g_star Temp^3).
    Omega h^2 = m_chi n0 / (rho_c / h^2).
    Using conversion 1 GeV = 5.06e13 cm^-1.

    Parameters
    ----------
    n : np.float
        Number density of DM at Temp, in GeV^3.
    m_chi : np.float
        DM mass, in GeV.
    Temp : np.float
        Temperature at which n is given, in GeV.

    Returns
    -------
    DM : np.float
        Omega h^2.
    """
    T0 = 2.35 * 10**-13  # temperature today
    g_star = 100  # degrees of freedom at phase transition
    g_star_0 = 3.9  # degrees of treedom today
    rho_c = 1.054 * 10**(-5)  # critical density (units of GeV/cm^3)
    n0 = n * g_star_0 * T0**3 / (g_star * Temp**3)
    DM = m_chi * n0 * (5.06*10**13)**3 / rho_c
    return DM


def plot_A(A_sols_in, A_sols_out, z_sols_in, z_sols_out, p_sols_in, p_sols_out, plot_trajectories=False):
    """
    Plots A in (z, pz) space as points along the particle paths.
    Saves the figure to A_in_curves.png and A_in_curves.pdf and shows it.

    Parameters
    ----------
    A_sols_in : array
        A along the paths starting outside the bubble.
    A_sols_out : array
        A along the paths starting inside the bubble.
    z_sols_in : array
        z locations of the paths starting outside the bubble.
    z_sols_out : array
        z locations of the paths starting inside the bubble.
    p_sols_in : array
        pz locations of the paths starting outside the bubble.
    p_sols_out : array
        pz locations of the paths starting inside the bubble.
    plot_trajectories : boolean
        If True, draws a few example paths as black curves on top.
        The indices for the shown paths should be chosen by hand and 
        the code may crash if the index is outside of the array.
    """
    Amax = np.amax([A_sols_in.max(), A_sols_out.max()])
    # colour range starts slightly below 1 (or below the smallest A, if A < 1)
    # so that A = 1 does not sit at the edge and Amax = 1 does not divide by zero
    Amin = min(A_sols_in.min(), A_sols_out.min(), 1)
    A_lo = Amin - 0.01 * max(Amax - Amin, 1)
    A_range = Amax - A_lo

    for i in range(len(z_sols_in)):
        plt.scatter(z_sols_in[i], p_sols_in[i], s=20*10, c=cm.viridis((A_sols_in[i]-A_lo)/A_range))
        # plt.scatter(z_sols_in[i], p_sols_in[i], s=20*10, c=cm.viridis(np.abs((np.log10(A_sols_in[i])-1)/(np.log10(Amax)-1))))

    for i in range(len(z_sols_out)):
        plt.scatter(z_sols_out[len(z_sols_out)-1-i], p_sols_out[len(z_sols_out)-1-i],s=20*10, c=cm.viridis((A_sols_out[len(z_sols_out)-1-i]-A_lo)/A_range))
        # plt.scatter(z_sols_out[len(z_sols_out)-1-i], p_sols_out[len(z_sols_out)-1-i], s=20*10, c=cm.viridis(np.abs((np.log10(A_sols_out[len(z_sols_out)-1-i])-1)/(np.log10(Amax)-1))))

    cb = plt.colorbar()
    ticks = cb.get_ticks()
    cb.set_ticks(ticks, labels=np.round(ticks*A_range+A_lo, 4))
    cb.set_label("A", fontsize=14, rotation=0)
    plt.xlabel("$z$", fontsize=14)
    yl = plt.ylabel("$p_z$", fontsize=14)
    yl.set_rotation(0)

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

    plt.savefig("A_in_curves.png")
    plt.savefig("A_in_curves.pdf")
    plt.show()


def dm_abundance(Tin, Tout, Tn, Tend, m_chi_in, m_phi, v_p, g, y, zmax, pmax, channels=None):
    """
    Calculates the DM abundance from filtering at the wall.

    Solves the particle paths through the wall, integrates
    the collision terms of the chosen channels on a grid,
    interpolates them, solves A and from A inside the bubble computes the number density
    and the DM relic abundance.

    Parameters
    ----------
    Tin : np.float
        Plasma temperature inside the bubble.
    Tout : np.float
        Plasma temperature outside the bubble.
    Tn : np.float
        Nucleation temperature.
    Tend : np.float
        Temperature after transition, at which the abundance is
        redshifted to today.
    m_chi_in : np.float
        DM mass inside a bubble in the true vacuum.
    m_phi : np.float
        phi mass.
    v_p : np.float
        Plasma velocity in the wall frame.
    g : np.float
        Number of degrees of freedom of chi.
    y : np.float
        Yukawa coupling.
    zmax : np.float
        Range in z, from -zmax to zmax.
    pmax : np.float
        Range in pz, from -pmax to pmax.
    channels : str or None
        Collision channels to include, e.g. "14":
        "1" chi chibar -> chi chibar,
        "2" chi phi -> chi phi,
        "3" chi chi -> chi chi,
        "4" chi chibar -> phi phi.
        None switches collisions off.

    Returns
    -------
    dm : np.float
        Omega h^2.
    channels : str or None
        The channels used.
    n_chi_and_chibar : np.float
        Number density of chi and chibar inside the bubble.
    """

    pxy_max = 50*Tn
    p2_max = 50*Tn
    z_inf = zmax

    z_sols_in, p_sols_in, z_sols_out, p_sols_out, lam, lam_out = lambda_sols(zmax, pmax, m_chi_in, Tn, z_inf, plot=False)

    # calculating integrals for collision terms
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
            res_khikhibar_khikhibar, res_khikhibar_khikhibar2, z, pz = integrate_2D(I_khikhibar_khikhibar, z, pz, m_chi_in, m_phi, y, Tin, Tout, Tn, pxy_max, p2_max, v_p)
            print(time.time()-t1)
            res1 += res_khikhibar_khikhibar
            res2 += res_khikhibar_khikhibar2
            # plt.imshow(res_khikhibar_khikhibar)
            # plt.show()
        if "2" in channels:
            print("chi phi -> chi phi")
            t1 = time.time()
            res_khiphi_khiphi, res_khiphi_khiphi2, z, pz = integrate_2D(I_khiphi_khiphi, z, pz, m_chi_in, m_phi, y, Tin, Tout, Tn, pxy_max, p2_max, v_p)
            print(time.time()-t1)
            res1 += res_khiphi_khiphi
            res2 += res_khiphi_khiphi2
            # plt.imshow(res_khiphi_khiphi)
            # plt.show()
        if "3" in channels:
            print("chi chi -> chi chi")
            t1 = time.time()
            res_khikhi_khikhi, res_khikhi_khikhi2, z, pz = integrate_2D(I_khikhi_khikhi, z, pz, m_chi_in, m_phi, y, Tin, Tout, Tn, pxy_max, p2_max, v_p)
            print(time.time()-t1)
            res1 += res_khikhi_khikhi
            res2 += res_khikhi_khikhi2
            # plt.imshow(res_khikhi_khikhi)
            # plt.show()
        if "4" in channels:
            print("chi chibar -> phi phi")
            t1 = time.time()
            res_khikhibar_phiphi, res_khikhibar_phiphi2, z, pz = integrate_2D(I_khikhibar_phiphi, z, pz, m_chi_in, m_phi, y, Tin, Tout, Tn, pxy_max, p2_max, v_p)
            print(time.time()-t1)
            res1 += res_khikhibar_phiphi
            res2 += res_khikhibar_phiphi2
            # plt.imshow(res_khikhibar_phiphi)
            # plt.show()

    I_f = interpolate_I(z, pz, res1)
    I_f2 = interpolate_I(z, pz, res2)

    # z = np.linspace(-zmax, zmax, 101)
    # pz = np.linspace(-pmax, pmax, 101)
    # pz_mesh, z_mesh = np.meshgrid(pz, z)
    # print(I_f((-zmax, -pmax)))
    # plt.imshow(I_f((z_mesh, pz_mesh)))
    # plt.show()

    A_sols_in, A_sols_out = solve_A(z_sols_in, p_sols_in, z_sols_out, p_sols_out, I_f, I_f2, lam, lam_out, zmax, m_chi_in, Tout, Tn, v_p, g)

    # plot_A(A_sols_in, A_sols_out, z_sols_in, z_sols_out, p_sols_in, p_sols_out, False)

    # pz_inonly = p_sols_in[:len(p_sols_out), -1, ]
    # A_inonly = A_sols_in[:len(p_sols_out), -1]

    pz_endlist = p_sols_out[:, 0]
    A_endlist = A_sols_out[:, 0]

    # pz_inall = np.append(pz_endlist, pz_inonly[::-1])
    # A_inall = np.append(A_endlist, A_inonly[::-1])

    # plt.plot(pz_inall, A_inall)
    # plt.show()

    # plt.plot(-pz_endlist, interpolate_A_in(A_endlist, -pz_endlist)

    # plt.plot(-pz_endlist, A_endlist)
    # plt.show()

    n_chi = number_density(A_endlist, -pz_endlist, g, m_chi_in, Tout, v_p)
    print("nchi", n_chi)

    n_chi_and_chibar = n_chi*2

    dm = DM_abundance(n_chi_and_chibar, m_chi_in, Tend)
    print("dm", dm)

    return dm, channels, n_chi_and_chibar


def DM_bubble_droplet_comparison(model, m_chi_in, Temp_scale, v_wall, alpha_n, g, y, T_crit_frac=None, channels=None, frac_b=0.5):
    """
    Calculates the DM abundance from the bubble expansion stage and the
    droplet stage, and combines them as
    DM_total = frac_b * DM_bub + (1 - frac_b) * DM_drop.

    The temperatures and plasma velocity are found with PTtools.
    Uses m_phi = Tn.

    Parameters
    ----------
    model : pttools.models.Model
        PTtools model.
    m_chi_in : np.float
        DM mass inside a bubble in the true vacuum.
    Temp_scale : np.float
        Nucleation temperature in GeV.
    v_wall : np.float
        Wall velocity of the expanding bubble.
    alpha_n : np.float
        Transition strength at nucleation.
    g : np.float
        Degrees of freedom of chi.
    y : np.float
        Yukawa coupling.
    T_crit_frac : np.float or None
        If given, the temperature outside the droplet is set to
        T_crit_frac * T_crit instead of the PTtools value.
    channels : str or None
        Collision channels passed to dm_abundance, e.g. "14".
        None switches collisions off.
    frac_b : np.float
        Weight of the bubble expansion stage in DM_total.

    Returns
    -------
    DM_total : np.float
        Combined Omega h^2.
    DM_bub : np.float
        Omega h^2 from the bubble expansion stage.
    DM_drop : np.float
        Omega h^2 from the droplet stage.
    channels : str or None
        The channels used.
    """

    Tin, Tout, Tn, T_crit, v_p, Tout_d, Tin_d, Tend = find_T_vp_from_bubble(model, v_wall, alpha_n, Temp_scale)
    print(Tin, Tout, Tn, T_crit, Tout_d, v_p)
    zmax = 0.5 / Tn
    pmax = 80 * Tn
    m_phi = Tn

    if T_crit_frac is not None:
        print("fraction increase", T_crit*T_crit_frac/Tout_d)
        Tout_d = T_crit*T_crit_frac

    print("Tcrit_frac", T_crit_frac)

    # DM from bubbles
    DM_bub, channels, nchi = dm_abundance(Tin, Tout, Tn, Tend, m_chi_in, m_phi, v_p, g, y, zmax, pmax, channels)
    # DM from droplets
    DM_drop, channels, nchi = dm_abundance(Tin_d, Tout_d, Tn, Tend, m_chi_in, m_phi, v_p, g, y, zmax, pmax, channels)

    print("Tin", Tin, "Tout", Tout, "Tnuc", Tn, "Tcrit", T_crit, "Tin_d", Tin_d, "Tout_d", Tout_d)
    print("v plasma", v_p)
    print("dm from bubbles", DM_bub)
    print("dm from droplets", DM_drop)
    DM_total = frac_b * DM_bub + (1-frac_b) * DM_drop
    print("dm total", DM_total)
    print("dmD/dmB", DM_drop/DM_bub)
    return DM_total, DM_bub, DM_drop, channels
