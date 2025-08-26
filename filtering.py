import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d, RegularGridInterpolator, interp2d, LinearNDInterpolator, CloughTocher2DInterpolator
from scipy.integrate import odeint, tplquad, dblquad, quad
from matplotlib import cm
import time


def mass_chi(z, m_chi_in, Temp):
    """
    chi mass in the wall (function of z)
    """
    return m_chi_in * (1 + np.tanh(12*z*Temp))/2


def derivativez_mass_chi(z, m_chi_in, Temp):
    """
    d/dz chi mass (function of z)
    """
    return 6 * m_chi_in * Temp * (1/np.cosh(12*z*Temp))**2


def dYdlambda(Y, lam, m_chi_in, Temp):
    """
    sets up the the differential equation so they can be solved by odeint
    """
    z, p = Y
    return [p,
            - mass_chi(z, m_chi_in, Temp) * derivativez_mass_chi(z, m_chi_in, Temp)]


def lambda_sols(zmax, pmax, m_chi_in, Temp, z_inf, plot=True):
    N_lam = 1001
    N_curves_in = 50

    lam_in = np.zeros((N_curves_in, N_lam))
    p_sols_in = np.zeros((N_curves_in, N_lam))
    z_sols_in = np.zeros((N_curves_in, N_lam))

    lam_out = np.zeros((N_curves_in, N_lam))
    p_sols_out = np.zeros((N_curves_in, N_lam))
    z_sols_out = np.zeros((N_curves_in, N_lam))

    lam_try = np.linspace(0, zmax*10**-4, N_lam)

    p0_in = np.linspace(pmax/80, pmax, N_curves_in)[::-1]

    for index, p0 in enumerate(-p0_in):

        # if p0 == 0:
        #     continue

        z0 = zmax

        # i_at_z = (np.abs(z_sols_in[index] - z_inf)).argmin()
        # p0 = -p_sols_in[index, 0]

        lam_out[index] = lam_try
        while True:
            sol = odeint(dYdlambda, (z_inf, p0), lam_out[index], args=(m_chi_in, Temp))
            z_last = sol[-1, 0]
            if z_last <= -zmax and z_last >= -zmax*1.2:
                break
            elif z_last > -zmax:
                lam_out[index] *= 5
            else:
                lam_out[index] /= 1.2

        z_sols_out[index, :] = sol[:, 0]
        p_sols_out[index, :] = sol[:, 1]

        if plot:
            plt.plot(sol[:, 0], sol[:, 1])

    for index in range(N_curves_in):

        lam_in[index] = lam_out[index]

        z0 = -zmax
        i_at_z = -1  # (np.abs(z_sols_out[index] + z_inf)).argmin()
        p0 = -p_sols_out[index, i_at_z]

        sol = odeint(dYdlambda, (z0, p0), lam_in[index], args=(m_chi_in, Temp))

        z_sols_in[index, :] = sol[:, 0]
        p_sols_in[index, :] = sol[:, 1]

        if plot:
            plt.plot(sol[:, 0], sol[:, 1])

    pmid = p_sols_in[-1, 0]
    print(pmid)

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
            sol = odeint(dYdlambda, (z_0, p0), lam_inout[index], args=(m_chi_in, Temp))
            z_last = sol[-1, 0]
            if z_last <= -zmax and z_last >= -zmax*1.2:
                break
            elif z_last < -zmax*1.2 or z_last > zmax:
                lam_inout[index] /= 1.2
            else:
                lam_inout[index] *= 5

        z_sols_inout[index, :] = sol[:, 0]
        p_sols_inout[index, :] = sol[:, 1]

        if plot:
            plt.plot(sol[:, 0], sol[:, 1])

    if plot:
        plt.xlim(-z_inf*1.4, z_inf*1.4)
        # plt.ylim(-100,100)
        plt.savefig("lambda_sols.png")
        plt.show()
    
    # p_sols_in = p_sols_in[:, ::-1]
    # z_sols_in = z_sols_in[:, ::-1]

    # lam = np.vstack((lam_in[:, ::-1], lam_inout))
    lam = np.vstack((lam_in, lam_inout))
    z_sols_in = np.vstack((z_sols_in, z_sols_inout))
    p_sols_in = np.vstack((p_sols_in, p_sols_inout))

    return z_sols_in, p_sols_in, z_sols_out, p_sols_out, lam


def lambda_sols_m32GeV(zmax, pmax, m_chi_in, Temp, z_inf, plot=True):

    N_lam = 1001
    N_curves_in = 50

    lam_in = np.zeros((N_curves_in, N_lam))
    p_sols_in = np.zeros((N_curves_in, N_lam))
    z_sols_in = np.zeros((N_curves_in, N_lam))

    lam_out = np.zeros((N_curves_in, N_lam))
    p_sols_out = np.zeros((N_curves_in, N_lam))
    z_sols_out = np.zeros((N_curves_in, N_lam))

    lam_try = np.linspace(0, 0.0000005, N_lam)

    p0_in = np.linspace(pmax/80, pmax, N_curves_in)[::-1]

    for index, p0 in enumerate(-p0_in):

        # if p0 == 0:
        #     continue

        lam_out[index] = lam_try*0.5/((N_curves_in-index)**(2/3))

        # lam_out[index] = lam_try*500000/((N_curves_in-index)**(2/3))

        # lam_out[index] = lam_try*0.3/((N_curves_in-index)**(2/3))

        if (-p0 < 6000):
            lam_out[index] = lam_out[index]*1.3

        z0 = zmax

        # i_at_z = (np.abs(z_sols_in[index] - z_inf)).argmin()
        # p0 = -p_sols_in[index, 0]

        sol = odeint(dYdlambda, (z_inf, p0), lam_out[index], args=(m_chi_in, Temp))

        z_sols_out[index, :] = sol[:, 0]
        p_sols_out[index, :] = sol[:, 1]

        if plot:
            plt.plot(sol[:, 0], sol[:, 1])

    for index in range(N_curves_in):

        lam_in[index] = lam_out[index]

        z0 = -zmax
        i_at_z = -1  # (np.abs(z_sols_out[index] + z_inf)).argmin()
        p0 = -p_sols_out[index, i_at_z]

        sol = odeint(dYdlambda, (z0, p0), lam_in[index], args=(m_chi_in, Temp))

        z_sols_in[index, :] = sol[:, 0]
        p_sols_in[index, :] = sol[:, 1]

        if plot:
            plt.plot(sol[:, 0], sol[:, 1])

    pmid = p_sols_in[-1, 0]
    print(pmid)

    N_curves_inout = 30
    lam_inout = np.zeros((N_curves_inout, N_lam))
    p_sols_inout = np.zeros((N_curves_inout, N_lam))
    z_sols_inout = np.zeros((N_curves_inout, N_lam))
    p0_inout = np.linspace(0, pmid, N_curves_inout+2)[::-1]

    for index, p0 in enumerate(p0_inout[1:-1]):

        if p0 == 0:
            continue

        lam_inout[index] = lam_try*4*0.9/(N_curves_inout-index)

        # lam_inout[index] = lam_try*1000000/(N_curves_inout-index)

        # lam_inout[index] = lam_try*2/(N_curves_inout-index)  

        z0 = -zmax

        sol = odeint(dYdlambda, (z0, p0), lam_inout[index], args=(m_chi_in, Temp))

        z_sols_inout[index, :] = sol[:, 0]
        p_sols_inout[index, :] = sol[:, 1]

        if plot:
            plt.plot(sol[:, 0], sol[:, 1])

    if plot:
        plt.xlim(-zmax*10, zmax*10)
        # plt.ylim(-100,100)
        plt.savefig("lambda_sols.png")
        plt.show()

    # p_sols_in = p_sols_in[:, ::-1]
    # z_sols_in = z_sols_in[:, ::-1]

    # lam = np.vstack((lam_in[:, ::-1], lam_inout))
    lam = np.vstack((lam_in, lam_inout))
    z_sols_in = np.vstack((z_sols_in, z_sols_inout))
    p_sols_in = np.vstack((p_sols_in, p_sols_inout))

    return z_sols_in, p_sols_in, z_sols_out, p_sols_out, lam


def lambda_sols2(zmax, pmax, m_chi_in, Temp, z_inf):

    N_lam = 1001
    N_curves_in = 16

    lam_in = np.zeros((N_curves_in, N_lam))
    p_sols_in = np.zeros((N_curves_in, N_lam))
    z_sols_in = np.zeros((N_curves_in, N_lam))

    lam_try = np.linspace(0, 0.0000005, N_lam)

    p0_in = np.linspace(0, pmax, N_curves_in+1)[::-1]

    for index, p0 in enumerate(p0_in):

        if p0 == 0:
            continue

        lam_in[index] = (lam_try*0.2/((N_curves_in-index)**(2/3)))[::-1]

        z0 = zmax

        sol = odeint(dYdlambda, (z0, p0), lam_in[index], args=(m_chi_in, Temp))

        z_sols_in[index, :] = sol[:, 0]
        p_sols_in[index, :] = sol[:, 1]

        plt.plot(sol[:, 0], sol[:, 1])

    lam_out = np.zeros((N_curves_in, N_lam))
    p_sols_out = np.zeros((N_curves_in, N_lam))
    z_sols_out = np.zeros((N_curves_in, N_lam))

    for index, i in enumerate(range(N_curves_in)):

        lam_out[index] = lam_in[index, ::-1]

        z0 = zmax

        # i_at_z = (np.abs(z_sols_in[index] - z_inf)).argmin()
        p0 = -p_sols_in[index, 0]

        sol = odeint(dYdlambda, (z_inf, p0), lam_out[index], args=(m_chi_in, Temp))

        z_sols_out[index, :] = sol[:, 0]
        p_sols_out[index, :] = sol[:, 1]

        plt.plot(sol[:, 0], sol[:, 1])

    pmid = p_sols_in[-1, -1]
    print(pmid)

    N_curves_inout = 8
    lam_inout = np.zeros((N_curves_inout, N_lam))
    p_sols_inout = np.zeros((N_curves_inout, N_lam))
    z_sols_inout = np.zeros((N_curves_inout, N_lam))
    p0_inout = np.linspace(0, pmid, N_curves_inout+2)[::-1]

    for index, p0 in enumerate(p0_inout[1:-1]):

        if p0 == 0:
            continue

        lam_inout[index] = lam_try*0.9/(N_curves_inout-index)

        z0 = -zmax

        sol = odeint(dYdlambda, (z0, p0), lam_inout[index], args=(m_chi_in, Temp))

        z_sols_inout[index, :] = sol[:, 0]
        p_sols_inout[index, :] = sol[:, 1]

        plt.plot(sol[:, 0], sol[:, 1])

    plt.xlim(-zmax*10, zmax*10)
    # plt.ylim(-100,100)
    plt.savefig("lambda_sols.png")
    plt.show()

    p_sols_in = p_sols_in[:, ::-1]
    z_sols_in = z_sols_in[:, ::-1]

    lam = np.vstack((lam_in[:, ::-1], lam_inout))
    z_sols_in = np.vstack((z_sols_in, z_sols_inout))
    p_sols_in = np.vstack((p_sols_in, p_sols_inout))

    return z_sols_in, p_sols_in, z_sols_out, p_sols_out, lam


def lambda_sols1(zmax, pmax, m_chi_in, Temp, z_inf):

    N_lam = 1001
    N_curves_in = 16

    lam_in = np.zeros((N_curves_in, N_lam))
    p_sols_in = np.zeros((N_curves_in, N_lam))
    z_sols_in = np.zeros((N_curves_in, N_lam))

    lam_try = np.linspace(0, 0.0000005, N_lam)

    i_pass = -1

    p0_in = np.linspace(0, pmax, N_curves_in+1)[::-1]

    for index, p0 in enumerate(p0_in):

        if p0 == 0:
            continue

        lam_in[index] = lam_try*0.7/(N_curves_in-index)

        z0 = -zmax

        sol = odeint(dYdlambda, (z0, p0), lam_in[index], args=(m_chi_in, Temp))

        z_sols_in[index, :] = sol[:, 0]
        p_sols_in[index, :] = sol[:, 1]

        if z_sols_in[index, -1] < 0 and i_pass == -1:
            i_pass = index

        plt.plot(sol[:, 0], sol[:, 1])

    lam_out = np.zeros((i_pass, N_lam))
    p_sols_out = np.zeros((i_pass, N_lam))
    z_sols_out = np.zeros((i_pass, N_lam))

    for index, i in enumerate(range(i_pass)):

        lam_out[index] = lam_in[index]

        z0 = zmax

        i_at_z = (np.abs(z_sols_in[index] - z_inf)).argmin()
        p0 = -p_sols_in[index, i_at_z]

        sol = odeint(dYdlambda, (z_inf, p0), lam_out[index], args=(m_chi_in, Temp))

        z_sols_out[index, :] = sol[:, 0]
        p_sols_out[index, :] = sol[:, 1]

        plt.plot(sol[:, 0], sol[:, 1])

    plt.xlim(-zmax*10, zmax*10)
    # plt.ylim(-100,100)
    plt.savefig("lambda_sols.png")
    plt.show()

    return z_sols_in, p_sols_in, z_sols_out, p_sols_out, lam_in


def dAdlambda(A, lam, m_chi_in, Temp, v_w, g, z_func, pz_func, I):
    dAdl = mass_chi(z_func(lam), m_chi_in, Temp) * (v_w/Temp) * derivativez_mass_chi(z_func(lam), m_chi_in, Temp) * A \
            - (A-1) * g/((2*np.pi)**2 * 2 * Temp) * I((z_func(lam), pz_func(lam))) * np.exp(-v_w*pz_func(lam)/Temp)

    return dAdl


def solve_A(z_sols_in, p_sols_in, z_sols_out, p_sols_out, I, lam_in, zmax, m_chi_in, Temp, v_w, g):

    A_sols_in = np.zeros((len(z_sols_in), len(lam_in[0])))
    for i in range(len(z_sols_in)):
        lam = lam_in[i]
        z = z_sols_in[i]
        # print("in", i)
        z_func = interp1d(lam, z, kind="quadratic", fill_value="extrapolate")
        pz_func = interp1d(lam, p_sols_in[i], kind="quadratic", fill_value="extrapolate")
        A0 = 1
        sol_A = odeint(dAdlambda, A0, lam, args=(m_chi_in, Temp, v_w, g, z_func, pz_func, I))
        # print(sol_A)
        A_sols_in[i] = sol_A[:, 0]

    A_sols_out = np.zeros((len(z_sols_out), len(lam_in[0])))
    for i in range(len(z_sols_out)):
        lam = lam_in[i]
        z = z_sols_out[i]
        # print("out", i)
        z_func = interp1d(lam, z, kind="quadratic", fill_value="extrapolate")
        pz_func = interp1d(lam, p_sols_out[i], kind="quadratic", fill_value="extrapolate")
        i_at_z = (np.abs(z_sols_in[i] - zmax)).argmin()
        A0 = A_sols_in[i, i_at_z]
        sol_A = odeint(dAdlambda, A0, lam, args=(m_chi_in, Temp, v_w, g, z_func, pz_func, I))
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
    if A==1:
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
        # * np.exp(-(p2**2)/(2 * mchi * Temp) + (-(pxy**2)) / (2*mchi*Temp))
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

    # Gm = G_khikhi_khikhi(sm, mchi, mphi, y)
    # Gp = G_khikhi_khikhi(sp, mchi, mphi, y)

    Integrand = (
        Temp / np.sqrt(pxy**2 + pz**2)
        # * np.exp(-(p2**2) / (2 * mchi * Temp) + (-(pxy**2)) / (2 * mchi * Temp))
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

    # Gm = G_khikhibar_khikhibar(sm, mchi, mphi, y)
    # Gp = G_khikhibar_khikhibar(sp, mchi, mphi, y)

    Integrand = (
        Temp / np.sqrt(pxy**2 + pz**2)
        # * np.exp(-(p2**2) / (2 * mchi * Temp) + (-(pxy**2)) / (2 * mchi * Temp))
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
                (- np.sqrt(pxy**2 + pz**2 + mchi**2)
                 - np.sqrt(p2**2 + mphi**2)
                 + np.sqrt(pz**2 + mchi**2)
                )/Temp
            )
        * pxy
    ) * (
        p2 / np.sqrt(mphi**2 + p2**2) * (Gp - Gm)
        + np.sqrt(pxy**2 + pz**2) / np.sqrt(mchi**2 + pxy**2 + pz**2) * (Gp + Gm)
    )

    return Integrand / (4 * (2*np.pi)**3)


def interpolate_I(z, p, Int):
    I_func = RegularGridInterpolator((z, p), Int, method="slinear", bounds_error=False, fill_value=None)
    return I_func


def integrate_2D(Int, zmax, pz_max, m_chi_in, mphi, y, Temp, pxy_max, p2_max):
    Nz = 11
    Np = 11
    z = np.linspace(-zmax, zmax, Nz)
    pz = np.linspace(-pz_max, pz_max, Np)
    res = np.zeros((Nz, Np))

    pxylim = (0, pxy_max)
    p2lim = (0, p2_max)

    for i, z_i in enumerate(z):
        print(z_i)
        m_chi = mass_chi(z_i, m_chi_in, Temp)
        for j, pz_j in enumerate(pz):
            print(pz_j)
            # t1 = time.time()
            res[i, j] = dblquad(Int,
                                p2lim[0], p2lim[1],
                                pxylim[0], pxylim[1],
                                args=(pz_j, m_chi, mphi, y, Temp))[0]
            # print(j, time.time()-t1)

    return res, z, pz


def integrate_2D_point(Int, z_point, pz_point, m_chi_in, mphi, y, Temp, pxy_max, p2_max):

    pxylim = (0, pxy_max)
    p2lim = (0, p2_max)

    m_chi = mass_chi(z_point, m_chi_in, Temp)

    res = dblquad(Int,
                        p2lim[0], p2lim[1],
                        pxylim[0], pxylim[1],
                        args=(pz_point, m_chi, mphi, y, Temp))[0]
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


def interpolate_A(A_end, p_list):
    A_interp = interp1d(p_list, A_end, kind='quadratic', fill_value='extrapolate')
    return A_interp


def f_chi(pz, pxy, m_chi, Temp, A_interp):
    return A_interp(pz) * np.exp(-np.sqrt(pz**2 + pxy**2 + m_chi**2)/Temp) * pxy


def number_density(f, A_interp, g, m_chi, Temp):
    pxylim = (0, Temp*200)
    pzlim = (0, Temp*200)  # multiplying by 2 to get the negative pz

    n = 2 * g / (2*np.pi)**2 * dblquad(f,
                                pzlim[0], pzlim[1],
                                pxylim[0], pxylim[1],
                                args=(m_chi, Temp, A_interp))[0]
    return n


def DM_abundance(n, m_chi, g, Temp):
    T0 = 2.35 * 10**-13
    g_star = 100
    g_star_0 = 3.9
    pc = 1.054 * 10**(-5)
    n0 = n * g_star_0 * T0**3 / (g_star * Temp**3)
    a = m_chi * n0 * (5.06*10**13)**3 / pc
    return a


def velocity_dependence(Temp, m_chi_in, m_phi, v_w_list, g, y, zmax, pmax):
    pxy_max = 80*Temp
    p2_max = 80*Temp
    z_inf = zmax

    z_sols_in, p_sols_in, z_sols_out, p_sols_out, lam = lambda_sols(zmax, pmax, m_chi_in, Temp, z_inf)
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
        A_sols_in, A_sols_out = solve_A(z_sols_in, p_sols_in, z_sols_out, p_sols_out, I_f, lam, zmax, m_chi_in, Temp, v_w, g)

        # plot_A(A_sols_in, A_sols_out, z_sols_in, z_sols_out, p_sols_in, p_sols_out, True)

        z_all = np.vstack((z_sols_in, z_sols_out))
        p_all = np.vstack((p_sols_in, p_sols_out))
        A_all = np.vstack((A_sols_in, A_sols_out))

        Amax = np.amax([A_sols_in.max(), A_sols_out.max()])
        # for i in range(len(z_all)):
        #     plt.scatter(z_all[i], p_all[i], c=cm.viridis(np.abs(A_all[i]/Amax)))

        # plt.show()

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

        # plt.plot(pz_endlist, A_endlist)
        # plt.xlabel("pz")
        # plt.ylabel("A")
        # plt.savefig("A(pz)_at_broken_phase_y{}_vw{}.png".format(y,v_w))
        # plt.show()

        A_interp = interpolate_A(A_endlist, -pz_endlist)
        pz_list = np.arange(0, 80000, 1000)
        # plt.plot(pz_list, A_interp(pz_list))
        # plt.show()

        n_chi = number_density(f_chi, A_interp, g, m_chi_in, Temp)
        print(n_chi)

        n_chi_and_chibar = n_chi*2

        dm = DM_abundance(n_chi_and_chibar, m_chi_in, g, Temp)
        print(dm)

        r_a_list[index] = dm

    print(r_a_list)
    print(v_w_list)

    plt.plot(v_w_list, r_a_list)
    plt.ylabel("$\Omega_{DM} h^2$")
    plt.xlabel("$v_w$")
    plt.yscale("log")
    plt.savefig("dm_abundance_v.pdf")
    plt.show()

    return r_a_list


def plot_A(A_sols_in, A_sols_out, z_sols_in, z_sols_out, p_sols_in, p_sols_out, plot_trajectories=False):
    Amax = np.amax([A_sols_in.max(), A_sols_out.max()])
    # Amax = np.amin([Amax, 3])

    for i in range(len(z_sols_in)):
        # plt.scatter(z_sols_in[i], p_sols_in[i],s=20*10, c=cm.viridis(np.abs(A_sols_in[i]/Amax)))
        plt.scatter(z_sols_in[i], p_sols_in[i],s=20*14, c=cm.viridis(np.abs((A_sols_in[i]-1)/(Amax-1))))

    for i in range(len(z_sols_out)):
        plt.scatter(z_sols_out[len(z_sols_out)-1-i], p_sols_out[len(z_sols_out)-1-i], s=20*14, c=cm.viridis(np.abs((A_sols_out[len(z_sols_out)-1-i]-1)/(Amax-1))))

    cb = plt.colorbar()
    ticks = cb.get_ticks()
    cb.ax.set_yticklabels(np.round(ticks*(Amax-1)+1, 4))
    cl = cb.set_label("A", fontsize=14)
    # cl.set_rotation(0)
    plt.xlabel("$z$", fontsize=14)
    yl = plt.ylabel("$p_z$", fontsize=14, labelpad=-20)
    yl.set_rotation(0)
    plt.clim(1, Amax)
    plt.xlim(-zmax, zmax)
    plt.ylim(-pmax, pmax)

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

    plt.savefig("A_in_curves_y{}_vw{}.png".format(y, v_w))
    plt.savefig("A_in_curves_y{}_vw{}.pdf".format(y, v_w))
    plt.show()


def dm_abundance(Temp, m_chi_in, m_phi, v_w, g, y, zmax, pmax):
    pxy_max = 50*Temp
    p2_max = 50*Temp
    z_inf = zmax

    z_sols_in, p_sols_in, z_sols_out, p_sols_out, lam = lambda_sols(zmax, pmax, m_chi_in, Temp, z_inf, plot=False)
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
    res_khikhibar_phiphi, z, pz = integrate_2D(I_khikhibar_phiphi, zmax, pmax, m_chi_in, m_phi, y, Temp, pxy_max, p2_max)
    print(time.time()-t1)
    # plt.imshow(res_khikhibar_phiphi)
    # plt.show()

    # res_tot = res_khikhibar_phiphi + res_khiphi_khiphi + res_khikhi_khikhi + res_khikhibar_khikhibar

    # I_f = interpolate_I(z, pz, res_tot)
    I_f = interpolate_I(z, pz, res_khikhibar_phiphi)

    z = np.linspace(-zmax, zmax, 101)
    pz = np.linspace(-pmax, pmax, 101)

    pz_mesh, z_mesh = np.meshgrid(pz, z)

    # print(I_f((-zmax, -pmax)))

    # plt.imshow(I_f((z_mesh, pz_mesh)))
    # plt.show()

    A_sols_in, A_sols_out = solve_A(z_sols_in, p_sols_in, z_sols_out, p_sols_out, I_f, lam, zmax, m_chi_in, Temp, v_w, g)

    # plot_A(A_sols_in, A_sols_out, z_sols_in, z_sols_out, p_sols_in, p_sols_out, True)

    z_all = np.vstack((z_sols_in, z_sols_out))
    p_all = np.vstack((p_sols_in, p_sols_out))
    A_all = np.vstack((A_sols_in, A_sols_out))

    Amax = np.amax([A_sols_in.max(), A_sols_out.max()])
    # for i in range(len(z_all)):
    #     plt.scatter(z_all[i], p_all[i], c=cm.viridis(np.abs(A_all[i]/Amax)))
    # plt.show()

    pz_endlist = p_sols_out[:, 0]
    A_endlist = A_sols_out[:, 0]

    # plt.plot(pz_endlist, A_endlist)
    # plt.xlabel("pz")
    # plt.ylabel("A")
    # plt.savefig("A(pz)_at_broken_phase_y{}_vw{}.png".format(y,v_w))
    # plt.show()

    A_interp = interpolate_A(A_endlist, -pz_endlist)
    pz_list = np.arange(0, 80000, 1000)
    # plt.plot(pz_list, A_interp(pz_list))
    # plt.show()

    n_chi = number_density(f_chi, A_interp, g, m_chi_in, Temp)
    print(n_chi)

    n_chi_and_chibar = n_chi*2

    dm = DM_abundance(n_chi_and_chibar, m_chi_in, g, Temp)
    print(dm)

    return dm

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

Temp = 10**6
v_w = 0.01
zmax = 0.5 * 10**-6
pmax = 80 * 10**6
g = 2
m_phi = 10**6
y = 2
m_chi_in_list = (np.arange(27, 45))*10**6
dm_list = np.empty((len(m_chi_in_list)))
for i, m_chi_in in enumerate(m_chi_in_list):
    print(m_chi_in)
    dm_list[i] = dm_abundance(Temp, m_chi_in, m_phi, v_w, g, y, zmax, pmax)
print(m_chi_in_list, dm_list)
exit()

# # [20000 21000 22000 23000 24000 25000 26000 27000 28000 29000 30000 31000
# #  32000 33000 34000 35000]
# # [3.77563870e+03 1.57688883e+03 6.55117285e+02 2.70858368e+02
# #  1.11491720e+02 4.57057996e+01 1.86662246e+01 7.59630049e+00
# #  3.08081618e+00 1.24499491e+00 5.01455551e-01 2.00725621e-01
# #  7.93840621e-02 3.02182101e-02 9.26064751e-03 9.85300140e-04]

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

z_sols_in, p_sols_in, z_sols_out, p_sols_out, lam = lambda_sols(zmax, pmax, m_chi_in, Temp, z_inf)
print(z_sols_out)

# for i in range(len(z_sols_in)):
#     # plt.scatter(z_sols_in[i], p_sols_in[i],s=20*10, c=cm.viridis(np.abs(A_sols_in[i]/Amax)))
#     plt.scatter(z_sols_in[i], p_sols_in[i],s=20*14, c=cm.viridis(np.abs((2-1)/(Amax-1))))

# for i in range(len(z_sols_out)):
#     plt.scatter(z_sols_out[len(z_sols_out)-1-i], p_sols_out[len(z_sols_out)-1-i],s=20*14, c=cm.viridis(np.abs(1-1/(Amax-1))))

# cb = plt.colorbar(label="A")
# ticks = cb.get_ticks()
# cb.ax.set_yticklabels(np.round(ticks*(Amax-1)+1, 4))
# # plt.show()
# # cl=cb.set_label("A",fontsize=14)
# # cl.set_rotation(0)
# plt.xlabel("$z\ \mathrm{GeV}^{-1}$",fontsize=14)
# yl=plt.ylabel("$p_z$ [TeV]",fontsize=14, labelpad=-20)
# yl.set_rotation(0)
# plt.clim(1,Amax) 
# plt.xlim(-zmax, zmax)
# plt.ylim(-pmax, pmax)

# ln=20
# plt.plot(z_sols_in[ln],p_sols_in[ln],c="black")
# ln=36
# plt.plot(z_sols_in[ln],p_sols_in[ln],c="black")
# ln=60
# plt.plot(z_sols_in[ln],p_sols_in[ln],c="black")
# ln=75
# plt.plot(z_sols_in[ln],p_sols_in[ln],c="black")

# ln=20
# plt.plot(z_sols_out[ln],p_sols_out[ln],c="black")
# ln=36
# plt.plot(z_sols_out[ln],p_sols_out[ln],c="black")

# plt.savefig("Aa_in_curves_y{}_vw{}.pdf".format(y,v_w))
# plt.show()

# xlon = np.linspace(-0.5 * 10**-3, 0.5 * 10**-3, 20)
# xlat = np.linspace(80 * 10**3, 80 * 10**3, 20)
# r = np.zeros((len(xlon), len(xlat)))
# for i, rlat in enumerate(xlat):
#     # print(i)
#     for j, rlon in enumerate(xlon):
#         r[i,j] = 1#f(rlon, rlat)

# # X, Y = np.meshgrid(xlon, xlat)
# # r = f(X.flat, Y.flat)
# # print(-1)
# plt.imshow(r, extent=[-0.5*10**-3, 0.5*10**-3, -80*10**3, 80*10**3],aspect=6*10**-9)
# plt.show()

# res, z, pz = integrate_2D(I_khikhibar_phiphi, zmax, pmax, m_chi_in, m_phi, y, Temp, pxy_max, p2_max)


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
print(I_f((-zmax, -pmax)), I_f((zmax, -pmax)))

# print(I_f((-zmax, -pmax)))

plt.imshow(Interp_khikhi_khikhi((z_mesh, pz_mesh)))

plt.show()

A_sols_in, A_sols_out = solve_A(z_sols_in, p_sols_in, z_sols_out, p_sols_out, I_f, lam, zmax, m_chi_in, Temp, v_w, g)

A_interp = interpolate2D_A(z_sols_in, p_sols_in, z_sols_out, p_sols_out, A_sols_in, A_sols_out)
plt.imshow(A_interp((z_mesh, pz_mesh)))
plt.show()

g = g_for_delta_f(Interp_khikhi_khikhi, A_interp, zmax, pmax, Temp, m_chi_in)
plt.plot(g)
plt.show()

# plot_A(A_sols_in, A_sols_out, z_sols_in, z_sols_out, p_sols_in, p_sols_out, True)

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

pz_endlist = p_sols_out[:, 0]
A_endlist = A_sols_out[:, 0]

plt.plot(pz_endlist, A_endlist)
plt.xlabel("pz")
plt.ylabel("A")
plt.savefig("A(pz)_at_broken_phase_y{}_vw{}.png".format(y, v_w))
plt.show()

A_interp = interpolate_A(A_endlist, -pz_endlist)
pz_list = np.arange(0, 80000, 1000)
plt.plot(pz_list, A_interp(pz_list))
plt.show()

n_chi = number_density(f_chi, A_interp, g, m_chi_in, Temp)
print(n_chi)

n_chi_and_chibar = n_chi*2

dm = DM_abundance(n_chi_and_chibar, m_chi_in, g, Temp)
print(dm)

r_a = dm


print(r_a)
print(v_w)

# return dm

# check intgral

# res = np.zeros((50))
# Tlist = np.linspace(1, 50, 50)
# for i, T in enumerate(Tlist):
#     pxy_max = 10*T
#     p2_max = 10*T
#     pz = 10
#     pxylim = (0, pxy_max)
#     p2lim = (0, p2_max)
#     xlim = (-1, 1)
#     mchi = 100
#     m_phi = 40
#     print(i)
#     res[i] = 1/((2*np.pi)**6 * 2*mchi**3*T**3) *tplquad(I_khikhibar_phiphi,
#                     xlim[0], xlim[1],
#                     p2lim[0], p2lim[1],
#                     pxylim[0], pxylim[1],
#                     args=(pz, mchi, m_phi, y, T))[0]

# plt.plot(Tlist, res)
# plt.show()

m_chi_in = 32#*10**3
Temp = 1#0**3
v_w = 0.01
zmax = 0.5 * 10**-3
pmax = 80 * 10**3
g = 2
m_phi = 10**3
y = 2
pxy_max = 10*Temp
p2_max = 10*Temp
z_inf = zmax


# v_w_list = np.arange(1, 3)*0.01
# r_a = np.zeros(len(v_w_list))
# for v_w in v_w_list:
#     r_a = relic_abundance(m_chi_in, Temp, v_w, zmax, pmax, g, m_phi, y, pxy_max, p2_max, z_inf)

# print(r_a)
# print(v_w_list)
# plt.plot(v_w, r_a)
# plt.show()
