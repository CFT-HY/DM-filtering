"""Find and plot the m_chi(T_n) curves that give the observed DM abundance.
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from scipy.interpolate import RegularGridInterpolator
from scipy import optimize
import sys
import pickle
from matplotlib.colors import ListedColormap


def interpolate_dm(x, y, dm):
    """Interpolates dm on the gri.

    Parameters
    ----------
    x, y : array
        Grid points of the two axes.
    dm : array
        Values on the grid, shape (len(x), len(y)).

    Returns
    -------
    RegularGridInterpolator
        Interpolator called as Interp((x, y)).
    """
    Interp = RegularGridInterpolator((x, y), dm, method="cubic",
                                     bounds_error=False, fill_value=None)
    return Interp


def equation_m(m, T, dm_interp, dm_to_look_for):
    """Difference of the interpolated abundance from the observed.

    Parameters
    ----------
    m : float
        m_chi/T_n.
    T : float
        log10(T_n).
    dm_interp : RegularGridInterpolator
        log10(Omega h^2) as a function of (m_chi/T_n, log10 T_n).
    dm_to_look_for : float
        Observed log10(Omega h^2).

    Returns
    -------
    float
        dm_interp((m, T)) - dm_to_look_for.
    """
    return dm_interp((m, T)) - dm_to_look_for


def solve_m(T, dm_interp, dm_to_look_for):
    """Find m_chi/T_n giving the target abundance at fixed T_n.

    Parameters
    ----------
    T : float
        log10(T_n).
    dm_interp : RegularGridInterpolator
        log10(Omega h^2) as a function of (m_chi/T_n, log10 T_n).
    dm_to_look_for : float
        Target log10(Omega h^2).

    Returns
    -------
    float
        m_chi/T_n.
    """
    root = optimize.newton(equation_m, 30, args=(T, dm_interp, dm_to_look_for))
    return root


def calculate_T_m(dm_abundance_expected, Temp_list, m_chi_in_list, dm, dm_frac):
    """Curve m_chi(T_n) giving the target abundance, and the droplet fraction at it.

    The abundance is interpolated in (log10 T_n, m_chi/T_n) and solved for
    m_chi/T_n.

    Parameters
    ----------
    dm_abundance_expected : float
        Observed Omega h^2.
    Temp_list : array
        Nucleation temperatures T_n of the scan (GeV).
    m_chi_in_list : array
        m_chi/T_n values of the scan.
    dm : array
        Total Omega h^2 on the grid, shape (len(Temp_list), len(m_chi_in_list)).
    dm_frac : array
        Droplet-to-bubble abundance ratio on the same grid.

    Returns
    -------
    mchi : array
        m_chi (GeV) giving the target abundance.
    Tlist : array
        Corresponding T_n (GeV).
    dm_fracs : array
        Droplet-to-bubble abundance ratio along the curve.
    """
    dm_to_look_for = dm_abundance_expected
    logTemp = np.log10(Temp_list)
    logDM = np.log10(dm)

    dm_interp_inv = interpolate_dm(m_chi_in_list, logTemp, logDM.T)
    dm_frac_interp = interpolate_dm(logTemp, m_chi_in_list, np.log10(dm_frac))
    nT = 20
    Tlist = np.linspace(logTemp[0], logTemp[-1], nT)
    roots = np.empty((nT))

    for i, T in enumerate(Tlist):
        roots[i] = solve_m(T, dm_interp_inv, np.log10(dm_to_look_for))
    mchi_div_T = roots
    dm_fracs = 10**dm_frac_interp((Tlist, mchi_div_T))

    mchi = mchi_div_T*10**(Tlist)
    Tlist = 10**Tlist

    return mchi, Tlist, dm_fracs


print("Usage: python find_right_dm.py <pickle1> [<pickle2> ...]")

dm_abundance_expected = 0.12

param = sys.argv
print(param)
nfiles = len(param)-1

plt.rc('text', usetex=True)
matplotlib.rc('axes', labelsize=13)
matplotlib.rc('axes', titlesize=13)
matplotlib.rc('xtick', labelsize=10)
matplotlib.rc('ytick', labelsize=10)
matplotlib.rc('legend', fontsize=12)
plt.rc('font', family='serif')

cmap = plt.get_cmap('viridis')
colours = [cmap(i) for i in np.linspace(0, 1, nfiles)][::-1]
if nfiles == 8:
    colours = [cmap(i) for i in np.linspace(0, 1, nfiles)][::-1]
    paired = ListedColormap(["#a459a6", "#440154", "#81A6BD", "#33688E",
                             "#6FD88D", "#3DB677", "#F8EB76", "#FCD200"], name="paired_viridis")
    colours = list(paired.colors)

fig2, ax2 = plt.subplots()
fig3, ax3 = plt.subplots()

lines = [0] * nfiles

if nfiles == 8:
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes_it = axes.flat
else:
    fig, ax = plt.subplots(1, 1, figsize=(5, 4))

for i in range(nfiles):

    col = int(i/4)
    plotax = int((i-4*col)/2)

    filename = param[i+1]
    with open(filename, 'rb') as f:
        things = pickle.load(f, encoding='latin1')
        info = things[0]
        Temp_list, m_chi_in_list, alpha_n, v_w, g, y, frac, psin = info

        DM_total = things[1]
        DM_frac = things[2]

    mchi, T, dm_fracs = calculate_T_m(dm_abundance_expected, Temp_list, m_chi_in_list, DM_total, DM_frac)

    if frac is not None:
        t = r", $T_\mathrm{{out,d}}={}T_\mathrm{{crit}}$".format(frac)
    else:
        t = ""

    if alpha_n < 0.15:
        minmax = r"{\mathrm{n,min}}"
        ax3.plot(mchi, dm_fracs, color=colours[i], label=r"$\alpha_{}$, $v_\mathrm{{w}}={}${}".format(minmax, v_w, t))
    else:
        minmax = r"{\mathrm{n,max}}"
        ax2.plot(mchi, dm_fracs, color=colours[i], label=r"$\alpha_{}$, $v_\mathrm{{w}}={}${}".format(minmax, v_w, t))

    if nfiles == 8:
        if alpha_n < 0.1:
            lines[i], = axes[col, plotax].plot(mchi/T, T, color=colours[i], label=r"$\alpha_{}$, $v_\mathrm{{w}}={}${}".format(minmax, v_w, t))

        else:
            lines[i], = axes[col, plotax].plot(mchi/T, T, color=colours[i], label=r"$\alpha_{}$, $v_\mathrm{{w}}={}${}".format(minmax, v_w, t))
        axes[col, plotax].legend()
    else:
        lines[i] = ax.plot(mchi/T, T, color=colours[i], label=r"$\alpha_{}$, $v_\mathrm{{w}}={}${}".format(minmax, v_w, t))

    print(alpha_n, v_w)

if nfiles == 8:
    for ax in axes_it:
        ax.set_yscale("log")
        ax.set_xlabel(r"$m_\chi/T_\mathrm{n}$")
        ax.set_ylabel(r"$T_\mathrm{n}$ (GeV)")
        first_legend = ax2.legend(handles=lines[1::2], loc='lower right')
        sec_legend = ax3.legend(handles=lines[::2], loc='lower right')
        ax2.add_artist(first_legend)
        ax3.add_artist(sec_legend)
else:
    ax.set_yscale("log")
    ax.set_xlabel(r"$m_\chi/T_\mathrm{n}$")
    ax.set_ylabel(r"$T_\mathrm{n}$ (GeV)")
    ax.legend()
    ax2.legend()
    ax3.legend()

ax2.set_yscale("log")
ax2.set_xscale("log")
ax3.set_yscale("log")
ax3.set_xscale("log")

ax2.set_xlabel(r"$m_\chi$ (GeV)")
ax2.set_ylabel(r"$\Omega_\mathrm{D}/\Omega_\mathrm{B}$")
ax3.set_xlabel(r"$m_\chi$ (GeV)")
ax3.set_ylabel(r"$\Omega_\mathrm{D}/\Omega_\mathrm{B}$")

fig.savefig("correct_total_abundance.pdf")
fig2.savefig("abundance_droplet_fraction.pdf")
fig3.savefig("abundance_droplet_fraction_min.pdf")
fig.savefig("correct_total_abundance.png")
fig2.savefig("abundance_droplet_fraction.png")
fig3.savefig("abundance_droplet_fraction_min.png")

plt.show()
