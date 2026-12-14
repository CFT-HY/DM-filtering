import argparse
import pickle
import os

import numpy as np
from pttools.models import BagModel
from scipy.optimize import minimize_scalar

from filtering_diffA_boosted import alpha_min, dm_abundance, find_T_vp_from_bubble, DM_bubble_droplet_comparison
from find_vw import find_vw, max_al, min_al


def dm_T_m_for_v_bd(model, Temp_range, m_chi_range_div_Temp, alpha_n, v_w, g, y, Tcrit_frac=None, channels=None):
    """
    DM abundance from the bubble expansion and droplet stages on a
    (T, m_chi/T) grid.

    Parameters
    ----------
    model : pttools.models.Model
        PTtools model.
    Temp_range : np.float or array
        Nucleation temperatures in GeV.
    m_chi_range_div_Temp : array
        DM masses inside the bubble divided by the nucleation temperature.
    alpha_n : np.float
        Transition strength at nucleation.
    v_w : np.float
        Wall velocity of the expanding bubble.
    g : np.float
        Number of degrees of freedom of chi.
    y : np.float
        Yukawa coupling.
    Tcrit_frac : np.float or None
        If given, the temperature outside the droplet is set to
        Tcrit_frac * T_crit.
    channels : str or None
        Collision channels, e.g. "14". None switches collisions off.

    Returns
    -------
    DM_total : array
        Combined Omega h^2, shape (len(Temp_range), len(m_chi_range_div_Temp)).
    DM_bub : array
        Omega h^2 from the bubble expansion stage, same shape.
    DM_drop : array
        Omega h^2 from the droplet stage, same shape.
    channels : str or None
        The channels used.
    """
    try:
        NTemp = len(Temp_range)
    except Exception:
        NTemp = 1
        Temp_range = [Temp_range]
    DM_total = np.empty((NTemp, len(m_chi_range_div_Temp)))
    DM_bub = np.empty_like(DM_total)
    DM_drop = np.empty_like(DM_total)
    for i, Temp in enumerate(Temp_range):
        for j, m_chi_in_div_Temp in enumerate(m_chi_range_div_Temp):
            m_chi_in = m_chi_in_div_Temp * Temp
            print("T", Temp, "mass", m_chi_in)
            DM_total[i, j], DM_bub[i, j], DM_drop[i, j], channels = DM_bubble_droplet_comparison(model, m_chi_in, Temp, v_w, alpha_n, g, y, Tcrit_frac, channels)
            print("T", Temp, "mass", m_chi_in, "dm abundance", DM_total[i, j], "\n")
    print(DM_total)
    return DM_total, DM_bub, DM_drop, channels


def dm_T_m_for_v_sameT(model, Temp_range, m_chi_range_div_Temp, alpha_n, v_w, g, y, channels=None):
    """
    DM abundance on a (T, m_chi/T) grid with a single temperature
    everywhere (no hydrodynamic heating): Tin, Tout, Tn and Tend are all set
    to the nucleation temperature. Uses plasma velocity v_p.

    Parameters
    ----------
    model : pttools.models.Model
        PTtools model.
    Temp_range : np.float or array
        Nucleation temperatures in GeV.
    m_chi_range_div_Temp : array
        DM masses inside the bubble divided by the nucleation temperature.
    alpha_n : np.float
        Transition strength at nucleation.
    v_w : np.float
        Wall velocity of the expanding bubble.
    g : np.float
        Number of degrees of freedom of chi.
    y : np.float
        Yukawa coupling.
    channels : str or None
        Collision channels, e.g. "14". None switches collisions off.

    Returns
    -------
    dm : array
        Omega h^2, shape (len(Temp_range), len(m_chi_range_div_Temp)).
    channels : str or None
        The channels used.
    """
    try:
        NTemp = len(Temp_range)
    except Exception:
        NTemp = 1
        Temp_range = [Temp_range]
    dm = np.empty((NTemp, len(m_chi_range_div_Temp)))
    for i, Temp in enumerate(Temp_range):
        for j, m_chi_in_div_Temp in enumerate(m_chi_range_div_Temp):
            Tin, Tout, T0, T_crit, v_p, Td, Td_in, Tu = find_T_vp_from_bubble(model, v_w, alpha_n, Temp)
            m_chi_in = m_chi_in_div_Temp * Temp
            print("\nT", Temp, "mchi", m_chi_in)
            m_phi = Temp
            zmax = 0.5/Temp
            pmax = 80*Temp
            dm[i, j], channels, n_chi = dm_abundance(Temp, Temp, Temp, Temp, m_chi_in, m_phi, v_p, g, y, zmax, pmax, channels)
            print("T", Temp, "mass", m_chi_in, "dm abundance", dm[i, j])
    return dm, channels


def run_mT_range(model, v_wall, Temp_scale, alpha_n, name, Tcrit_frac, mchi_up, savefile, channels=None):
    """
    Calculates the DM abundance for m_chi/Tn = 25, ..., mchi_up and
    saves the result to a pickle, with g = 2 and y = 2.

    Normally takes into account the hydrodynamical heating 
    and saves (info, DM_total, DM_drop/DM_bub, DM_bub, DM_drop).
    info = (Temp_scale, m_chi_range_div_Temp, alpha_n, v_wall, g, y,
    Tcrit_frac).

    With name == "_sameT" sets all temperatures to Tn and saves
    (info, DM_total).

    Parameters
    ----------
    model : pttools.models.Model
        PTtools model.
    v_wall : np.float
        Wall velocity of the expanding bubble.
    Temp_scale : np.float or array
        Nucleation temperature(s) in GeV.
    alpha_n : np.float
        Transition strength at nucleation.
    name : str
        "_sameT" for Tn everywhere, "" for the bubble
        and droplet stages.
    Tcrit_frac : np.float or None
        If given, the temperature outside the droplet is set to
        Tcrit_frac * T_crit.
    mchi_up : np.float
        Sets the end of m_chi/T range.
    savefile : str
        Output file path.
    channels : str or None
        Collision channels, e.g. "14". None switches collisions off.
    """

    print("alpha_n", alpha_n)
    print("v_wall", v_wall)

    g = 2
    y = 2

    m_chi_range_div_Temp = (np.arange(25, mchi_up+1))
    # m_chi_range_div_Temp = (np.arange(25, 150+1))

    if Tcrit_frac is not None:
        Tcrit = "_T={}Tc".format(Tcrit_frac)
    else:
        Tcrit = ""

    if not hasattr(Temp_scale, "__len__"):
        single_temp = "T{}_".format(Temp_scale)
    else:
        single_temp = ""

    if name == "_sameT":
        DM_total, channels = dm_T_m_for_v_sameT(model, Temp_scale, m_chi_range_div_Temp, alpha_n, v_wall, g, y, channels)
        info = (Temp_scale, m_chi_range_div_Temp, alpha_n, v_wall, g, y, Tcrit_frac)
        data = (info, DM_total)
        if channels is None:
            channels_txt = "_nochannels"
        else:
            channels_txt = "_channels{}".format(channels)
        with open('{}DM_alpha{}_v{}_{}locked_mrange{}{}{}.pickle'.format(savefile, alpha_n, v_wall, single_temp, Tcrit, name, channels_txt), 'wb') as f:
            pickle.dump(data, f)

    else:
        DM_total, DM_bub, DM_drop, channels = dm_T_m_for_v_bd(model, Temp_scale, m_chi_range_div_Temp, alpha_n, v_wall, g, y, Tcrit_frac, channels)
        DMdrop_frac = DM_drop / DM_bub
        info = (Temp_scale, m_chi_range_div_Temp, alpha_n, v_wall, g, y, Tcrit_frac)
        data = (info, DM_total, DMdrop_frac, DM_bub, DM_drop)
        if channels is None:
            channels_txt = "_nochannels"
        else:
            channels_txt = "_channels{}".format(channels)
        with open('{}DM_alpha{}_v{}_{}locked_mrange{}{}{}.pickle'.format(savefile, alpha_n, v_wall, single_temp, Tcrit, name, channels_txt), 'wb') as f:
            pickle.dump(data, f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-v", "--vwall", type=float,
                        help="wall velocity")
    parser.add_argument("-a", "--alpha_n", type=float,
                        help="strength of the transition")
    parser.add_argument("-T", "--temperature", type=float,
                        help="Nucleation temperature")
    parser.add_argument("-m", "--method", type=str,
                        help="Either '' or '_sameT'", default='')
    parser.add_argument("-f", "--Toutd_frac", type=float, default=None,
                        help="Make droplet stage symmetric temperature higher")
    parser.add_argument("-u", "--mchi_upper", type=float, default=45,
                        help="Upper limit of the range of mchi")
    parser.add_argument("-s", "--savefile", type=str, default="./",
                        help="File where results are saved")
    parser.add_argument("-c", "--channels", type=str, default=None,
                        help="Numbers of collision term channels eg. '134'")

    a_s = 11.65
    a_b = 11.582548
    model = BagModel(a_s=a_s, a_b=a_b)
    print("as", model.a_s, "ab", model.a_b)
    psi_N = 1-(model.a_s-model.a_b)/model.a_s

    args = parser.parse_args()
    v_wall = args.vwall
    alpha_n = args.alpha_n
    Temp_scale = args.temperature
    name = args.method
    Tcrit_frac = args.Toutd_frac
    mchi_up = args.mchi_upper
    savefile = args.savefile
    channels = args.channels
    if not (savefile[0] == "." or savefile[0] == "/"):
        savefile = "./{}".format(savefile)

    if (os.path.exists(savefile) is False):
        os.makedirs(savefile)

    print("Tcf", Tcrit_frac)
    # Temp_scale = np.logspace(1, 6, num=6)
    run_mT_range(model, v_wall, Temp_scale, alpha_n, name, Tcrit_frac, mchi_up, savefile, channels)


if __name__ == "__main__":
    main()
