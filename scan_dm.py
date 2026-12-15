import os
import numpy as np
from pttools.bubble import Bubble, Phase
from pttools.models import BagModel
import pickle
from filtering import alpha_min, alpha_max, DM_bubble_droplet_comparison
from calculate_dm_range import dm_T_m_for_v_bd
import argparse


def find_mchi_range(model, Temp_scale, v_wall, alpha_n, g, y, Tcrit_frac, method=DM_bubble_droplet_comparison):
    """
    Finds a range of m_chi/T that brackets the observed DM abundance
    Omega h^2 = 0.12 over the temperatures in Temp_scale.

    Parameters
    ----------
    model : pttools.models.Model
        PTtools model.
    Temp_scale : array
        Nucleation temperatures in GeV.
    v_wall : np.float
        Wall velocity of the expanding bubble.
    alpha_n : np.float
        Transition strength at nucleation.
    g : np.float
        Number of degrees of freedom of chi.
    y : np.float
        Yukawa coupling.
    Tcrit_frac : np.float or None
        If given, the temperature outside the droplet is set to
        Tcrit_frac * T_crit.
    method : callable
        Function returning Omega h^2 as its first output, called as
        method(model, m_chi_in, T, v_wall, alpha_n, g, y, Tcrit_frac).

    Returns
    -------
    mchi_range_begin : np.float
        Lower end of the m_chi/T range.
    mchi_range_end : np.float
        Upper end of the m_chi/T range.
    """

    mchi_range_begin = 25
    mchi_range_end = 50
    if Tcrit_frac is not None:
        mchi_range_begin = 80
        mchi_range_end = 125

    while True:
            print("\nsolve mchi range end", mchi_range_end)
            DM_total = method(model, mchi_range_end*Temp_scale[-1], Temp_scale[-1], v_wall, alpha_n, g, y, Tcrit_frac)[0]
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

    while True:
        print("\nsolve mchi range begin", mchi_range_begin)
        DM_total = method(model, mchi_range_begin*Temp_scale[0], Temp_scale[0], v_wall, alpha_n, g, y, Tcrit_frac)[0]
        if DM_total >= 0.12 and DM_total <= 0.3:
            break
        elif DM_total > 100:
            mchi_range_begin = mchi_range_begin + 5 * int(np.log10(DM_total*10)/3)
        elif DM_total > 0.3:
            mchi_range_begin += 4
        elif DM_total < 10**-5:
            mchi_range_begin = mchi_range_begin + 5 * np.around(np.log10(DM_total)/2)
        else:
            mchi_range_begin -= 1

    return mchi_range_begin, mchi_range_end


def scan_over_T_m(v_wall, Temp_scale, g, y, Tcrit_frac, model):
    """
    Scans the DM abundance over temperature and m_chi/T for the smallest
    and largest alpha_n allowed at v_wall.

    The result is saved as
    (info, DM_total, DM_drop/DM_bub, DM_bub, DM_drop) with
    info = (Temp_scale, m_chi_range_div_Temp, alpha_n, v_wall, g, y,
    Tcrit_frac, psi_N).

    Parameters
    ----------
    v_wall : np.float
        Wall velocity of the expanding bubble.
    Temp_scale : array
        Nucleation temperatures in GeV, in increasing order.
    g : np.float
        Number of degrees of freedom of chi.
    y : np.float
        Yukawa coupling.
    Tcrit_frac : np.float or None
        If given, the temperature outside the droplet is set to
        Tcrit_frac * T_crit.
    model : pttools.models.Model
        PTtools model, e.g. BagModel.
    """

    print("v_wall", v_wall)

    alpha_n_min = alpha_min(v_wall, model)
    alpha_n_max = alpha_max(v_wall, model)

    alpha_ns = [alpha_n_max, alpha_n_min]
    print("anmin", alpha_n_min, "anmax", alpha_n_max, "\n")

    psi_N = 1-(model.a_s-model.a_b)/model.a_s

    if Tcrit_frac is not None:
        Tcrit_s = "_Toutd={}".format(Tcrit_frac)
    else:
        Tcrit_s = ""

    for alpha_n in alpha_ns:

        mchi_range_begin, mchi_range_end = find_mchi_range(model, Temp_scale, v_wall, alpha_n, g, y, Tcrit_frac)

        m_chi_range_div_Temp = (np.arange(mchi_range_begin, mchi_range_end+1))

        DM_total, DM_bub, DM_drop, channels = dm_T_m_for_v_bd(model, Temp_scale, m_chi_range_div_Temp, alpha_n, v_wall, g, y, Tcrit_frac)
        DMdrop_frac = DM_drop / DM_bub

        if channels is None:
            channels_txt = "_nochannels"
        else:
            channels_txt = "_channels{}".format(channels)
        info = (Temp_scale, m_chi_range_div_Temp, alpha_n, v_wall, g, y, Tcrit_frac, psi_N)
        data = (info, DM_total, DMdrop_frac, DM_bub, DM_drop)
        with open('./DM_scan_alpha{}_v{}{}{}.pickle'.format(alpha_n, v_wall, Tcrit_s, channels_txt), 'wb') as f:
            pickle.dump(data, f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-v", "--vwall", type=float,
                        help="wall velocity")
    parser.add_argument("-s", "--savefile", type=str, default="./",
                            help="File where results are saved")

    args = parser.parse_args()

    savefile = args.savefile
    if not (savefile[0] == "." or savefile[0] == "/"):
        savefile = "./{}".format(savefile)

    if (os.path.exists(savefile) is False):
        os.makedirs(savefile)

    v_wall = args.vwall
    Temp_scale = np.logspace(1, 6, num=6)
    a_s = 11.65
    model = BagModel(a_s=a_s, a_b=11.582548)
    print(v_wall)

    g = 2
    y = 2

    Tcrit_frac = None

    scan_over_T_m(v_wall, Temp_scale, g, y, Tcrit_frac, model)


if __name__ == "__main__":
    main()
