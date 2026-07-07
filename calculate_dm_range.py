import numpy as np
import pickle
import argparse
from pttools.models import BagModel
from total_filtering import DM_bubble_droplet_comparison
from filtering_diffTemp import find_T_vp_from_bubble, dm_abundance


def dm_T_m_for_v_bd(model, Temp_range, m_chi_range_div_Temp, alpha_n, v_w, g, y, Tcrit_frac=None, frac_d_heated=0):
    try:
        NTemp = len(Temp_range)
    except Exception:
        NTemp = 1
        Temp_range = [Temp_range]
    DM_total = np.empty((NTemp, len(m_chi_range_div_Temp)))
    DM_bub = np.empty_like(DM_total)
    DM_drop = np.empty_like(DM_total)
    DM_drop_heated = np.empty_like(DM_total)
    for i, Temp in enumerate(Temp_range):
        for j, m_chi_in_div_Temp in enumerate(m_chi_range_div_Temp):
            m_chi_in = m_chi_in_div_Temp * Temp
            print("T", Temp, "mass", m_chi_in)
            DM_total[i, j], DM_bub[i, j], DM_drop[i, j], DM_drop_heated[i, j], channels = DM_bubble_droplet_comparison(model, m_chi_in, Temp, v_w, alpha_n, g, y, Tcrit_frac, frac_d_heated)
            print("T", Temp, "mass", m_chi_in, "dm abundance", DM_total[i, j], "\n")
    print(DM_total)
    return DM_total, DM_bub, DM_drop, DM_drop_heated, channels


def dm_T_m_for_v_sameT(model, Temp_range, m_chi_range_div_Temp, alpha_n, v_w, g, y):
    try:
        NTemp = len(Temp_range)
    except Exception:
        NTemp = 1
        Temp_range = [Temp_range]
    dm = np.empty((NTemp, len(m_chi_range_div_Temp)))
    for i, Temp in enumerate(Temp_range):
        for j, m_chi_in_div_Temp in enumerate(m_chi_range_div_Temp):
            Tin, Tout, T0, T_crit, v_p, Td, Td_in = find_T_vp_from_bubble(model, v_w, alpha_n, Temp)
            m_chi_in = m_chi_in_div_Temp * Temp
            print("\nT", Temp, "mchi", m_chi_in)
            m_phi = Temp
            zmax = 0.5/Temp
            pmax = 80*Temp
            dm[i, j], channels = dm_abundance(Temp, Temp, Temp, m_chi_in, m_phi, v_p, g, y, zmax, pmax)
            print("T", Temp, "mass", m_chi_in, "dm abundance", dm[i, j])
    return dm, channels


def run_mT_range(v_wall, Temp_scale, alpha_n, name):

    model = BagModel(a_s=11.65, a_b=11.582548)

    g = 2
    y = 2

    Tcrit_frac = 0.4

    # m_chi_range_div_Temp = (np.arange(17, 46+1))
    m_chi_range_div_Temp = (np.arange(14, 46+1))

    if Tcrit_frac is not None:
        Tcrit = "_T={}Tc"
    else:
        Tcrit = ""

    if not hasattr(Temp_scale, "__len__"):
        single_temp = "T{}_".format(Temp_scale)
    else:
        single_temp = ""

    if name == "_sameT":
        DM_total, channels = dm_T_m_for_v_sameT(model, Temp_scale, m_chi_range_div_Temp, alpha_n, v_wall, g, y)
        info = (Temp_scale, m_chi_range_div_Temp, alpha_n, v_wall, g, y, Tcrit_frac)
        data = (info, DM_total)
        if channels is None:
            channels_txt = "_nochannels"
        else:
            channels_txt = "_channels{}".format(channels)
        with open('./DM_alpha{}_v{}_{}locked_mrange{}{}{}.pickle'.format(alpha_n, v_wall, single_temp, Tcrit, name, channels_txt), 'wb') as f:
            pickle.dump(data, f)

    else:
        DM_total, DM_bub, DM_drop, DM_drop_heated, channels = dm_T_m_for_v_bd(model, Temp_scale, m_chi_range_div_Temp, alpha_n, v_wall, g, y, Tcrit_frac)
        DMdrop_frac = DM_drop / DM_bub
        info = (Temp_scale, m_chi_range_div_Temp, alpha_n, v_wall, g, y, Tcrit_frac)
        data = (info, DM_total, DMdrop_frac, DM_bub, DM_drop)
        if channels is None:
            channels_txt = "_nochannels"
        else:
            channels_txt = "_channels{}".format(channels)
        with open('./DM_alpha{}_v{}_{}locked_mrange{}{}{}.pickle'.format(alpha_n, v_wall, single_temp, Tcrit, name, channels_txt), 'wb') as f:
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
                        help="Either '' or '_sameT'")

    args = parser.parse_args()
    v_wall = args.vwall
    alpha_n = args.alpha_n
    Temp_scale = args.temperature
    name = args.method
    # Temp_scale = np.logspace(1, 6, num=6)
    run_mT_range(v_wall, Temp_scale, alpha_n, name=name)


if __name__ == "__main__":
    main()
